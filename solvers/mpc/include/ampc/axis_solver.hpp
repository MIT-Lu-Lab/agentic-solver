/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Solver for systems that decouple into single-input axes (e.g. multi-dimensional double or triple
// integrators) with box constraints on inputs and states.
//
// All axes are solved simultaneously, one per SIMD lane, by a primal-dual active-set (semismooth
// Newton) method. Each Newton step is a Riccati recursion with NS x NS blocks:
//  * active input bounds are eliminated exactly (the input is fixed),
//  * active state bounds enter as stiff quadratic terms with multiplier updates.
// The recursion is restarted from the last stage whose active set changed, and stages behind the
// last active constraint use factors computed offline.
//
// The active-set iteration is fast but may cycle on heavily constrained problems. It is then
// replaced by an interior point method, which runs all axes at once with individual step lengths
// and barrier parameters, and provides the active set for a final active-set solve.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "decoupling.hpp"
#include "problem.hpp"
#include "simd.hpp"

namespace ampc {

template <int NX, int NU, int N, class T = double>
class AxisSolver {
  static constexpr int NS = NX / NU, M = N - 1;
  static constexpr int W = kLanes<T>, G = (NU + W - 1) / W;  // G vectors hold all axes
  static constexpr int SYM = NS * (NS + 1) / 2;
  using V = Vec<T, W>;
  using I = decltype(V{} < V{});
  using F = Vec<float, W>;
  static constexpr int sym(int i, int j) { return i <= j ? j * (j + 1) / 2 + i : sym(j, i); }

  struct Factor {  // Riccati factor of one stage
    V P[SYM];      // cost-to-go Hessian of x_k (without the state penalty at k)
    V K[NS], h[NS], quu;
    V inv;
  };
  struct Vectors {  // stage data that depends on the linear terms
    V p[NS];        // cost-to-go gradient of x_k
    V qu, d;
    V r, q[NS];
  };
  struct Bound {  // active set of one scalar constraint: masks for the upper and lower bound
    I up, lo;
  };

 public:
  void setup(const Problem<NX, NU, N>& pb, const AxisMap<NX, NU>& map, const Options& opt) {
    opt_ = opt;
    map_ = map;
    mem_ = std::make_unique<Memory>();
    const T inf = std::numeric_limits<T>::infinity();
    has_f_ = false;
    state_box_ = pb.state_box;
    for (int g = 0; g < G; g++) {
      Axis& ax = axis_[g];
      ax = Axis{};
      // Unused lanes describe a trivial unconstrained system.
      ax.R = splat<V>(T(1));
      ax.umax = splat<V>(inf);
      ax.umin = splat<V>(-inf);
      for (int s = 0; s < NS; s++) {
        ax.xmax[s] = splat<V>(inf);
        ax.xmin[s] = splat<V>(-inf);
      }
      for (int l = 0; l < W && g * W + l < NU; l++) {
        const int a = g * W + l;
        ax.R[l] = T(pb.R[a]);
        ax.Rref[l] = T(-pb.Rref[a]);
        ax.umin[l] = T(pb.umin[a]);
        ax.umax[l] = T(pb.umax[a]);
        for (int s = 0; s < NS; s++) {
          const int i = map.state[s][a];
          ax.b[s][l] = T(pb.B[i * NU + a]);
          ax.f[s][l] = T(pb.f[i]);
          has_f_ |= pb.f[i] != 0;
          ax.Q[s][l] = T(pb.Q[i]);
          ax.Qref[s][l] = T(-pb.Qref[i]);
          if (pb.state_box) {
            ax.xmin[s][l] = T(pb.xmin[i]);
            ax.xmax[s][l] = T(pb.xmax[i]);
          }
          for (int t = 0; t < NS; t++) {
            const int j = map.state[t][a];
            ax.A[s][t][l] = T(pb.A[i * NX + j]);
            ax.Pref[s][t][l] = T(-pb.Pref[i * NX + j]);
            ax.PN[sym(s, t)][l] = T(0.5 * (pb.P[i * NX + j] + pb.P[j * NX + i]));
          }
        }
      }
    }
    has_interior_ = true;
    for (int g = 0; g < G; g++) {
      Axis& ax = axis_[g];
      const V big = splat<V>(kUnbounded);
      ax.iumin = vmax(ax.umin, -big);
      ax.iumax = vmin(ax.umax, big);
      has_interior_ &= !any(ax.iumax <= ax.iumin);
      for (int s = 0; s < NS; s++) {
        ax.ixmin[s] = vmax(ax.xmin[s], -big);
        ax.ixmax[s] = vmin(ax.xmax[s], big);
        has_interior_ &= !any(ax.ixmax[s] <= ax.ixmin[s]);
      }
      // Close to zero, but well inside the bounds.
      const V margin = vmin(T(0.1) * (ax.iumax - ax.iumin), splat<V>(T(1)));
      interior_[g] = clamp(V{}, ax.iumin + margin, ax.iumax - margin);
    }
    // Offline factorization of the unconstrained problem.
    Memory& m = *mem_;
    for (int g = 0; g < G; g++)
      for (int i = 0; i < SYM; i++) m.unc[M][g].P[i] = m.fac[M][g].P[i] = axis_[g].PN[i];
    for (int k = M - 1; k >= 0; k--)
      for (int g = 0; g < G; g++) {
        V Pe[SYM];
        std::copy(m.unc[k + 1][g].P, m.unc[k + 1][g].P + SYM, Pe);
        factor(axis_[g], axis_[g].R, Pe, I{}, m.unc[k][g]);
      }
    reset();
  }

  void reset() {
    shift_ = 1;
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++) {
        mem_->au[k][g] = Bound{};
        for (int s = 0; s < NS; s++) mem_->ax[k][g][s] = Bound{};
      }
  }

  // The next solve is for the same stage as the last one, not for the stage after it.
  void keep_stage() { shift_ = 0; }

  Info solve(const float* x0, const float* xref, const float* uref, float* x_out, float* u_out) {
    load_linear_terms(x0, xref, uref);
    shift_active_set();
    Info info;
    info.status = Status::kMaxIter;
    active_set(kActiveSetIters, info);
    // The softer the state bounds, the easier the problem for the interior point method. Usually the
    // active set is correct already with a small penalty.
    for (T soft : {T(1e5), T(1e7)}) {
      if (info.status != Status::kMaxIter || !has_interior_ || !interior_point(soft, info)) break;
      load_interior(soft);
      active_set(info.iters + kPolishIters, info);
      if (info.status == Status::kMaxIter) {
        load_interior(soft);
        const T violation = state_violation();
        if (violation <= T(opt_.tol_pri)) info.status = Status::kSolved;
        else if (soft == T(1e7)) info.status = Status::kInfeasible;
      }
    }
    store(x_out, u_out);
    return info;
  }

  // Multipliers of the last solve: input bounds and bounds of x_1..x_{N-1}.
  void duals(float* lam_u, float* lam_x) const {
    const Memory& m = *mem_;
    for (int k = 0; k < M; k++)
      for (int a = 0; a < NU; a++) {
        const int g = a / W, l = a % W;
        lam_u[k * NU + a] = float(m.lu[k][g][l]);
        for (int s = 0; s < NS; s++) {
          const Bound& b = m.ax[k][g][s];
          const V t = b.up ? axis_[g].xmax[s] : axis_[g].xmin[s];
          const V lam = (b.up | b.lo) ? m.y[k][g][s] + kPenalty * (m.x[k + 1][g][s] - t) : V{};
          lam_x[k * NX + map_.state[s][a]] = float(lam[l]);
        }
      }
  }

 private:
  static constexpr int kActiveSetIters = 30, kPolishIters = 10;
  static constexpr T kUnbounded = 1e8;
  static constexpr T kPenalty = sizeof(T) == 8 ? T(1e7) : T(1e5);

  struct Axis {
    V A[NS][NS], b[NS], f[NS], Q[NS], R, PN[SYM], Qref[NS], Rref, Pref[NS][NS];
    V umin, umax, xmin[NS], xmax[NS];
    V iumin, iumax, ixmin[NS], ixmax[NS];  // finite bounds for the interior point method
  };
  // ax[k], y[k] refer to x_{k+1}; x_0 is given and never constrained.
  struct Memory {
    Factor unc[N][G], fac[N][G];
    Vectors vec[N][G];
    V x[N][G][NS], u[M][G], lu[M][G], y[M][G][NS];
    Bound au[M][G], ax[M][G][NS];
    // Interior point method: iterate, multipliers and slacks of upper (0) and lower (1) bounds.
    Factor ifac[N][G];
    V iu[M][G], ix[N][G][NS], du[M][G], dx[N][G][NS], d[M][G];
    V zu[2][M][G], dzu[2][M][G];
    V zx[2][N][G][NS], dzx[2][N][G][NS], sx[2][N][G][NS], dsx[2][N][G][NS];
  };

  void active_set(int max_iter, Info& info) {
    int kfac = last_active_stage();  // stages above kfac use the offline factors
    int kstart = M - 1;
    T last_violation = std::numeric_limits<T>::infinity();
    max_iter = std::min(max_iter, opt_.max_iter);
    while (info.iters < max_iter) {
      info.iters++;
      backward(kstart, kfac);
      const int changed = forward(kfac);
      if (changed >= 0) {
        kstart = changed;
        kfac = std::max(kfac, changed);
        continue;
      }
      if (!state_box_) {
        info.status = Status::kSolved;
        return;
      }
      // Multiplier updates are cheap and converge fast, so they aim beyond the tolerance: close to
      // infeasibility the solution is very sensitive to the constraint violation.
      const T violation = state_violation();
      if (violation <= T(0.01 * opt_.tol_pri)) {
        info.status = Status::kSolved;
        return;
      }
      const bool acceptable = violation <= T(opt_.tol_pri);
      if (violation > (acceptable ? T(0.8) : T(0.25)) * last_violation) {
        info.status = acceptable ? Status::kSolved : Status::kInfeasible;
        return;
      }
      last_violation = violation;
      kstart = update_multipliers();
    }
  }

  static AMPC_INLINE V abs(V a) { return vmax(a, -a); }
  static AMPC_INLINE V clamp(V a, V lo, V hi) { return vmin(hi, vmax(lo, a)); }
  // Largest step in [0, 1] keeping s + t ds positive, with the usual safety factor.
  static AMPC_INLINE V step_to_boundary(V s, V ds) {
    return ds < V{} ? T(-0.995) * s / ds : splat<V>(T(1));
  }

  void rollout(const V (*u)[G], V (*x)[G][NS]) const {
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++)
        for (int s = 0; s < NS; s++) {
          V z = axis_[g].b[s] * u[k][g] + axis_[g].f[s];
          for (int t = 0; t < NS; t++) z += axis_[g].A[s][t] * x[k][g][t];
          x[k + 1][g][s] = z;
        }
  }
  // Gradient of the cost term of x_k alone.
  AMPC_INLINE V state_gradient(int k, int g, int s, const V* x) const {
    const Axis& ax = axis_[g];
    const Memory& m = *mem_;
    if (k < M) return m.vec[k][g].q[s] + ax.Q[s] * x[s];
    V v = m.vec[M][g].p[s];
    for (int t = 0; t < NS; t++) v += ax.PN[sym(s, t)] * x[t];
    return v;
  }

  // Newton's method on the perturbed KKT conditions in increments (dx, du). Inputs stay strictly
  // inside their bounds; state bounds are softened with the penalty rho, so that a solution
  // always exists. Returns false if the iteration limit is hit.
  bool interior_point(T rho, Info& info) {
    Memory& m = *mem_;
    const V tol = splat<V>(T(0.3 * std::min(opt_.tol_pri, opt_.tol_dua)));
    const V floor = splat<V>(T(0.01 * opt_.tol_pri * opt_.tol_dua)), soft = splat<V>(1 / rho);
    const T terms = T(2 * M * (state_box_ ? 1 + NS : 1));

    for (int g = 0; g < G; g++) std::copy(m.x[0][g], m.x[0][g] + NS, m.ix[0][g]);
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++) m.iu[k][g] = interior_[g];
    rollout(m.iu, m.ix);
    V mu0[G], alpha[G] = {};
    for (int g = 0; g < G; g++) {  // multipliers of the size of the cost gradient
      const Axis& ax = axis_[g];
      V p[NS], sum{};
      for (int s = 0; s < NS; s++) p[s] = state_gradient(M, g, s, m.ix[M][g]);
      for (int k = M - 1; k >= 0; k--) {
        V gu = ax.R * m.iu[k][g] + m.vec[k][g].r, pn[NS];
        for (int s = 0; s < NS; s++) {
          gu += ax.b[s] * p[s];
          pn[s] = state_gradient(k, g, s, m.ix[k][g]);
          for (int r = 0; r < NS; r++) pn[s] += ax.A[r][s] * p[r];
        }
        std::copy(pn, pn + NS, p);
        sum += abs(gu) * vmin(ax.iumax - m.iu[k][g], m.iu[k][g] - ax.iumin);
      }
      mu0[g] = vmax(sum * T(0.1 / M), splat<V>(T(10 * opt_.tol_dua)));
    }
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++) {
        const Axis& ax = axis_[g];
        m.zu[0][k][g] = mu0[g] / (ax.iumax - m.iu[k][g]);
        m.zu[1][k][g] = mu0[g] / (m.iu[k][g] - ax.iumin);
        for (int s = 0; s < NS && state_box_; s++) {
          const V x = m.ix[k + 1][g][s], margin = T(0.1) * (ax.ixmax[s] - ax.ixmin[s]);
          m.sx[0][k + 1][g][s] = vmax(ax.ixmax[s] - x, margin);
          m.sx[1][k + 1][g][s] = vmax(x - ax.ixmin[s], margin);
          for (int b = 0; b < 2; b++) m.zx[b][k + 1][g][s] = mu0[g] / m.sx[b][k + 1][g][s];
        }
      }

    while (info.iters < opt_.max_iter) {
      info.iters++;
      I bad{};
      for (int g = 0; g < G; g++) {
        const Axis& ax = axis_[g];
        V gap{};
        for (int k = 0; k < M; k++) {
          gap += (ax.iumax - m.iu[k][g]) * m.zu[0][k][g] + (m.iu[k][g] - ax.iumin) * m.zu[1][k][g];
          for (int s = 0; s < NS && state_box_; s++)
            for (int b = 0; b < 2; b++) gap += m.sx[b][k + 1][g][s] * m.zx[b][k + 1][g][s];
        }
        const V rest = T(1) - alpha[g];
        const V vt = vmax(gap / terms * clamp(rest * rest, splat<V>(T(0.05)), splat<V>(T(0.5))),
                          floor);
        // Linearized multipliers of the state bounds: z + dz = c + w dx (upper), c - w dx (lower).
        auto linearize = [&](int k, int s, int b, V& c, V& w) {
          const V x = m.ix[k][g][s], z = m.zx[b][k][g][s], sl = m.sx[b][k][g][s];
          const V dist = b ? x - ax.ixmin[s] : ax.ixmax[s] - x;
          const V den = T(1) / (sl + z * soft);
          w = z * den;
          c = z + (vt - sl * z + z * (sl - dist - z * soft)) * den;
        };

        V Pe[SYM], pe[NS];
        for (int i = 0; i < SYM; i++) Pe[i] = ax.PN[i];
        for (int s = 0; s < NS; s++) pe[s] = state_gradient(M, g, s, m.ix[M][g]);
        for (int k = M - 1; k >= 0; k--) {
          for (int s = 0; s < NS && state_box_; s++) {
            V c0, w0, c1, w1;
            linearize(k + 1, s, 0, c0, w0);
            linearize(k + 1, s, 1, c1, w1);
            Pe[sym(s, s)] += w0 + w1;
            pe[s] += c0 - c1;
          }
          const V u = m.iu[k][g], su = ax.iumax - u, sl = u - ax.iumin;
          Factor& fc = m.ifac[k][g];
          factor(ax, ax.R + m.zu[0][k][g] / su + m.zu[1][k][g] / sl, Pe, I{}, fc);
          V qu = m.vec[k][g].r + ax.R * u + vt / su - vt / sl;
          for (int s = 0; s < NS; s++) qu += ax.b[s] * pe[s];
          const V d = qu * fc.inv;
          m.d[k][g] = d;
          V p[NS];
          for (int s = 0; s < NS; s++) {
            p[s] = state_gradient(k, g, s, m.ix[k][g]) - fc.h[s] * d;
            for (int r = 0; r < NS; r++) p[s] += ax.A[r][s] * pe[r];
          }
          std::copy(p, p + NS, pe);
          std::copy(fc.P, fc.P + SYM, Pe);
        }

        V a = splat<V>(T(1));
        for (int s = 0; s < NS; s++) m.dx[0][g][s] = V{};
        for (int k = 0; k < M; k++) {
          const V* dx = m.dx[k][g];
          V du = -m.d[k][g];
          for (int s = 0; s < NS; s++) du -= m.ifac[k][g].K[s] * dx[s];
          m.du[k][g] = du;
          const V u = m.iu[k][g], su = ax.iumax - u, sl = u - ax.iumin;
          const V z0 = (vt + m.zu[0][k][g] * du) / su, z1 = (vt - m.zu[1][k][g] * du) / sl;
          m.dzu[0][k][g] = z0 - m.zu[0][k][g];
          m.dzu[1][k][g] = z1 - m.zu[1][k][g];
          a = vmin(a, vmin(step_to_boundary(su, -du), step_to_boundary(sl, du)));
          for (int b = 0; b < 2; b++) a = vmin(a, step_to_boundary(m.zu[b][k][g], m.dzu[b][k][g]));
          bad |= abs(u + du - clamp(u + du + z0 - z1, ax.iumin, ax.iumax)) > tol;
          for (int s = 0; s < NS; s++) {
            V v = ax.b[s] * du;
            for (int t = 0; t < NS; t++) v += ax.A[s][t] * dx[t];
            m.dx[k + 1][g][s] = v;
            if (!state_box_) continue;
            const V xn = m.ix[k + 1][g][s] + v;
            V zn[2];
            for (int b = 0; b < 2; b++) {
              V c, w;
              linearize(k + 1, s, b, c, w);
              zn[b] = b ? c - w * v : c + w * v;
              const V z = m.zx[b][k + 1][g][s], sb = m.sx[b][k + 1][g][s];
              const V ds = (b ? xn - ax.ixmin[s] : ax.ixmax[s] - xn) + zn[b] * soft - sb;
              m.dzx[b][k + 1][g][s] = zn[b] - z;
              m.dsx[b][k + 1][g][s] = ds;
              a = vmin(a, vmin(step_to_boundary(sb, ds), step_to_boundary(z, zn[b] - z)));
            }
            const V lam = zn[0] - zn[1], hard = xn - lam * soft;
            bad |= abs(hard - clamp(hard + lam, ax.ixmin[s], ax.ixmax[s])) > tol;
          }
        }
        alpha[g] = a;
      }
      const bool done = !any(bad);
      for (int g = 0; g < G; g++) {
        const V a = done ? splat<V>(T(1)) : alpha[g];
        for (int k = 0; k < M; k++) {
          m.iu[k][g] += a * m.du[k][g];
          for (int b = 0; b < 2; b++) {
            m.zu[b][k][g] += a * m.dzu[b][k][g];
            for (int s = 0; s < NS && state_box_; s++) {
              m.zx[b][k + 1][g][s] += a * m.dzx[b][k + 1][g][s];
              m.sx[b][k + 1][g][s] += a * m.dsx[b][k + 1][g][s];
            }
          }
        }
      }
      rollout(m.iu, m.ix);
      if (done) return true;
    }
    return false;
  }

  // Makes the interior solution the current iterate and derives its active set.
  void load_interior(T rho) {
    Memory& m = *mem_;
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++) {
        const Axis& ax = axis_[g];
        const V u = m.iu[k][g], lu = m.zu[0][k][g] - m.zu[1][k][g];
        m.u[k][g] = u;
        m.lu[k][g] = lu;
        m.au[k][g] = Bound{u + lu > ax.umax, u + lu < ax.umin};
        for (int s = 0; s < NS; s++) {
          const V x = m.ix[k + 1][g][s];
          m.x[k + 1][g][s] = x;
          if (!state_box_) continue;
          const V lam = m.zx[0][k + 1][g][s] - m.zx[1][k + 1][g][s], w = x - lam / rho + lam;
          Bound& b = m.ax[k][g][s];
          b = Bound{w > ax.xmax[s], w < ax.xmin[s]};
          m.y[k][g][s] = b.up   ? lam - kPenalty * (x - ax.xmax[s])
                         : b.lo ? lam - kPenalty * (x - ax.xmin[s])
                                : V{};
        }
      }
  }

  // Riccati step: Pe is the cost-to-go Hessian of the next state including penalties.
  static AMPC_INLINE void factor(const Axis& ax, V R, const V* Pe, I fixed, Factor& fc) {
    V s[NS];
    fc.quu = R;
#pragma GCC unroll 4
    for (int i = 0; i < NS; i++) {
      s[i] = Pe[sym(i, 0)] * ax.b[0];
#pragma GCC unroll 4
      for (int j = 1; j < NS; j++) s[i] += Pe[sym(i, j)] * ax.b[j];
      fc.quu += s[i] * ax.b[i];
    }
    fc.inv = T(1) / fc.quu;
    V AP[NS][NS];
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++) {
      fc.h[t] = s[0] * ax.A[0][t];
#pragma GCC unroll 4
      for (int r = 1; r < NS; r++) fc.h[t] += s[r] * ax.A[r][t];
      fc.K[t] = fixed ? V{} : fc.h[t] * fc.inv;
#pragma GCC unroll 4
      for (int r = 0; r < NS; r++) {
        AP[r][t] = Pe[sym(r, 0)] * ax.A[0][t];
#pragma GCC unroll 4
        for (int q = 1; q < NS; q++) AP[r][t] += Pe[sym(r, q)] * ax.A[q][t];
      }
    }
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++)
#pragma GCC unroll 4
      for (int i = 0; i <= t; i++) {
        V v = -fc.h[i] * fc.K[t];
#pragma GCC unroll 4
        for (int r = 0; r < NS; r++) v += ax.A[r][i] * AP[r][t];
        if (i == t) v += ax.Q[i];
        fc.P[sym(i, t)] = v;
      }
  }

  AMPC_INLINE void vector_step(const Axis& ax, const V* Pe, const V* pe, const Factor& fc,
                               const Bound& au, Vectors& v) const {
    V gr[NS];
#pragma GCC unroll 4
    for (int i = 0; i < NS; i++) {
      gr[i] = pe[i];
      if (has_f_)
#pragma GCC unroll 4
        for (int j = 0; j < NS; j++) gr[i] += Pe[sym(i, j)] * ax.f[j];
    }
    v.qu = v.r;
#pragma GCC unroll 4
    for (int i = 0; i < NS; i++) v.qu += ax.b[i] * gr[i];
    v.d = au.up ? -ax.umax : au.lo ? -ax.umin : v.qu * fc.inv;
#pragma GCC unroll 4
    for (int i = 0; i < NS; i++) {
      V s = v.q[i] - fc.h[i] * v.d;
#pragma GCC unroll 4
      for (int r = 0; r < NS; r++) s += ax.A[r][i] * gr[r];
      v.p[i] = s;
    }
  }

  void backward(int kstart, int kfac) {
    Memory& m = *mem_;
    int k = kstart;
    for (; k > kfac; k--)  // no active constraint at or behind this stage
      for (int g = 0; g < G; g++)
        vector_step(axis_[g], m.unc[k + 1][g].P, m.vec[k + 1][g].p, m.unc[k][g], Bound{},
                    m.vec[k][g]);
    for (; k >= 0; k--)
      for (int g = 0; g < G; g++) {
        const Axis& ax = axis_[g];
        const Factor& next = k + 1 > kfac ? m.unc[k + 1][g] : m.fac[k + 1][g];
        V Pe[SYM], pe[NS];
#pragma GCC unroll 10
        for (int i = 0; i < SYM; i++) Pe[i] = next.P[i];
#pragma GCC unroll 4
        for (int s = 0; s < NS; s++) {
          pe[s] = m.vec[k + 1][g].p[s];
          if (state_box_) {
            const Bound& b = m.ax[k][g][s];
            const V t = b.up ? ax.xmax[s] : ax.xmin[s];
            const I act = b.up | b.lo;
            Pe[sym(s, s)] += act ? splat<V>(kPenalty) : V{};
            pe[s] += act ? m.y[k][g][s] - kPenalty * t : V{};
          }
        }
        const Bound& au = m.au[k][g];
        factor(ax, ax.R, Pe, au.up | au.lo, m.fac[k][g]);
        vector_step(ax, Pe, pe, m.fac[k][g], au, m.vec[k][g]);
      }
  }

  // Rolls out the policy and updates the active set. Returns the last stage from which the backward
  // recursion has to be redone, -1 if the active set did not change.
  int forward(int kfac) {
    Memory& m = *mem_;
    const V eu = splat<V>(T(0.1 * opt_.tol_pri)), el = splat<V>(T(0.1 * opt_.tol_dua));
    int changed = -1;
    for (int k = 0; k < M; k++) {
      I du{}, dx{};
      for (int g = 0; g < G; g++) {
        const Axis& ax = axis_[g];
        const Factor& fc = k > kfac ? m.unc[k][g] : m.fac[k][g];
        const Vectors& v = m.vec[k][g];
        const V* x = m.x[k][g];
        V u = -v.d, hx = v.qu;
#pragma GCC unroll 4
        for (int s = 0; s < NS; s++) {
          u -= fc.K[s] * x[s];
          hx += fc.h[s] * x[s];
        }
        Bound& au = m.au[k][g];
        const V lam = (au.up | au.lo) ? -(hx + fc.quu * u) : V{};
        const Bound nu{(au.up & (lam > -el)) | (~au.up & (u > ax.umax + eu)),
                       (au.lo & (lam < el)) | (~au.lo & (u < ax.umin - eu))};
        du |= (nu.up ^ au.up) | (nu.lo ^ au.lo);
        au = nu;
        m.u[k][g] = u;
        m.lu[k][g] = lam;
        V* xn = m.x[k + 1][g];
#pragma GCC unroll 4
        for (int s = 0; s < NS; s++) {
          V z = ax.b[s] * u;
          if (has_f_) z += ax.f[s];
#pragma GCC unroll 4
          for (int t = 0; t < NS; t++) z += ax.A[s][t] * x[t];
          xn[s] = z;
          if (state_box_) {
            Bound& b = m.ax[k][g][s];
            const V lup = m.y[k][g][s] + kPenalty * (z - ax.xmax[s]);
            const V llo = m.y[k][g][s] + kPenalty * (z - ax.xmin[s]);
            const Bound nx{(b.up & (lup > -el)) | (~b.up & (z > ax.xmax[s] + eu)),
                           (b.lo & (llo < el)) | (~b.lo & (z < ax.xmin[s] - eu))};
            dx |= (nx.up ^ b.up) | (nx.lo ^ b.lo);
            b = nx;
          }
        }
      }
      if (any(du | dx)) changed = k;
    }
    return changed;
  }

  T state_violation() const {
    const Memory& m = *mem_;
    V v{};
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++)
        for (int s = 0; s < NS; s++) {
          const V x = m.x[k + 1][g][s];
          v = vmax(v, vmax(x - axis_[g].xmax[s], axis_[g].xmin[s] - x));
        }
    T r = 0;
    for (int l = 0; l < W; l++) r = std::max(r, v[l]);
    return r;
  }

  int update_multipliers() {
    Memory& m = *mem_;
    int last = -1;
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++)
        for (int s = 0; s < NS; s++) {
          const Bound& b = m.ax[k][g][s];
          const I act = b.up | b.lo;
          const V t = b.up ? axis_[g].xmax[s] : axis_[g].xmin[s];
          V& y = m.y[k][g][s];
          y = act ? y + kPenalty * (m.x[k + 1][g][s] - t) : V{};
          if (any(act)) last = k;
        }
    return last;
  }

  // Receding horizon warm start: the active set moves one stage forward in time.
  void shift_active_set() {
    Memory& m = *mem_;
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++) {
        const int from = std::min(k + shift_, M - 1);
        m.au[k][g] = m.au[from][g];
        for (int s = 0; s < NS; s++) {
          m.ax[k][g][s] = m.ax[from][g][s];
          m.y[k][g][s] = V{};
        }
      }
    shift_ = 1;
  }

  int last_active_stage() const {
    const Memory& m = *mem_;
    for (int k = M - 1; k >= 0; k--) {
      I a{};
      for (int g = 0; g < G; g++) {
        a |= m.au[k][g].up | m.au[k][g].lo;
        for (int s = 0; s < NS; s++) a |= m.ax[k][g][s].up | m.ax[k][g][s].lo;
      }
      if (any(a)) return k;
    }
    return -1;
  }

  // Gathers entry s (state) or the input of all axes of vector g.
  AMPC_INLINE V gather(const float* src, int g, const int* idx, bool contiguous, int base) const {
    F f{};
    const int n = std::min(W, NU - g * W);
    if (contiguous) {
      if (n == W) f = loadu<F>(src + base + g * W);
      else
        for (int l = 0; l < NU % W; l++) f[l] = src[base + g * W + l];
    } else {
      for (int l = 0; l < n; l++) f[l] = src[idx[g * W + l]];
    }
    return __builtin_convertvector(f, V);
  }

  void load_linear_terms(const float* x0, const float* xref, const float* uref) {
    Memory& m = *mem_;
    const bool c = map_.contiguous;
    for (int g = 0; g < G; g++) {
      const Axis& ax = axis_[g];
      V xr[NS];
      for (int s = 0; s < NS; s++) {
        m.x[0][g][s] = gather(x0, g, map_.state[s], c, s * NU);
        xr[s] = gather(xref + M * NX, g, map_.state[s], c, s * NU);
      }
      for (int s = 0; s < NS; s++) {
        V v{};
        for (int t = 0; t < NS; t++) v += ax.Pref[s][t] * xr[t];
        m.vec[M][g].p[s] = v;
      }
    }
    for (int k = 0; k < M; k++)
      for (int g = 0; g < G; g++) {
        Vectors& v = m.vec[k][g];
        for (int s = 0; s < NS; s++)
          v.q[s] = axis_[g].Qref[s] * gather(xref + k * NX, g, map_.state[s], c, s * NU);
        v.r = uref ? axis_[g].Rref * gather(uref + k * NU, g, nullptr, true, 0) : V{};
      }
  }

  void store(float* x_out, float* u_out) const {
    const Memory& m = *mem_;
    for (int k = 0; k < N; k++)
      for (int g = 0; g < G; g++) {
        const int n = std::min(W, NU - g * W);
        for (int s = 0; s < NS; s++) {
          const F f = __builtin_convertvector(m.x[k][g][s], F);
          float* dst = x_out + k * NX;
          if (map_.contiguous && n == W) storeu(dst + s * NU + g * W, f);
          else
            for (int l = 0; l < n; l++) dst[map_.state[s][g * W + l]] = f[l];
        }
        if (k < M) {
          const F f = __builtin_convertvector(m.u[k][g], F);
          float* dst = u_out + k * NU + g * W;
          if (n == W) storeu(dst, f);
          else
            for (int l = 0; l < n; l++) dst[l] = f[l];
        }
      }
  }

  Options opt_;
  AxisMap<NX, NU> map_;
  Axis axis_[G];
  std::unique_ptr<Memory> mem_;
  bool has_f_ = false, state_box_ = false, has_interior_ = false;
  int shift_ = 1;  // stages by which the next solve moves the active set
  V interior_[G];  // strictly feasible inputs
};

}  // namespace ampc
