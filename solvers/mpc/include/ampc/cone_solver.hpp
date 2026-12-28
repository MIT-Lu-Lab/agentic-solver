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

// Solver for three decoupled single-input axes whose inputs are coupled by a second-order cone,
//   |(u_0, u_1)| <= mu u_2,   umin <= u <= umax,
// e.g. rocket landing with a thrust cone.
//
// Warm-started solves use a primal-dual active-set method, i.e. Newton's method for the natural
// residual u = P(u + l) of the box and of the cone with multipliers l. The current point u + l
// selects a face of the constraints at every stage; the step solves the LQR problem on these faces.
//  * Constrained input directions are eliminated. A stage with an active cone surface and an active
//    bound has a single free direction, and its Riccati step is a rank-one update.
//  * Axes are only coupled in front of a stage with an active cone surface. The stages behind it
//    run with one axis per SIMD lane, those behind the last active constraint use factors computed
//    offline.
//  * Neighboring stages release their constraints one at a time, see check().
//
// Cold starts and the rare instances on which the active set does not settle are handled by a
// primal-dual interior point method (Nesterov-Todd direction), which takes a nearly constant number
// of iterations. On short horizons, its late iterates identify the faces well enough to finish with
// the active set. On long ones, some faces stay undecided until the end and this costs time.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "decoupling.hpp"
#include "problem.hpp"
#include "simd.hpp"

namespace ampc {

template <int NX, int N>
class ConeSolver {
  using T = double;
  static constexpr int NU = 3, NS = NX / NU, M = N - 1;
  static constexpr int SYM = NS * (NS + 1) / 2;
  using V = Vec<T, 4>;
  using I = decltype(V{} < V{});
  using F = Vec<float, 4>;
  static constexpr int sym(int i, int j) { return i <= j ? j * (j + 1) / 2 + i : sym(j, i); }

  struct M3 {  // 3 x 3 matrix, columns in lanes 0..2
    V c[3];
  };
  enum Region : int { kInside = 0, kSurface = 1, kApex = 2 };
  // Constraints taken as active at a stage. On the cone surface the inputs are
  // u = u0 + sum_{j < free} e_j v_j, otherwise the inputs in `fixed` have the value u0.
  struct Face {
    int region = kInside, free = 0;
    I fixed{};        // inputs at a bound
    V u0{}, e[2] = {};
    V n{}, t{};       // normal (nx, ny, -mu) and tangent (-ny, nx, 0) of the cone
    T wt = 0;         // curvature of the cone along t times its multiplier
  };
  struct DiagFactor {
    V P[SYM], K[NS], h[NS], inv;
  };
  // Riccati factors of a stage with coupled axes. The feedback is u = -d - K x or, on the cone
  // surface, v = -k - L x.
  struct FullFactor {
    M3 P[NS][NS], K[NS];
    V L[2][NS];
    T k[2];
  };
  struct Vectors {
    V p[NS], d, r, q[NS];
  };

 public:
  void setup(const Problem<NX, NU, N>& pb, const AxisMap<NX, NU>& map, const Options& opt) {
    opt_ = opt;
    map_ = map;
    mu_ = pb.cone_mu;
    imu2_ = 1 / (1 + mu_ * mu_);
    mem_ = std::make_unique<Memory>();
    ax_ = Axis{};
    ax_.R = splat<V>(T(1));  // unused lane
    ax_.umax = splat<V>(kUnbounded);
    ax_.umin = -ax_.umax;
    for (int a = 0; a < NU; a++) {
      ax_.R[a] = pb.R[a];
      ax_.Rref[a] = -pb.Rref[a];
      ax_.umin[a] = std::max<T>(pb.umin[a], -kUnbounded);
      ax_.umax[a] = std::min<T>(pb.umax[a], kUnbounded);
      for (int s = 0; s < NS; s++) {
        const int i = map.state[s][a];
        ax_.b[s][a] = pb.B[i * NU + a];
        ax_.f[s][a] = pb.f[i];
        ax_.Q[s][a] = pb.Q[i];
        ax_.Qref[s][a] = -pb.Qref[i];
        for (int t = 0; t < NS; t++) {
          const int j = map.state[t][a];
          ax_.A[s][t][a] = pb.A[i * NX + j];
          ax_.Pref[s][t][a] = -pb.Pref[i * NX + j];
          ax_.PN[sym(s, t)][a] = 0.5 * (pb.P[i * NX + j] + pb.P[j * NX + i]);
        }
      }
    }
    chain_ = true;
    for (int s = 0; s < NS; s++)
      for (int a = 0; a < NU; a++) {
        for (int t = 0; t < s; t++) chain_ &= ax_.A[s][t][a] == 0;
        ax_.Qd[s][a] = V{};
        ax_.Qd[s][a][a] = ax_.Q[s][a];
        ax_.bs[s][a] = splat<V>(ax_.b[s][a]);
        for (int t = 0; t < NS; t++) ax_.As[s][t][a] = splat<V>(ax_.A[s][t][a]);
      }
    Memory& m = *mem_;
    std::copy(ax_.PN, ax_.PN + SYM, m.unc[M].P);
    for (int k = M - 1; k >= 0; k--) diag_factor(m.unc[k + 1].P, I{}, m.unc[k]);
    find_interior();
    reset();
  }

  void reset() {
    Memory& m = *mem_;
    for (int k = 0; k < M; k++) {
      m.ybox[k] = m.ycone[k] = V{};
      m.face[k] = Face{};
    }
    warm_ = false;
  }

  Info solve(const float* x0, const float* xref, const float* uref, float* x_out, float* u_out) {
    load_linear_terms(x0, xref, uref);
    Info info;
    info.iters = 0;
    info.status = Status::kMaxIter;
    if (warm_ || !has_interior_) {
      const int limit = has_interior_ ? std::min(kActiveSetIters, opt_.max_iter) : opt_.max_iter;
      if (chain_) active_set<true>(limit, info);
      else active_set<false>(limit, info);
    }
    if (info.status != Status::kSolved && has_interior_) {
      if (chain_) interior_point<true>(info);
      else interior_point<false>(info);
    }
    warm_ = info.status == Status::kSolved;
    store(x_out, u_out);
    return info;
  }

  void duals(float* lam_u, float* lam_x, float* lam_cone) const {
    const Memory& m = *mem_;
    std::fill(lam_x, lam_x + M * NX, 0.f);
    for (int k = 0; k < M; k++)
      for (int a = 0; a < NU; a++) {
        lam_u[k * NU + a] = float(m.ybox[k][a]);
        lam_cone[k * NU + a] = float(m.ycone[k][a]);
      }
  }

 private:
  struct Axis {
    V A[NS][NS], b[NS], f[NS], Q[NS], R, PN[SYM], Qref[NS], Rref, Pref[NS][NS], umin, umax;
    V bs[NS][3], As[NS][NS][3], Qd[NS][3];  // broadcast copies, columns of diag(Q)
  };
  struct Memory {
    DiagFactor unc[N], diag[N];
    FullFactor full[N];
    Vectors vec[N];
    Face face[M];
    V x[N][NS], u[M];
    V ybox[M], ycone[M];  // multipliers
    // Interior point method: Newton iterate, steps, multipliers of the bounds and of
    // (mu u_2, u_0, u_1) in the cone.
    V xn[N][NS], un[M], du[M];
    V zup[M], zlo[M], zc[M], dzup[M], dzlo[M], dzc[M];
    Vectors inc[N];
    V grad[M];
    struct {
      V g, sinv;
      T ieta2;
    } scaling[M];
  };

  static constexpr T kUnbounded = 1e8;
  static constexpr int kActiveSetIters = 8;
  // Switch from the interior point method to at most kFinishIters active-set iterations: after
  // kFinishFirst iterations, and if this fails, again after every kFinishPause.
  static constexpr bool kFinish = N <= 16;
  static constexpr int kFinishFirst = 10, kFinishPause = 3, kFinishIters = 6;
  static constexpr T kMinCentering = 0.05, kInitialBarrier = 0.1, kMinBarrier = 0.01;

  // --- small linear algebra ---
  template <int J>
  static AMPC_INLINE V lane(V v) {
    return __builtin_shuffle(v, I{J, J, J, J});
  }
  static AMPC_INLINE V mul(const M3& A, V v) {
    return A.c[0] * lane<0>(v) + A.c[1] * lane<1>(v) + A.c[2] * lane<2>(v);
  }
  static AMPC_INLINE M3 mul(const M3& A, const M3& B) {
    return {mul(A, B.c[0]), mul(A, B.c[1]), mul(A, B.c[2])};
  }
  // The unused fourth lane of the result is arbitrary.
  static AMPC_INLINE M3 transpose(const M3& A) {
    const V t0 = __builtin_shuffle(A.c[0], A.c[1], I{0, 4, 2, 6});  // a00 a01 a20 a21
    const V t1 = __builtin_shuffle(A.c[0], A.c[1], I{1, 5, 3, 7});  // a10 a11 .
    return {__builtin_shuffle(t0, A.c[2], I{0, 1, 4, 3}), __builtin_shuffle(t1, A.c[2], I{0, 1, 5, 3}),
            __builtin_shuffle(t0, A.c[2], I{2, 3, 6, 1})};
  }
  static AMPC_INLINE V cross(V a, V b) {
    const V r = a * __builtin_shuffle(b, I{1, 2, 0, 3}) - b * __builtin_shuffle(a, I{1, 2, 0, 3});
    return __builtin_shuffle(r, I{1, 2, 0, 3});
  }
  static AMPC_INLINE T dot(V a, V b) {
    const V p = a * b;
    return p[0] + p[1] + p[2];
  }
  // Two ways to solve with a symmetric positive definite 3 x 3 matrix: the explicit inverse is
  // faster, the factorization is backward stable for any conditioning.
  struct Inverse {
    M3 S;
    explicit AMPC_INLINE Inverse(const M3& H) {
      const V a = cross(H.c[1], H.c[2]), b = cross(H.c[2], H.c[0]), c = cross(H.c[0], H.c[1]);
      const V idet = splat<V>(1 / dot(H.c[0], a));
      S = {a * idet, b * idet, c * idet};
    }
    AMPC_INLINE V apply(V v) const { return mul(S, v); }
  };
  struct Ldl {
    T l10, l20, l21, i0, i1, i2;
    explicit AMPC_INLINE Ldl(const M3& H) {
      i0 = 1 / H.c[0][0];
      l10 = H.c[0][1] * i0;
      l20 = H.c[0][2] * i0;
      i1 = 1 / (H.c[1][1] - l10 * H.c[0][1]);
      const T a21 = H.c[1][2] - l20 * H.c[0][1];
      l21 = a21 * i1;
      i2 = 1 / (H.c[2][2] - l20 * H.c[0][2] - l21 * a21);
    }
    // Solves for three right-hand sides given and returned as rows.
    AMPC_INLINE void solve_rows(V (&r)[3]) const {
      r[1] -= splat<V>(l10) * r[0];
      r[2] = (r[2] - splat<V>(l20) * r[0] - splat<V>(l21) * r[1]) * splat<V>(i2);
      r[1] = r[1] * splat<V>(i1) - splat<V>(l21) * r[2];
      r[0] = r[0] * splat<V>(i0) - splat<V>(l10) * r[1] - splat<V>(l20) * r[2];
    }
    AMPC_INLINE V apply(V v) const {
      const T y0 = v[0], y1 = v[1] - l10 * y0, y2 = v[2] - l20 * y0 - l21 * y1;
      const T x2 = y2 * i2, x1 = y1 * i1 - l21 * x2, x0 = y0 * i0 - l10 * x1 - l20 * x2;
      return V{x0, x1, x2, 0};
    }
  };

  // --- constraints ---
  struct ConePoint {
    int region;
    T r, t;  // |(w_0, w_1)|, height of the projection
  };
  AMPC_INLINE ConePoint classify(V w) const {
    const T r = std::sqrt(w[0] * w[0] + w[1] * w[1]);
    if (r <= mu_ * w[2]) return {kInside, r, w[2]};
    if (mu_ * r <= -w[2]) return {kApex, r, 0};
    return {kSurface, r, (mu_ * r + w[2]) * imu2_};
  }
  AMPC_INLINE V cone_project(V w) const {
    const ConePoint c = classify(w);
    if (c.region == kInside) return w;
    if (c.region == kApex) return V{};
    const T s = mu_ * c.t / c.r;
    return V{s * w[0], s * w[1], c.t, 0};
  }
  AMPC_INLINE V box_project(V w) const { return vmin(ax_.umax, vmax(ax_.umin, w)); }

  // --- algorithms ---
  template <bool Chain>
  void active_set(int max_iter, Info& info) {
    for (int it = 0; it < max_iter; it++) {
      info.iters++;
      backward<Chain>();
      forward();
      if (check()) {
        info.status = Status::kSolved;
        return;
      }
    }
  }

  // The face of the constraints on which u + l is projected.
  AMPC_INLINE void make_face(V u, V lbox, V lcone, Face& f) const {
    const V wb = u + lbox, w = u + lcone;
    const I up = wb > ax_.umax, lo = wb < ax_.umin;
    f.fixed = up | lo;
    f.u0 = up ? ax_.umax : lo ? ax_.umin : V{};
    const ConePoint c = classify(w);
    f.region = c.region;
    if (c.region == kInside) return;
    if (c.region == kApex) return pin_to_apex(f);
    if (any(f.fixed) && !consistent_bounds(wb, w, f)) return;
    // Curvature: with s = |P(w)| / |w| in the horizontal plane, l = (1 - s) / s u along t.
    const T s = std::max(mu_ * c.t / c.r, T(1e-9));
    const T nx = w[0] / c.r, ny = w[1] / c.r;
    f.wt = (1 - s) / s;
    f.n = V{nx, ny, -mu_, 0};
    f.t = V{-ny, nx, 0, 0};
    f.free = 1;
    if (f.fixed[0]) {
      f.u0[2] = nx * f.u0[0] / mu_;
      f.e[0] = V{0, mu_, ny, 0};
    } else if (f.fixed[1]) {
      f.u0[2] = ny * f.u0[1] / mu_;
      f.e[0] = V{mu_, 0, nx, 0};
    } else {
      f.e[0] = f.t;
      f.e[1] = V{mu_ * nx, mu_ * ny, 1, 0};
      f.free = f.fixed[2] ? 1 : 2;
      f.u0 = f.e[1] * splat<V>(f.u0[2]);
    }
  }
  static AMPC_INLINE void pin_to_apex(Face& f) {
    f.region = kApex;
    f.fixed = I{-1, -1, -1, -1};
    f.u0 = V{};
  }
  // Removes bounds that contradict an active cone surface. Returns false if the remaining
  // constraints determine the input, in which case the face is complete.
  bool consistent_bounds(V wb, V w, Face& f) const {
    auto release = [&](int i) { f.fixed[i] = 0, f.u0[i] = 0; };
    if (f.fixed[2] && f.u0[2] <= 0) release(2);
    if (f.fixed[0] && f.fixed[1] && f.fixed[2]) {
      // A corner of the box inside the cone needs no cone constraint. Otherwise the horizontal
      // bound that is exceeded least is dropped.
      if (classify(f.u0).region == kInside) {
        f.region = kInside;
        return false;
      }
      const V over = vmax(wb - ax_.umax, ax_.umin - wb);
      release(over[0] < over[1] ? 0 : 1);
    }
    const bool horizontal = f.fixed[0] || f.fixed[1];
    if (!horizontal || (!f.fixed[2] && !(f.fixed[0] && f.fixed[1]))) return true;
    if (f.fixed[2]) {
      const int i = f.fixed[0] ? 0 : 1;
      const T rest = mu_ * mu_ * f.u0[2] * f.u0[2] - f.u0[i] * f.u0[i];
      if (rest <= 0) {
        release(i);
        return true;
      }
      f.u0[1 - i] = std::copysign(std::sqrt(rest), w[1 - i]);
    } else {
      f.u0[2] = std::sqrt(f.u0[0] * f.u0[0] + f.u0[1] * f.u0[1]) / mu_;
      if (f.u0[2] == 0) {
        pin_to_apex(f);
        return false;
      }
    }
    f.free = 0;
    f.n = f.u0 * splat<V>(1 / (mu_ * f.u0[2]));
    f.n[2] = -mu_;
    f.t = V{};
    f.wt = 0;
    return false;
  }

  template <bool Chain>
  void backward() {
    Memory& m = *mem_;
    int k = M - 1;
    for (; k >= 0; k--) {
      const Face& f = m.face[k];
      if (f.region != kInside || any(f.fixed)) break;
      diag_vector(m.unc[k + 1].P, m.vec[k + 1].p, V{}, m.unc[k], m.vec[k]);
    }
    kdiag_ = k;
    const V* Pd = m.unc[k + 1].P;
    for (; k >= 0 && m.face[k].region != kSurface; k--) {
      diag_factor(Pd, m.face[k].fixed, m.diag[k]);
      diag_vector(Pd, m.vec[k + 1].p, m.face[k].u0, m.diag[k], m.vec[k]);
      Pd = m.diag[k].P;
    }
    kfull_ = k;
    if (k >= 0) expand(Pd, m.full[k + 1].P);
    for (; k >= 0; k--) {
      const Face& f = m.face[k];
      const auto& P = m.full[k + 1].P;
      const V* p = m.vec[k + 1].p;
      if (f.region != kSurface) box_step<Chain>(P, p, f, m.full[k], m.vec[k]);
      else if (f.free == 1) surface_step<1, Chain>(P, p, f, m.full[k], m.vec[k]);
      else if (f.free == 2) surface_step<2, Chain>(P, p, f, m.full[k], m.vec[k]);
      else surface_step<0, Chain>(P, p, f, m.full[k], m.vec[k]);
    }
  }

  // Q + A'PA for a full P.
  template <bool Chain>
  AMPC_INLINE void propagate(const M3 (&P)[NS][NS], M3 (&R)[NS][NS]) const {
    const Axis& ax = ax_;
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++) {
      M3 PA[NS];
#pragma GCC unroll 4
      for (int r = 0; r < (Chain ? t + 1 : NS); r++)
#pragma GCC unroll 4
        for (int j = 0; j < 3; j++) {
          V e = P[r][0].c[j] * ax.As[0][t][j];
#pragma GCC unroll 4
          for (int q = 1; q < (Chain ? t + 1 : NS); q++) e += P[r][q].c[j] * ax.As[q][t][j];
          PA[r].c[j] = e;
        }
#pragma GCC unroll 4
      for (int s = 0; s <= t; s++)
#pragma GCC unroll 4
        for (int j = 0; j < 3; j++) {
          V c = ax.A[0][s] * PA[0].c[j];
#pragma GCC unroll 4
          for (int r = 1; r < (Chain ? s + 1 : NS); r++) c += ax.A[r][s] * PA[r].c[j];
          if (s == t) c += ax.Qd[s][j];
          R[s][t].c[j] = c;
        }
    }
  }
  static AMPC_INLINE void mirror(M3 (&P)[NS][NS]) {
#pragma GCC unroll 4
    for (int t = 1; t < NS; t++)
#pragma GCC unroll 4
      for (int s = 0; s < t; s++) P[t][s] = transpose(P[s][t]);
  }
  // Gradient of the next cost-to-go at x_{k+1} = f + B u0.
  AMPC_INLINE void shifted_gradient(const M3 (&P)[NS][NS], const V* pe, V u0, V* gr) const {
    V c[NS];
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) c[s] = ax_.f[s] + ax_.b[s] * u0;
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) {
      gr[s] = pe[s];
#pragma GCC unroll 4
      for (int t = 0; t < NS; t++) gr[s] += mul(P[s][t], c[t]);
    }
  }

  // H += B'PB, h = B'PA by blocks of A.
  template <bool Chain>
  AMPC_INLINE void input_terms(const M3 (&P)[NS][NS], M3& H, M3 (&h)[NS]) const {
    const Axis& ax = ax_;
    M3 BP[NS];
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++)
#pragma GCC unroll 4
      for (int j = 0; j < 3; j++) {
        V c = ax.b[0] * P[0][t].c[j];
#pragma GCC unroll 4
        for (int s = 1; s < NS; s++) c += ax.b[s] * P[s][t].c[j];
        BP[t].c[j] = c;
        H.c[j] += c * ax.bs[t][j];
      }
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++)
#pragma GCC unroll 4
      for (int j = 0; j < 3; j++) {
        V c = BP[0].c[j] * ax.As[0][t][j];
#pragma GCC unroll 4
        for (int r = 1; r < (Chain ? t + 1 : NS); r++) c += BP[r].c[j] * ax.As[r][t][j];
        h[t].c[j] = c;
      }
  }
  // Subtracts h'K from the propagated cost-to-go and completes its gradient for u = -z - K x.
  AMPC_INLINE void downdate(const M3 (&h)[NS], FullFactor& out, const V* gr, V z,
                            Vectors& v) const {
    M3 ht[NS];
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++) ht[t] = transpose(h[t]);
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++)
#pragma GCC unroll 4
      for (int s = 0; s <= t; s++) {
        const M3 hk = mul(ht[s], out.K[t]);
#pragma GCC unroll 4
        for (int j = 0; j < 3; j++) out.P[s][t].c[j] -= hk.c[j];
      }
    mirror(out.P);
    finish_gradient(gr, [&](int i) { return mul(ht[i], z); }, v);
  }

  // Stage on the cone surface with F free directions.
  template <int F, bool Chain>
  AMPC_INLINE void surface_step(const M3 (&P)[NS][NS], const V* pe, const Face& f,
                                FullFactor& out, Vectors& v) const {
    const Axis& ax = ax_;
    V gr[NS];
    shifted_gradient(P, pe, f.u0, gr);
    propagate<Chain>(P, out.P);
    V G[F ? F : 1][NS];
    if constexpr (F > 0) {
      V qe[F], qu = v.r + ax.R * f.u0 + f.t * splat<V>(f.wt * dot(f.t, f.u0));
#pragma GCC unroll 4
      for (int s = 0; s < NS; s++) qu += ax.b[s] * gr[s];
#pragma GCC unroll 2
      for (int j = 0; j < F; j++) {
        V be[NS], Y[NS];
#pragma GCC unroll 4
        for (int s = 0; s < NS; s++) be[s] = ax.b[s] * f.e[j];
        qe[j] = ax.R * f.e[j] + f.t * splat<V>(f.wt * dot(f.t, f.e[j]));
#pragma GCC unroll 4
        for (int s = 0; s < NS; s++) {
          Y[s] = mul(P[s][0], be[0]);
#pragma GCC unroll 4
          for (int t = 1; t < NS; t++) Y[s] += mul(P[s][t], be[t]);
          qe[j] += ax.b[s] * Y[s];
        }
#pragma GCC unroll 4
        for (int t = 0; t < NS; t++) {
          G[j][t] = ax.A[0][t] * Y[0];
#pragma GCC unroll 4
          for (int s = 1; s < (Chain ? t + 1 : NS); s++) G[j][t] += ax.A[s][t] * Y[s];
        }
      }
      if constexpr (F == 1) {
        const T inv = 1 / dot(f.e[0], qe[0]);
        out.k[0] = inv * dot(f.e[0], qu);
#pragma GCC unroll 4
        for (int t = 0; t < NS; t++) out.L[0][t] = G[0][t] * splat<V>(inv);
      } else {
        const T a = dot(f.e[0], qe[0]), b = dot(f.e[0], qe[1]), c = dot(f.e[1], qe[1]);
        const T idet = 1 / (a * c - b * b), r0 = dot(f.e[0], qu), r1 = dot(f.e[1], qu);
        const T ia = c * idet, ib = -b * idet, id = a * idet;
        out.k[0] = ia * r0 + ib * r1;
        out.k[1] = ib * r0 + id * r1;
#pragma GCC unroll 4
        for (int t = 0; t < NS; t++) {
          out.L[0][t] = G[0][t] * splat<V>(ia) + G[1][t] * splat<V>(ib);
          out.L[1][t] = G[0][t] * splat<V>(ib) + G[1][t] * splat<V>(id);
        }
      }
#pragma GCC unroll 4
      for (int t = 0; t < NS; t++)
#pragma GCC unroll 2
        for (int j = 0; j < F; j++) {
          const V l[3] = {lane<0>(out.L[j][t]), lane<1>(out.L[j][t]), lane<2>(out.L[j][t])};
#pragma GCC unroll 4
          for (int s = 0; s <= t; s++)
#pragma GCC unroll 4
            for (int i = 0; i < 3; i++) out.P[s][t].c[i] -= G[j][s] * l[i];
        }
    }
    mirror(out.P);
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++) {
      V s = v.q[t];
#pragma GCC unroll 4
      for (int r = 0; r < (Chain ? t + 1 : NS); r++) s += ax.A[r][t] * gr[r];
#pragma GCC unroll 2
      for (int j = 0; j < F; j++) s -= G[j][t] * splat<V>(out.k[j]);
      v.p[t] = s;
    }
  }

  // Stage without an active cone surface, in front of stages that couple the axes.
  template <bool Chain>
  void box_step(const M3 (&P)[NS][NS], const V* pe, const Face& f, FullFactor& out,
                Vectors& v) const {
    const Axis& ax = ax_;
    V gr[NS];
    shifted_gradient(P, pe, f.u0, gr);
    propagate<Chain>(P, out.P);
    M3 H = diagonal(ax.R), h[NS];
    input_terms<Chain>(P, H, h);
    V qu = v.r;
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) qu += ax.b[s] * gr[s];
    // The rows and columns of fixed inputs are replaced by those of the identity.
    const V one = f.fixed ? V{} : splat<V>(T(1));
#pragma GCC unroll 4
    for (int j = 0; j < 3; j++) {
      H.c[j] *= one * splat<V>(one[j]);
      H.c[j][j] += 1 - one[j];
#pragma GCC unroll 4
      for (int t = 0; t < NS; t++) h[t].c[j] *= one;
    }
    const Inverse S(H);
    const V z = S.apply(qu * one);
    v.d = z - f.u0;
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++)
#pragma GCC unroll 4
      for (int j = 0; j < 3; j++) out.K[t].c[j] = S.apply(h[t].c[j]);
    downdate(h, out, gr, z, v);
  }

  // Rolls out the policy.
  void forward() {
    Memory& m = *mem_;
    for (int k = 0; k <= kfull_; k++) {
      const V* x = m.x[k];
      const Face& f = m.face[k];
      const FullFactor& fc = m.full[k];
      V u;
      if (f.region == kSurface) {
        u = f.u0;
#pragma GCC unroll 2
        for (int j = 0; j < f.free; j++) {
          V a = fc.L[j][0] * x[0];
#pragma GCC unroll 4
          for (int s = 1; s < NS; s++) a += fc.L[j][s] * x[s];
          u -= f.e[j] * splat<V>(a[0] + a[1] + a[2] + fc.k[j]);
        }
      } else {
        u = -m.vec[k].d;
#pragma GCC unroll 4
        for (int s = 0; s < NS; s++) u -= mul(fc.K[s], x[s]);
      }
      m.u[k] = u;
      dynamics(x, u, m.x[k + 1]);
    }
    for (int k = kfull_ + 1; k < M; k++) {
      const V* K = k > kdiag_ ? m.unc[k].K : m.diag[k].K;
      V u = -m.vec[k].d;
#pragma GCC unroll 4
      for (int s = 0; s < NS; s++) u -= K[s] * m.x[k][s];
      m.u[k] = u;
      dynamics(m.x[k], u, m.x[k + 1]);
    }
  }

  // Adjoint sweep: gradient of the cost, multipliers, optimality test and the next faces. The
  // multipliers balance the gradient exactly. The point z = P(u + l) is feasible and has the exact
  // multiplier l + u - z, hence |u - z| bounds the primal and the dual residual. This is the
  // termination test of ADMM with unit penalty.
  //
  // If neighboring stages want to release constraints together, usually one of them (a switching
  // time) is the cause for all. Only the stage with the largest residual is released then; releasing
  // all of them leads to cycling if the inputs are cheap.
  bool check() {
    Memory& m = *mem_;
    const V tol = splat<V>(T(std::min(opt_.tol_pri, opt_.tol_dua)));
    V mu[NS];
    terminal_gradient(m.x[M], mu);
    I bad{};
    int released = -1;  // stage that was released last
    T released_residual = 0;
    Face kept;
    for (int k = M - 1; k >= 0; k--) {
      Face& f = m.face[k];
      const V u = m.u[k], a = -input_gradient(k, u, mu);
      adjoint(k, m.x[k], mu);
      V lbox{};
      if (f.region == kInside) {
        lbox = f.fixed ? a : V{};
      } else if (f.region == kSurface && any(f.fixed)) {
        // a = lbox + yn n + yt t with lbox = 0 for the inputs that are not at a bound
        const T yt = f.wt * dot(f.t, u);
        T yn;
        if (!f.fixed[2]) yn = -a[2] / mu_;
        else if (f.fixed[0]) yn = (a[1] - yt * f.t[1]) / f.n[1];
        else if (f.fixed[1]) yn = (a[0] - yt * f.t[0]) / f.n[0];
        else yn = f.n[0] * a[0] + f.n[1] * a[1];
        lbox = f.fixed ? a - f.n * splat<V>(yn) - f.t * splat<V>(yt) : V{};
      }
      const V lcone = a - lbox;
      const V rbox = u - box_project(u + lbox), rcone = u - cone_project(u + lcone);
      const V res = vmax(rbox, -rbox) + vmax(rcone, -rcone);
      bad |= res > tol;
      m.ybox[k] = lbox;
      m.ycone[k] = lcone;

      const Face old = f;
      make_face(u, lbox, lcone, f);
      if (!any(old.fixed & ~f.fixed) && (old.region == kInside || f.region == old.region)) {
        released = -1;
        continue;
      }
      const T residual = std::max({res[0], res[1], res[2]});
      if (released >= 0) {
        if (residual <= released_residual) {
          f = old;
          continue;
        }
        m.face[released] = kept;
      }
      released = k;
      released_residual = residual;
      kept = old;
    }
    return !any(bad);
  }

  // The iterates stay strictly inside the input set, so slacks are functions of u. Complementarity
  // is linearized in the Nesterov-Todd scaling; the dual residual shrinks with the step length.
  // The recursion runs in increments (dx, du), which avoids cancellation between large weights.
  template <bool Chain>
  void interior_point(Info& info) {
    Memory& m = *mem_;
    const V tol = splat<V>(T(0.3 * std::min(opt_.tol_pri, opt_.tol_dua)));
    const T min_target = T(kMinBarrier * opt_.tol_pri * opt_.tol_dua);
    for (int k = 0; k < M; k++) m.u[k] = interior_;
    rollout(m.u, m.x);
    cost_gradient(m.x, m.u);
    const T mu0 = initial_barrier();
    for (int k = 0; k < M; k++) {
      m.zup[k] = splat<V>(mu0) / (ax_.umax - m.u[k]);
      m.zlo[k] = splat<V>(mu0) / (m.u[k] - ax_.umin);
      m.zc[k] = splat<V>(mu0) * cone_inverse(cone_slack(m.u[k]));
    }
    T alpha = 0;
    for (int it = 1; info.iters < opt_.max_iter; it++) {
      info.iters++;
      T gap = 0;
      for (int k = 0; k < M; k++)
        gap += dot(ax_.umax - m.u[k], m.zup[k]) + dot(m.u[k] - ax_.umin, m.zlo[k]) +
               dot(cone_slack(m.u[k]), m.zc[k]);
      const T target =
          std::max(gap / (7 * M) * std::clamp((1 - alpha) * (1 - alpha), kMinCentering, T(0.5)),
                   min_target);
      const V vt = splat<V>(target);

      expand(ax_.PN, m.full[M].P);
      terminal_gradient(m.x[M], m.inc[M].p);
      for (int k = M - 1; k >= 0; k--) {
        const V u = m.u[k], su = ax_.umax - u, sl = u - ax_.umin, s = cone_slack(u);
        M3 H = diagonal(ax_.R + m.zup[k] / su + m.zlo[k] / sl);
        // H += L' W^-2 L with W^-2 = eta^-2 (2 q q' - J) and the cone slack s = L u
        const V sinv = cone_inverse(s);
        T ieta2;
        const V g = cone_scaling(s, m.zc[k], ieta2);
        m.scaling[k] = {g, sinv, ieta2};
        const V d{ieta2, ieta2, -mu_ * mu_ * ieta2, 0};
        for (int j = 0; j < 3; j++) {
          H.c[j] += g * splat<V>(2 * ieta2 * g[j]);
          H.c[j][j] += d[j];
        }
        Vectors& v = m.inc[k];
        for (int i = 0; i < NS; i++) v.q[i] = m.vec[k].q[i] + ax_.Q[i] * m.x[k][i];
        const V grad = m.vec[k].r + ax_.R * u + vt / su - vt / sl - vt * cone_adjoint(sinv);
        barrier_step<Chain>(m.full[k + 1].P, m.inc[k + 1].p, H, grad, m.full[k], v);
      }

      T amax = 1;
      V dx[NS] = {};
      for (int k = 0; k < M; k++) {
        V du = -m.inc[k].d, dxn[NS];
        for (int s = 0; s < NS; s++) du -= mul(m.full[k].K[s], dx[s]);
        for (int s = 0; s < NS; s++) {
          dxn[s] = ax_.b[s] * du;
          for (int t = 0; t < NS; t++) dxn[s] += ax_.A[s][t] * dx[t];
        }
        std::copy(dxn, dxn + NS, dx);
        const V u = m.u[k], su = ax_.umax - u, sl = u - ax_.umin, s = cone_slack(u);
        m.du[k] = du;
        m.un[k] = u + du;
        const V zup = (vt + m.zup[k] * du) / su, zlo = (vt - m.zlo[k] * du) / sl;
        const auto& [g, sinv, ieta2] = m.scaling[k];
        // W^-2 L du = eta^-2 (2 q (g'du) - J L du), q = (w_0, -w_1, -w_2)
        const V ds = cone_slack(du), q{g[2] / mu_, g[0], g[1], 0};
        const V zc = vt * sinv -
                     splat<V>(ieta2) * (q * splat<V>(2 * dot(g, du)) - ds * V{1, -1, -1, 1});
        m.dzup[k] = zup - m.zup[k];
        m.dzlo[k] = zlo - m.zlo[k];
        m.dzc[k] = zc - m.zc[k];
        amax = std::min({amax, box_step(su, -du), box_step(sl, du), box_step(m.zup[k], m.dzup[k]),
                         box_step(m.zlo[k], m.dzlo[k]), cone_step(s, ds),
                         cone_step(m.zc[k], m.dzc[k])});
      }
      if (accept_interior(tol)) {
        info.status = Status::kSolved;
        return;
      }
      alpha = std::min<T>(1, T(0.995) * amax);
      const V va = splat<V>(alpha);
      for (int k = 0; k < M; k++) {
        m.u[k] += va * m.du[k];
        m.zup[k] += va * m.dzup[k];
        m.zlo[k] += va * m.dzlo[k];
        m.zc[k] += va * m.dzc[k];
      }
      if (kFinish && it >= kFinishFirst && (it - kFinishFirst) % kFinishPause == 0) {
        std::copy(m.u, m.u + M, m.un);
        for (int k = 0; k < M; k++)
          make_face(m.u[k], m.zup[k] - m.zlo[k], -cone_adjoint(m.zc[k]), m.face[k]);
        active_set<Chain>(std::min(kFinishIters, opt_.max_iter - info.iters), info);
        if (info.status == Status::kSolved) return;
        std::copy(m.un, m.un + M, m.u);
      }
      rollout(m.u, m.x);
    }
  }

  // KKT test for the full Newton step, with the same measure as in check(). Here stationarity is
  // evaluated explicitly: the cost gradient has to be balanced by the multipliers.
  bool accept_interior(V tol) {
    Memory& m = *mem_;
    auto residual = [&](int k, V& lbox, V& lcone) {
      const V u = m.un[k];
      lbox = m.zup[k] + m.dzup[k] - m.zlo[k] - m.dzlo[k];
      lcone = -cone_adjoint(m.zc[k] + m.dzc[k]);
      const V rbox = u - box_project(u + lbox), rcone = u - cone_project(u + lcone);
      return vmax(rbox, -rbox) + vmax(rcone, -rcone);
    };
    V lbox, lcone;
    for (int k = 0; k < M; k++)
      if (any(residual(k, lbox, lcone) > tol)) return false;
    std::copy(m.x[0], m.x[0] + NS, m.xn[0]);
    rollout(m.un, m.xn);
    cost_gradient(m.xn, m.un);
    for (int k = 0; k < M; k++) {
      const V r = residual(k, lbox, lcone), rdual = m.grad[k] + lbox + lcone;
      if (any(r + vmax(rdual, -rdual) > tol)) return false;
    }
    for (int k = 0; k < M; k++) residual(k, m.ybox[k], m.ycone[k]);
    std::swap(m.u, m.un);
    std::swap(m.x, m.xn);
    for (int k = 0; k < M; k++) make_face(m.u[k], m.ybox[k], m.ycone[k], m.face[k]);
    return true;
  }

  // Gradient of the cost with respect to the inputs along a trajectory.
  void cost_gradient(const V (*x)[NS], const V* u) {
    Memory& m = *mem_;
    V mu[NS];
    terminal_gradient(x[M], mu);
    for (int k = M - 1; k >= 0; k--) {
      m.grad[k] = input_gradient(k, u[k], mu);
      adjoint(k, x[k], mu);
    }
  }
  AMPC_INLINE void terminal_gradient(const V* x, V* mu) const {
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) {
      mu[s] = mem_->vec[M].p[s];
#pragma GCC unroll 4
      for (int t = 0; t < NS; t++) mu[s] += ax_.PN[sym(s, t)] * x[t];
    }
  }
  AMPC_INLINE V input_gradient(int k, V u, const V* mu) const {
    V g = ax_.R * u + mem_->vec[k].r;
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) g += ax_.b[s] * mu[s];
    return g;
  }
  // mu <- Q x + q + A'mu
  AMPC_INLINE void adjoint(int k, const V* x, V* mu) const {
    V next[NS];
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) {
      next[s] = mem_->vec[k].q[s] + ax_.Q[s] * x[s];
#pragma GCC unroll 4
      for (int r = 0; r < NS; r++) next[s] += ax_.A[r][s] * mu[r];
    }
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) mu[s] = next[s];
  }

  // Barrier parameter for which the multipliers match the size of the cost gradient.
  T initial_barrier() const {
    const Memory& m = *mem_;
    V g{};
    for (int k = 0; k < M; k++)
      g += vmax(m.grad[k], -m.grad[k]) * vmin(ax_.umax - m.u[k], m.u[k] - ax_.umin);
    return std::max(kInitialBarrier * (g[0] + g[1] + g[2]) / (3 * M), T(10 * opt_.tol_dua));
  }

  // A point strictly inside the box and the cone.
  void find_interior() {
    const V lo = ax_.umin, hi = ax_.umax;
    V u{};
    for (int a = 0; a < 2; a++) {
      const T margin = T(0.1) * std::min(hi[a] - lo[a], mu_ * hi[2]);
      u[a] = std::max(lo[a] + margin, std::min(hi[a] - margin, T(0)));
    }
    const T zlo = std::max(lo[2], std::sqrt(u[0] * u[0] + u[1] * u[1]) / mu_);
    u[2] = std::min(T(0.5) * (zlo + hi[2]), zlo + T(1e3));
    interior_ = u;
    has_interior_ = mu_ > 0 && lo[0] < hi[0] && lo[1] < hi[1] && zlo < hi[2];
  }

  // The cone constraint as s = L u = (mu u_2, u_0, u_1) in {s_0 >= |(s_1, s_2)|}.
  AMPC_INLINE V cone_slack(V u) const { return V{mu_ * u[2], u[0], u[1], 0}; }
  AMPC_INLINE V cone_adjoint(V z) const { return V{z[1], z[2], mu_ * z[0], 0}; }  // L' z
  static AMPC_INLINE T cone_det(V s) {
    const T r = std::sqrt(s[1] * s[1] + s[2] * s[2]);
    return (s[0] - r) * (s[0] + r);
  }
  static AMPC_INLINE V cone_inverse(V s) {
    return s * V{1, -1, -1, 1} * splat<V>(1 / cone_det(s));
  }
  // Nesterov-Todd scaling point w of (s, z): returns L' J w and 1/eta^2.
  AMPC_INLINE V cone_scaling(V s, V z, T& ieta2) const {
    const T rs = std::sqrt(cone_det(s)), rz = std::sqrt(cone_det(z));
    ieta2 = rz / rs;
    const V a = s * splat<V>(1 / rs), b = z * splat<V>(1 / rz);
    const T c = 1 / std::sqrt(2 * (1 + dot(a, b)));  // 1 / (2 gamma)
    return cone_adjoint((a * V{1, -1, -1, 1} + b) * splat<V>(c));
  }
  static AMPC_INLINE T box_step(V s, V ds) {
    const V r = ds < V{} ? -s / ds : splat<V>(T(2));
    return std::min(std::min(r[0], r[1]), r[2]);
  }
  static AMPC_INLINE T cone_step(V s, V ds) {
    const T a = cone_det(ds), c = cone_det(s), b = s[0] * ds[0] - s[1] * ds[1] - s[2] * ds[2];
    // Smallest positive root of a t^2 + 2 b t + c.
    const T disc = b * b - a * c;
    if (disc < 0 || (b >= 0 && a >= 0)) return 2;
    const T root = c / (-b + std::sqrt(disc));
    return root > 0 ? root : 2;
  }

  // --- Riccati steps ---
  AMPC_INLINE void diag_factor(const V* Pe, I fixed, DiagFactor& fc) const {
    const Axis& ax = ax_;
    V s[NS];
    V quu = ax.R;
#pragma GCC unroll 4
    for (int i = 0; i < NS; i++) {
      s[i] = Pe[sym(i, 0)] * ax.b[0];
#pragma GCC unroll 4
      for (int j = 1; j < NS; j++) s[i] += Pe[sym(i, j)] * ax.b[j];
      quu += s[i] * ax.b[i];
    }
    fc.inv = fixed ? V{} : T(1) / quu;
    V AP[NS][NS];
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++) {
      fc.h[t] = s[0] * ax.A[0][t];
#pragma GCC unroll 4
      for (int r = 1; r < NS; r++) fc.h[t] += s[r] * ax.A[r][t];
      fc.K[t] = fc.h[t] * fc.inv;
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

  // u0: values of the fixed inputs, zero for the others.
  AMPC_INLINE void diag_vector(const V* Pe, const V* pe, V u0, const DiagFactor& fc,
                               Vectors& v) const {
    const Axis& ax = ax_;
    V gr[NS], qu = v.r;
#pragma GCC unroll 4
    for (int i = 0; i < NS; i++) {
      gr[i] = pe[i];
#pragma GCC unroll 4
      for (int j = 0; j < NS; j++) gr[i] += Pe[sym(i, j)] * (ax.f[j] + ax.b[j] * u0);
      qu += ax.b[i] * gr[i];
    }
    const V z = qu * fc.inv;
    v.d = z - u0;
    finish_gradient(gr, [&](int i) { return fc.h[i] * z; }, v);
  }

  template <class Hd>
  AMPC_INLINE void finish_gradient(const V* gr, Hd hd, Vectors& v) const {
#pragma GCC unroll 4
    for (int i = 0; i < NS; i++) {
      V s = v.q[i] - hd(i);
#pragma GCC unroll 4
      for (int r = 0; r < NS; r++) s += ax_.A[r][i] * gr[r];
      v.p[i] = s;
    }
  }

  // Newton step of the interior point method: H contains the scaled barrier terms, the variables
  // are increments, and pe the gradient of the next cost-to-go at dx = 0.
  template <bool Chain>
  void barrier_step(const M3 (&P)[NS][NS], const V* pe, M3 H, V qu, FullFactor& out,
                    Vectors& v) const {
    M3 h[NS];
    propagate<Chain>(P, out.P);
    input_terms<Chain>(P, H, h);
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) qu += ax_.b[s] * pe[s];
    const Ldl S(H);
    v.d = S.apply(qu);
#pragma GCC unroll 4
    for (int t = 0; t < NS; t++) {
      M3 rows = transpose(h[t]);
      S.solve_rows(rows.c);
      out.K[t] = transpose(rows);
      // transpose() leaves data in the unused lane, which would leak into the step lengths.
      for (V& c : out.K[t].c) c = __builtin_shuffle(c, V{}, I{0, 1, 2, 7});
    }
    downdate(h, out, pe, v.d, v);
  }

  static AMPC_INLINE M3 diagonal(V d) {
    return {V{d[0], 0, 0, 0}, V{0, d[1], 0, 0}, V{0, 0, d[2], 0}};
  }
  static void expand(const V* Pd, M3 (&P)[NS][NS]) {
    for (int s = 0; s < NS; s++)
      for (int t = 0; t < NS; t++) {
        const V p = Pd[sym(s, t)];
        P[s][t] = {V{p[0], 0, 0, 0}, V{0, p[1], 0, 0}, V{0, 0, p[2], 0}};
      }
  }

  AMPC_INLINE void dynamics(const V* x, V u, V* xn) const {
#pragma GCC unroll 4
    for (int s = 0; s < NS; s++) {
      V z = ax_.b[s] * u + ax_.f[s];
#pragma GCC unroll 4
      for (int t = 0; t < NS; t++) z += ax_.A[s][t] * x[t];
      xn[s] = z;
    }
  }
  void rollout(const V* u, V (*x)[NS]) const {
    for (int k = 0; k < M; k++) dynamics(x[k], u[k], x[k + 1]);
  }

  AMPC_INLINE V gather(const float* src, const int* idx, int base) const {
    F f{};
    if (map_.contiguous) f = F{src[base], src[base + 1], src[base + 2], 0};
    else f = F{src[idx[0]], src[idx[1]], src[idx[2]], 0};
    return __builtin_convertvector(f, V);
  }

  void load_linear_terms(const float* x0, const float* xref, const float* uref) {
    Memory& m = *mem_;
    V xr[NS];
    for (int s = 0; s < NS; s++) {
      m.x[0][s] = gather(x0, map_.state[s], s * NU);
      xr[s] = gather(xref + M * NX, map_.state[s], s * NU);
    }
    for (int s = 0; s < NS; s++) {
      V v{};
      for (int t = 0; t < NS; t++) v += ax_.Pref[s][t] * xr[t];
      m.vec[M].p[s] = v;
    }
    for (int k = 0; k < M; k++) {
      for (int s = 0; s < NS; s++)
        m.vec[k].q[s] = ax_.Qref[s] * gather(xref + k * NX, map_.state[s], s * NU);
      const float* ur = uref + k * NU;
      m.vec[k].r = uref ? ax_.Rref * V{ur[0], ur[1], ur[2], 0} : V{};
    }
  }

  void store(float* x_out, float* u_out) const {
    const Memory& m = *mem_;
    for (int k = 0; k < N; k++) {
      for (int s = 0; s < NS; s++) {
        const F f = __builtin_convertvector(m.x[k][s], F);
        for (int a = 0; a < NU; a++) x_out[k * NX + map_.state[s][a]] = f[a];
      }
      if (k < M) {
        const F f = __builtin_convertvector(m.u[k], F);
        for (int a = 0; a < NU; a++) u_out[k * NU + a] = f[a];
      }
    }
  }

  Options opt_;
  AxisMap<NX, NU> map_;
  Axis ax_;
  T mu_ = 0, imu2_ = 1;
  V interior_{};
  bool has_interior_ = false, warm_ = false;
  bool chain_ = false;  // A is upper triangular: the axes are chains of integrators
  int kdiag_ = -1;      // last stage with active constraints
  int kfull_ = -1;      // last stage with an active cone surface
  std::unique_ptr<Memory> mem_;
};

}  // namespace ampc
