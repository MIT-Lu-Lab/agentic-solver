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

// Solver for general (dense) LTI dynamics with box constraints.
//
// Offline: exact finite-horizon Riccati factorization of the unconstrained problem and the
// response matrix G of the trajectory to unit constraint multipliers.
// Online:  1. one Riccati gradient sweep gives the unconstrained optimum z_unc;
//          2. if it violates constraints, the dual problem  z = z_unc - G lambda  is solved by
//             block principal pivoting. The linear systems only have the size of the active set.
// For problems with few active constraints the cost is that of a single first-order iteration,
// and the result is exact.
//
// The sweep consists of the recursions (K, S and Acl = A - B K are precomputed for each stage)
//   backward:  e = -S (B'p + r),  p <- q + Acl'p - K'r
//   forward:   u = e - K x,       x <- A x + B u + f
// It is limited by the latency of the chain of dependent matrix-vector products, of which there
// must be only one per stage. There are three variants, depending on the dimensions:
//   packed:    (p, e) is a function of p, and (x, u) one of (x, e). Both share vectors. The horizon
//              is split at stage H and both parts are processed simultaneously: the backward sweep
//              of the first part assumes p_H = 0. Then p_H is known, and precomputed matrices yield
//              the correction of e and the state x_H, from which the second part starts forward.
//   lookahead: for many states, x <- A x + B u, where u of the next stage is computed from the
//              current x and e at the same time. Only few small matrices change with the stage,
//              which keeps the data in the first-level cache.
//   response:  if there are more inputs than states, the backward sweep does not return e but
//              (B e, e), which is a function of p and thus only has rank NX.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#include "linalg.hpp"
#include "problem.hpp"
#include "simd.hpp"

namespace ampc {

template <int NX, int NU, int N>
class DenseSolver {
  using T = float;
  static constexpr int L = kLanes<T>;
  using V = Vec<T, L>;
  using I = decltype(V{} < V{});
  static constexpr int vectors(int n) { return (n + L - 1) / L; }

  static constexpr int M = N - 1;  // number of controlled stages
  static constexpr int XV = vectors(NX), UV = vectors(NU);
  static constexpr int XT = vectors(M * NX) * L, UT = vectors(M * NU) * L;

  static constexpr bool kResponse = NU > NX;
  static constexpr bool kLookahead = !kResponse && NX > 12;
  static constexpr int H = kResponse || kLookahead || M < 4 ? 0 : M / 2;  // 0: no split

  // Forward result z: next state in lanes 0..NX-1, input from lane U0, in ZV vectors. If they
  // share a vector and the input fills half of it, this is the upper half, which is easy to store.
  static constexpr bool kJoint = !kLookahead && vectors(NX + NU) < XV + UV;
  static constexpr bool kUpperHalf = kJoint && NU == L / 2;
  static constexpr int U0 = !kJoint ? XV * L : kUpperHalf ? vectors(NX + NU) * L - NU : NX;
  static constexpr int ZV = vectors(U0 + NU);
  static constexpr bool kBufferInputs = U0 % L != 0 && !kUpperHalf;
  // Backward result y of the packed variant: p from lane P0, e in the last NU lanes, in ZV vectors.
  // PV vectors contain p.
  static constexpr int P0 = kJoint && !kResponse ? ZV * L - NU - NX : 0, PV = vectors(P0 + NX);
  static constexpr int YV = kResponse ? XV + ZV : kLookahead ? XV : ZV;
  static constexpr int SV = kLookahead ? XV + UV : XV;  // state of the forward sweep: x or (x, u)

  // Offsets of the stage data. Matrices are column major. The last stage reads the reference of
  // x_{N-1} instead of p, its matrices contain the factor -Pref.
  //   all:              back (y from p)
  //   packed, response: fwd (z from e and x, or from x), constants of y and z, map from uref to y
  //   lookahead:        transposed map from p to e, transposed map from the state of the previous
  //                     stage to u, map from its e to u, constants of e, u and p, maps from uref
  //                     to p and e
  static constexpr int kFwd = YV * L * NX;
  static constexpr int kConstY = kFwd + ZV * L * (kResponse ? NX : NX + NU);
  static constexpr int kConstZ = kConstY + YV * L, kRef = kConstZ + ZV * L;
  static constexpr int kE = kFwd, kUx = kE + XV * L * NU, kUe = kUx + XV * L * NU;
  static constexpr int kConstE = kUe + UV * L * NU, kConstU = kConstE + UV * L;
  static constexpr int kConstP = kConstU + UV * L, kRefP = kConstP + XV * L;
  static constexpr int kRefE = kRefP + XV * L * NU;
  static constexpr int kStageSize = kLookahead ? kRefE + UV * L * NU : kRef + YV * L * NU;

  // Corrections of e in the first part: EV vectors in groups of EG.
  static constexpr int EV0 = vectors(H * NU), EG = EV0 < 4 ? EV0 : 4;
  static constexpr int EV = EG ? (EV0 + EG - 1) / EG * EG : 0;

  template <class U>
  struct AlignedAlloc {
    using value_type = U;
    AlignedAlloc() = default;
    template <class W>
    AlignedAlloc(const AlignedAlloc<W>&) {}
    U* allocate(size_t n) {
      return static_cast<U*>(::operator new(n * sizeof(U), std::align_val_t(64)));
    }
    void deallocate(U* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <class W>
    bool operator==(const AlignedAlloc<W>&) const { return true; }
    template <class W>
    bool operator!=(const AlignedAlloc<W>&) const { return false; }
  };
  using AVec = std::vector<T, AlignedAlloc<T>>;

 public:
  void setup(const Problem<NX, NU, N>& pb, const Options& opt) {
    using namespace la;
    opt_ = opt;
    const Mat A(NX, NX, pb.A.begin()), B(NX, NU, pb.B.begin()), f(NX, 1, pb.f.begin());
    const Mat Q = diag(pb.Q.data(), NX), R = diag(pb.R.data(), NU);
    const Mat At = transpose(A), Bt = transpose(B);
    Mat P(NX, NX, pb.P.begin());
    symmetrize(P);
    std::vector<Mat> S(M), K(M), Acl(M), Pn(M);
    for (int k = M - 1; k >= 0; k--) {
      Pn[k] = P;
      S[k] = spd_inverse(R + Bt * P * B);
      K[k] = S[k] * (Bt * P * A);
      Acl[k] = A - B * K[k];
      P = Q + At * P * Acl[k];
      symmetrize(P);
    }
    stages_.clear();
    offset_.assign(M, 0);
    AVec data(kStageSize);
    for (int k = M - 1; k >= 0; k--) {
      std::fill(data.begin(), data.end(), T(0));
      fill_stage(k, A, B, f, S[k], K[k], Pn[k], k > 0 ? K[k - 1] : Mat(NU, NX), pb, data.data());
      // As the Riccati recursion converges, most stages are equal and share their data.
      if (stages_.empty() || !equal_stages(&stages_[stages_.size() - kStageSize], data.data()))
        stages_.insert(stages_.end(), data.begin(), data.end());
      offset_[k] = int(stages_.size()) - kStageSize;
    }
    const auto put = [](const Mat& X, AVec& to, size_t at, int ld) {
      for (int j = 0; j < X.c; j++)
        for (int i = 0; i < X.r; i++) to[at + size_t(j) * ld + i] = T(X(i, j));
    };
    if constexpr (kLookahead) {
      AB_.assign(XV * L * (NX + NU), 0);
      f_.assign(XV * L, 0);
      put(A, AB_, 0, XV * L);
      put(B, AB_, XV * L * NX, XV * L);
      put(f, f_, 0, XV * L);
    }
    qref_.assign(PV * L, 0);
    for (int i = 0; i < NX; i++) qref_[P0 + i] = T(-pb.Qref[i]);
    if constexpr (H > 0) {
      ecorr_.assign(EV * L * NX, 0);
      gamma_.assign(size_t(H) * XV * L * NU, 0);
      phi_.assign(XV * L * NX, 0), omega_ = phi_;
      xconst_.assign(XV * L, 0);
      std::vector<Mat> E(H);
      Mat Pi = diag(std::vector<double>(NX, 1.0).data(), NX), Phi = Pi, Omega(NX, NX), xc(NX, 1);
      for (int k = H - 1; k >= 0; k--) {
        E[k] = -1.0 * (S[k] * (Bt * Pi));
        Pi = transpose(Acl[k]) * Pi;
        for (int j = 0; j < NX; j++)
          for (int i = 0; i < NU; i++) {
            const int at = k * NU + i, group = at / (EG * L);
            ecorr_[(group * NX + j) * EG * L + at % (EG * L)] = T(E[k](i, j));
          }
        const Mat Gamma = Phi * B;
        put(Gamma, gamma_, size_t(k) * XV * L * NU, XV * L);
        Omega = Omega + Gamma * E[k];
        xc = xc + Phi * f;
        Phi = Phi * Acl[k];
      }
      put(Phi, phi_, 0, XV * L);
      put(Omega, omega_, 0, XV * L);
      put(xc, xconst_, 0, XV * L);
    }
    corr_.assign((EV + 1) * L, 0);
    e_.assign((kResponse ? M * ZV * L : kLookahead ? M * UV * L : M * NU) + 3 * ZV * L, 0);
    ubuf_.assign(kBufferInputs ? size_t(M) * (ZV - U0 / L) * L : 0, 0);

    // Bounds of the trajectory z = (u_0, ..., u_{M-1}, padding, x_1, ..., x_M, padding).
    const T inf = std::numeric_limits<T>::infinity();
    state_box_ = pb.state_box;
    offset_free_ = std::all_of(pb.f.begin(), pb.f.end(), [](double v) { return v == 0; });
    lb_.assign(UT + XT, -inf);
    ub_.assign(UT + XT, inf);
    blo_.assign(ZV * L, -inf);
    bhi_.assign(ZV * L, inf);
    std::vector<int> comp;  // constrained entries of a stage: inputs, NU + states
    for (int i = 0; i < NU + (state_box_ ? NX : 0); i++) {
      const bool input = i < NU;
      const T lo = T(input ? pb.umin[i] : pb.xmin[i - NU]);
      const T hi = T(input ? pb.umax[i] : pb.xmax[i - NU]);
      if (!std::isfinite(lo) && !std::isfinite(hi)) continue;
      comp.push_back(i);
      for (int k = 0; k < M; k++) lb_[position(k, i)] = lo, ub_[position(k, i)] = hi;
      blo_[input ? U0 + i : i - NU] = lo - activation_tol();
      bhi_[input ? U0 + i : i - NU] = hi + activation_tol();
    }
    const int per_stage = int(comp.size()), nc = per_stage * M;
    pos_.resize(nc);
    // State constraints may be linearly dependent or infeasible: their dual is regularized, which
    // amounts to a quadratic penalty with weight kPenalty.
    reg_.resize(nc);
    // Response of the optimal trajectory to a unit linear cost on each constrained entry.
    G_.assign(size_t(nc) * (UT + XT), 0);
    Gc_.assign(size_t(nc) * nc, 0);
    for (int c = 0; c < nc; c++) {
      const int kc = c / per_stage, ic = comp[c % per_stage];
      pos_[c] = position(kc, ic);
      reg_[c] = ic < NU ? 0.0 : 1.0 / kPenalty;
      std::vector<Mat> d(M);
      Mat p(NX, 1);
      if (ic >= NU) p(ic - NU, 0) = 1;
      for (int k = kc; k >= 0; k--) {
        Mat r(NU, 1);
        if (k == kc && ic < NU) r(ic, 0) = 1;
        d[k] = S[k] * (Bt * p + r);
        p = transpose(Acl[k]) * p - transpose(K[k]) * r;
      }
      Mat x(NX, 1);
      T* g = &G_[size_t(c) * (UT + XT)];
      for (int k = 0; k < M; k++) {
        Mat u = -1.0 * (K[k] * x);
        if (k <= kc) u = u - d[k];
        x = A * x + B * u;
        for (int i = 0; i < NX; i++) g[position(k, NU + i)] = T(-x(i, 0));
        for (int i = 0; i < NU; i++) g[position(k, i)] = T(-u(i, 0));
        for (int i = 0; i < per_stage; i++)
          Gc_[size_t(c) * nc + k * per_stage + i] =
              comp[i] < NU ? -u(comp[i], 0) : -x(comp[i] - NU, 0);
      }
    }
    z_.assign(UT + XT, 0);
    zunc_.assign(UT + XT, 0);
    lam_.assign(UT + XT, 0);
    sign_.assign(nc, 0);
    set_.reserve(nc);
    chol_.assign(size_t(nc) * nc, 0);
    rhs_.assign(nc, 0);
    lam_dirty_ = has_active_ = false;
  }

  void reset() {}

  // xref: NX*N column major, uref: NU*(N-1) or nullptr (zero).
  Info solve(const T* x0, const T* xref, const T* uref, T* x_out, T* u_out) {
    Info info;
    info.iters = 1;
    has_active_ = false;
    if (sweep(x0, xref, uref, x_out, u_out)) {
      std::memcpy(&zunc_[0], u_out, sizeof(T) * M * NU);
      std::memcpy(&zunc_[UT], x_out + NX, sizeof(T) * M * NX);
      dual_active_set(info);
      std::memcpy(u_out, &z_[0], sizeof(T) * M * NU);
      std::memcpy(x_out + NX, &z_[UT], sizeof(T) * M * NX);
    }
    return info;
  }

  // Multipliers of the last solve (>0 at upper bounds): input bounds and bounds of x_1..x_{N-1}.
  void duals(T* lam_u, T* lam_x) const {
    for (int i = 0; i < M * NU; i++) lam_u[i] = has_active_ ? lam_[i] : 0;
    for (int i = 0; i < M * NX; i++) lam_x[i] = has_active_ ? lam_[UT + i] : 0;
  }

 private:
  static constexpr double kPenalty = 1e7;

  // Entry i of stage k in the trajectory: input i or, for i >= NU, state i - NU of x_{k+1}.
  static constexpr int position(int k, int i) {
    return i < NU ? k * NU + i : UT + k * NX + i - NU;
  }

  // --- offline: matrices of one stage ---
  // Kp: gain of the previous stage.
  static void fill_stage(int k, const la::Mat& A, const la::Mat& B, const la::Mat& f,
                         const la::Mat& S, const la::Mat& K, const la::Mat& P, const la::Mat& Kp,
                         const Problem<NX, NU, N>& pb, T* data) {
    using la::Mat;
    using la::transpose;
    const auto put = [data](const Mat& X, int at, int ld) {
      for (int j = 0; j < X.c; j++)
        for (int i = 0; i < X.r; i++) data[at + j * ld + i] = T(X(i, j));
    };
    const Mat Acl = A - B * K, Pf = P * f, R = la::diag(pb.Rref.data(), NU);
    // p and e as functions of p of the next stage, of the offset and of uref
    const Mat Pp = transpose(Acl), Ep = -1.0 * (S * transpose(B));
    const Mat Pc = Pp * Pf, Ec = Ep * Pf, Pr = transpose(K) * R, Er = S * R;
    const Mat Pref = -1.0 * Mat(NX, NX, pb.Pref.begin());
    const Mat Pp1 = k == M - 1 ? Pp * Pref : Pp, Ep1 = k == M - 1 ? Ep * Pref : Ep;
    if constexpr (kLookahead) {
      put(Pp1, 0, XV * L);
      put(transpose(Ep1), kE, XV * L);
      put(transpose(-1.0 * (k > 0 ? K * (A - B * Kp) : K)), kUx, XV * L);
      put(-1.0 * (K * B), kUe, UV * L);
      put(Ec, kConstE, UV * L);
      put(-1.0 * (K * f), kConstU, UV * L);
      put(Pc, kConstP, XV * L);
      put(Pr, kRefP, XV * L);
      put(Er, kRefE, UV * L);
    } else {
      const auto put_y = [&](const Mat& p, const Mat& e, int at) {
        put(p, at + P0, YV * L);
        if constexpr (kResponse) {
          put(B * e, at + XV * L, YV * L);
          put(e, at + XV * L + U0, YV * L);
        } else {
          put(e, at + YV * L - NU, YV * L);
        }
      };
      put_y(Pp1, Ep1, 0);
      put_y(Pc, Ec, kConstY);
      put_y(Pr, Er, kRef);
      constexpr int kStateColumns = kFwd + (kResponse ? 0 : NU) * ZV * L;
      put(Acl, kStateColumns, ZV * L);
      put(-1.0 * K, kStateColumns + U0, ZV * L);
      if constexpr (kResponse) {
        for (int i = 0; i < NX; i++) data[kConstY + XV * L + i] += T(f(i, 0));
      } else {
        put(B, kFwd, ZV * L);
        for (int i = 0; i < NU; i++) data[kFwd + i * ZV * L + U0 + i] = 1;
        put(f, kConstZ, ZV * L);
      }
    }
  }
  // Equal up to rounding, relative to the largest entry of each matrix. A threshold of 4 epsilon
  // already makes the stationarity residual exceed a tolerance of 1e-4 on some benchmarks.
  static bool equal_stages(const T* a, const T* b) {
    const std::vector<int> part =
        kLookahead ? std::vector<int>{0, kE, kUx, kUe, kConstE, kConstU, kConstP, kRefP, kRefE,
                                      kStageSize}
                   : std::vector<int>{0, kFwd, kConstY, kConstZ, kRef, kStageSize};
    for (size_t m = 0; m + 1 < part.size(); m++) {
      T diff = 0, size = 0;
      for (int i = part[m]; i < part[m + 1]; i++) {
        diff = std::max(diff, std::abs(a[i] - b[i]));
        size = std::max(size, std::abs(b[i]));
      }
      if (!(diff <= std::numeric_limits<T>::epsilon() * size)) return false;
    }
    return true;
  }

  // --- online: Riccati gradient sweep ---
  // Writes the unconstrained optimum; returns true if it violates constraints.
  bool sweep(const T* x0, const T* xref, const T* uref, T* x, T* u) {
    return offset_free_ ? state_box_ ? sweep<true, false>(x0, xref, uref, x, u)
                                     : sweep<false, false>(x0, xref, uref, x, u)
                        : sweep<true, true>(x0, xref, uref, x, u);
  }
  template <bool StateBox, bool Affine>
  bool sweep(const T* x0, const T* xref, const T* uref, T* x, T* u) {
    const View d = view();
    V p[PV] = {}, x1[SV] = {}, x2[SV] = {};
    const T* xN = xref + size_t(M) * NX;
    if constexpr (kLookahead) {
      std::memcpy(p, xN, NX * sizeof(T));
      backward<Affine>(d, M - 1, xref, uref, p);
    } else {
      backward_from<Affine>(d, M - 1, xref, uref, EntriesOf<T>{xN}, p);
    }
    if constexpr (H > 0) {
      V pf[PV] = {};  // first part, starting from p_H = 0
      unroll<0, XV>([&](int r) AMPC_FLAT { x2[r] = cvec(&xconst_[0])[r]; });
      gemv<T, XV, 0, XV, NX>(&phi_[0], EntriesOf<T>{x0}, x2);
      for (int k = H - 1; k >= 0; k--) {
        backward<Affine>(d, k, xref, uref, pf);
        const int k2 = k + M - 1 - H;
        if (k2 >= H) backward<Affine>(d, k2, xref, uref, p);
        gemv<T, XV, 0, XV, NU>(d.gamma + k * XV * L * NU, EntriesOf<T>{d.inputs(k)}, x2);
      }
      const LanesOf<T, PV> lanes(p);
      const auto entry = [&lanes](int j) AMPC_FLAT { return lanes(P0 + j); };
      for (int g = 0; g < EV; g += EG) {
        V c[EG] = {};
        gemv<T, EG, 0, EG, NX>(&ecorr_[g * L * NX], entry, c);
        unroll<0, EG>([&](int r) AMPC_FLAT { reinterpret_cast<V*>(d.corr)[g + r] = c[r]; });
      }
      gemv<T, XV, 0, XV, NX>(&omega_[0], entry, x2);
    } else {
      for (int k = M - 2; k >= 0; k--) backward<Affine>(d, k, xref, uref, p);
    }

    // Extreme values over all stages; states only matter if they are constrained.
    constexpr int R0 = StateBox ? 0 : U0 / L;
    const T inf = std::numeric_limits<T>::infinity();
    V lo[ZV], hi[ZV];
    unroll<R0, ZV>([&](int r) AMPC_FLAT { lo[r] = splat<V>(inf), hi[r] = splat<V>(-inf); });
    const auto step = [&](int k, V* xk, auto first) AMPC_FLAT {
      V z[ZV];
      forward<Affine, first>(d, k, xk, z);
      store_stage(d, k, z, x, u);
      unroll<R0, ZV>([&](int r) AMPC_FLAT {
        lo[r] = vmin(z[r], lo[r]);
        hi[r] = vmax(z[r], hi[r]);
      });
    };
    std::memcpy(x1, x0, NX * sizeof(T));
    std::memcpy(x, x0, NX * sizeof(T));
    if constexpr (kLookahead) {
      unroll<0, UV>([&](int r) AMPC_FLAT { x1[XV + r] = cvec(d.inputs(0))[r]; });
      gemv_transposed<T, XV, NU>(d.stage(0) + kUx, x1, x1 + XV);
    }
    if constexpr (H > 0) {
      for (int k = 0; k < H; k++) {
        step(H + k, x2, std::false_type{});
        step(k, x1, std::true_type{});
      }
      if constexpr (M > 2 * H) step(M - 1, x2, std::false_type{});
    } else {
      for (int k = 0; k < M; k++) step(k, x1, std::false_type{});
    }
    if constexpr (kBufferInputs) {
      for (int k = 0; k < M; k++) {
        const T* from = &ubuf_[size_t(k) * (ZV - U0 / L) * L + U0 % L];
        if (k * NU + UV * L <= M * NU)
          unroll<0, UV>([&](int r) AMPC_FLAT {
            storeu(u + k * NU + r * L, loadu<V>(from + r * L));
          });
        else
          std::memcpy(u + k * NU, from, NU * sizeof(T));
      }
    }
    I bad{};
    unroll<R0, ZV>([&](int r) AMPC_FLAT {
      bad |= (hi[r] > cvec(&bhi_[0])[r]) | (lo[r] < cvec(&blo_[0])[r]);
    });
    return any(bad);
  }

  // Pointers to the data. Kept in registers, which the compiler does not do for members.
  struct View {
    const T *stages, *AB, *f, *qref, *gamma;
    const int* offset;
    T *e, *corr, *ubuf;
    const T* stage(int k) const { return stages + offset[k]; }
    // Results of the backward sweep for stage k: e or its response. There is space before each
    // part because the packed variant stores whole vectors that end with e.
    T* inputs(int k) const {
      return e + (kResponse    ? k * ZV * L
                  : kLookahead ? k * UV * L
                               : k * NU + (k >= H ? 2 : 1) * ZV * L);
    }
  };
  View view() {
    return {stages_.data(), AB_.data(), f_.data(),    qref_.data(), gamma_.data(),
            offset_.data(), e_.data(),  corr_.data(), ubuf_.data()};
  }

  // p: gradient of the cost-to-go at stage k + 1, on return at stage k (without q_0 for k = 0).
  template <bool Affine>
  static AMPC_INLINE void backward(const View& d, int k, const T* xref, const T* uref, V* p) {
    if constexpr (kLookahead) {
      const T* D = d.stage(k);
      V e[UV] = {};
      if constexpr (Affine)
        unroll<0, UV>([&](int r) AMPC_FLAT { e[r] = cvec(D + kConstE)[r]; });
      if (uref) gemv<T, UV, 0, UV, NU>(D + kRefE, EntriesOf<T>{uref + k * NU}, e);
      gemv_transposed<T, XV, NU>(D + kE, p, e);
      unroll<0, UV>([&](int r) AMPC_FLAT { reinterpret_cast<V*>(d.inputs(k))[r] = e[r]; });
    }
    const LanesOf<T, PV> lanes(p);
    backward_from<Affine>(d, k, xref, uref,
                          [&lanes](int j) AMPC_FLAT { return lanes(P0 + j); }, p);
  }
  template <bool Affine, class Entry>
  static AMPC_INLINE void backward_from(const View& d, int k, const T* xref, const T* uref,
                                        const Entry& entry, V* p) {
    const T *D = d.stage(k), *ref = xref + k * NX;
    T* e = d.inputs(k);
    V y[YV] = {};
    if (k > 0)
      unroll<0, PV>([&](int r) AMPC_FLAT { y[r] = cvec(d.qref)[r] * load_ref(ref, r); });
    if constexpr (Affine)
      unroll<0, YV>([&](int r) AMPC_FLAT {
        y[r] += cvec(D + (kLookahead ? kConstP : kConstY))[r];
      });
    if (uref)
      gemv<T, YV, 0, YV, NU>(D + (kLookahead ? kRefP : kRef), EntriesOf<T>{uref + k * NU}, y);
    // The rows of p come first, they are on the critical path.
    gemv<T, YV, 0, PV, NX>(D, entry, y);
    gemv<T, YV, PV, YV, NX>(D, entry, y + PV);
    if constexpr (kResponse)
      unroll<0, ZV>([&](int r) AMPC_FLAT { reinterpret_cast<V*>(e)[r] = y[XV + r]; });
    else if constexpr (!kLookahead)
      store_inputs(e, y + YV - UV);
    unroll<0, PV>([&](int r) AMPC_FLAT { p[r] = y[r]; });
  }
  // Stores e, given in the last NU lanes, and arbitrary numbers in front of it.
  static AMPC_INLINE void store_inputs(T* e, const V* z) {
    unroll<0, UV>([&](int r) AMPC_FLAT { storeu(e + NU - (UV - r) * L, z[r]); });
  }

  // xk: state of stage k (with the input in the lookahead variant), on return of stage k + 1.
  template <bool Affine, bool First>
  static AMPC_INLINE void forward(const View& d, int k, V* xk, V* z) {
    const T *D = d.stage(k), *e = d.inputs(k);
    const LanesOf<T, XV> state(xk);
    if constexpr (kLookahead) {
      const LanesOf<T, UV> input(xk + XV);
      const auto entry = [&](int j) AMPC_FLAT { return j < NX ? state(j) : input(j - NX); };
      unroll<0, XV>([&](int r) AMPC_FLAT { z[r] = Affine ? cvec(d.f)[r] : V{}; });
      unroll<0, UV>([&](int r) AMPC_FLAT { z[XV + r] = xk[XV + r]; });
      gemv<T, XV, 0, XV, NX + NU>(d.AB, entry, z);
      if (k + 1 < M) {
        const T *D1 = d.stage(k + 1), *e1 = d.inputs(k + 1);
        V u[UV];
        unroll<0, UV>([&](int r) AMPC_FLAT {
          u[r] = Affine ? cvec(e1)[r] + cvec(D1 + kConstU)[r] : cvec(e1)[r];
        });
        gemv_transposed<T, XV, NU>(D1 + kUx, xk, u);
        gemv<T, UV, 0, UV, NU>(D1 + kUe, EntriesOf<T>{e}, u);
        unroll<0, UV>([&](int r) AMPC_FLAT { xk[XV + r] = u[r]; });
      }
    } else {
      V ec[UV] = {};  // e with the correction of the first part
      if constexpr (First)
        unroll<0, UV>([&](int r) AMPC_FLAT {
          ec[r] = load_lanes<V>(e + r * L, NU - r * L) +
                  load_lanes<V>(d.corr + k * NU + r * L, NU - r * L);
        });
      const LanesOf<T, UV> corrected(ec);
      // Columns: e unless its response is given, then x_k.
      constexpr int E = kResponse ? 0 : NU;
      const auto entry = [&](int j) AMPC_FLAT {
        return j >= E ? state(j - E) : First ? corrected(j) : splat<V>(e[j]);
      };
      unroll<0, ZV>([&](int r) AMPC_FLAT {
        z[r] = kResponse ? cvec(e)[r] : Affine ? cvec(D + kConstZ)[r] : V{};
      });
      gemv<T, ZV, 0, XV, E + NX>(D + kFwd, entry, z);
      gemv<T, ZV, XV, ZV, E + NX>(D + kFwd, entry, z + XV);
    }
    unroll<0, XV>([&](int r) AMPC_FLAT { xk[r] = z[r]; });
  }
  // Vectors may be stored beyond the end of a stage if this sweep writes the next one afterwards.
  static AMPC_INLINE void store_stage(const View& d, int k, const V* z, T* x, T* u) {
    const auto store = [&](int next) AMPC_FLAT {
      unroll<0, XV>([&](int r) AMPC_FLAT {
        store_rows(x + (k + 1) * NX + r * L, z[r], NX - r * L, next * NX);
      });
      if constexpr (U0 % L == 0)
        unroll<0, UV>([&](int r) AMPC_FLAT {
          store_rows(u + k * NU + r * L, z[U0 / L + r], NU - r * L, next * NU);
        });
    };
    if (k + 1 == H || k + 1 == M) store(0);
    else store(1);
    if constexpr (kUpperHalf) store_upper_half(u + k * NU, z[ZV - 1]);
    if constexpr (kBufferInputs)
      unroll<U0 / L, ZV>([&](int r) AMPC_FLAT {
        reinterpret_cast<V*>(d.ubuf)[k * (ZV - U0 / L) + r - U0 / L] = z[r];
      });
  }

  static AMPC_INLINE const V* cvec(const T* p) { return reinterpret_cast<const V*>(p); }
  // Stores the first `rows` lanes; up to `room` entries behind them may be overwritten.
  static AMPC_INLINE void store_rows(T* p, V v, int rows, int room) {
    if (rows + room >= L) storeu(p, v);
    else if (rows > 0) std::memcpy(p, &v, rows * sizeof(T));
  }
  // Vector r of the reference of a stage k > 0 in the layout of p. The entries of the neighboring
  // stages in the other lanes get a zero weight.
  static AMPC_INLINE V load_ref(const T* ref, int r) {
    const int begin = r * L - P0;
    if (begin >= -NX && begin + L <= 2 * NX) return loadu<V>(ref + begin);
    V v{};
    for (int i = 0; i < L; i++)
      if (begin + i >= 0 && begin + i < NX) v[i] = ref[begin + i];
    return v;
  }
  T activation_tol() const { return T(0.1 * opt_.tol_pri); }

  // Block principal pivoting (Judice & Pires) on the bound-constrained dual. Falls back to single
  // exchanges when the number of infeasibilities stalls, which guarantees finite termination.
  void dual_active_set(Info& info) {
    const int nc = int(pos_.size());
    const T eps = activation_tol(), eps_dual = T(0.1 * opt_.tol_dua);
    std::copy(zunc_.begin(), zunc_.end(), z_.begin());
    std::fill(sign_.begin(), sign_.end(), 0);
    set_.clear();
    int best = nc + 1, credit = 3;
    info.status = Status::kMaxIter;
    for (; info.iters <= opt_.max_iter + nc; info.iters++) {
      // Primal check of inactive constraints, sign check of active multipliers.
      int bad = 0, last = -1;
      change_.clear();
      for (int c = 0; c < nc; c++) {
        const int i = pos_[c];
        const T v = z_[i];
        signed char want = sign_[c];
        if (sign_[c] == 0) {
          if (v > ub_[i] + eps) want = 1;
          else if (v < lb_[i] - eps) want = -1;
        } else if (sign_[c] * lam_[i] < -eps_dual) {
          want = 0;
        }
        if (want != sign_[c]) {
          bad++;
          last = int(change_.size());
          change_.push_back({c, want});
        }
      }
      if (bad == 0) {
        info.status = Status::kSolved;
        break;
      }
      if (bad < best) {
        best = bad;
        credit = 3;
      } else if (credit > 0) {
        credit--;
      } else {
        change_[0] = change_[last];
        change_.resize(1);
      }
      for (auto [c, s] : change_) sign_[c] = s;
      set_.clear();
      for (int c = 0; c < nc; c++)
        if (sign_[c]) set_.push_back(c);
      solve_active_set();
    }
    for (int c : set_)
      if (!std::isfinite(lam_[pos_[c]])) info.status = Status::kMaxIter;
    // Soft state constraints that stay violated mean that the problem is infeasible.
    for (int c : set_) {
      const int i = pos_[c];
      const T v = z_[i];
      if (std::max(v - ub_[i], lb_[i] - v) > T(opt_.tol_pri) && info.status == Status::kSolved)
        info.status = Status::kInfeasible;
    }
  }

  void solve_active_set() {
    const int m = int(set_.size()), nc = int(pos_.size());
    if (lam_dirty_) std::fill(lam_.begin(), lam_.end(), T(0));
    lam_dirty_ = has_active_ = true;
    for (int a = 0; a < m; a++) {
      const int ca = set_[a], pa = pos_[ca];
      double* La = &chol_[size_t(a) * m];
      const double* g = &Gc_[size_t(ca) * nc];
      for (int b = 0; b <= a; b++) La[b] = g[set_[b]];
      La[a] += reg_[ca];
      rhs_[a] = double(zunc_[pa]) - (sign_[ca] > 0 ? ub_[pa] : lb_[pa]);
      for (int b = 0; b < a; b++) {
        const double* Lb = &chol_[size_t(b) * m];
        double s = La[b];
        for (int t = 0; t < b; t++) s -= La[t] * Lb[t];
        La[b] = s * Lb[b];  // diagonal stores the reciprocal pivot
        rhs_[a] -= La[b] * rhs_[b];
      }
      double s = La[a];
      for (int t = 0; t < a; t++) s -= La[t] * La[t];
      La[a] = 1.0 / std::sqrt(std::max(s, 1e-14));
      rhs_[a] *= La[a];
    }
    for (int a = m - 1; a >= 0; a--) {
      double s = rhs_[a];
      for (int b = a + 1; b < m; b++) s -= chol_[size_t(b) * m + a] * rhs_[b];
      rhs_[a] = s * chol_[size_t(a) * m + a];
    }
    std::copy(zunc_.begin(), zunc_.end(), z_.begin());
    V* z = reinterpret_cast<V*>(z_.data());
    for (int a = 0; a < m; a++) {
      lam_[pos_[set_[a]]] = T(rhs_[a]);
      const V s = splat<V>(T(rhs_[a]));
      const V* g = reinterpret_cast<const V*>(&G_[size_t(set_[a]) * (UT + XT)]);
      for (int r = 0; r < (UT + XT) / L; r++) z[r] -= s * g[r];
    }
  }

  struct Change {
    int c;
    signed char sign;
  };

  Options opt_;
  bool state_box_ = false, offset_free_ = false;
  AVec stages_;                               // data of the distinct stages
  std::vector<int> offset_;                   // offset of each stage in stages_
  AVec AB_, f_;                               // dynamics, for the lookahead variant
  AVec qref_;                                 // weights of the state reference
  AVec ecorr_, gamma_, phi_, omega_, xconst_; // e += ecorr p_H, x_H = phi x_0 + gamma e + omega p_H
  AVec e_, corr_, ubuf_;                      // results of the backward sweep, inputs
  AVec blo_, bhi_, lb_, ub_;                  // bounds of z (with tolerance) and of the trajectory
  AVec G_, z_, zunc_, lam_;
  bool lam_dirty_ = false;   // lam_ holds nonzeros
  bool has_active_ = false;  // the last solve had active constraints
  std::vector<int> pos_, set_;
  std::vector<signed char> sign_;
  std::vector<Change> change_;
  std::vector<double> Gc_;  // G restricted to constrained entries
  std::vector<double> reg_, chol_, rhs_;
};

}  // namespace ampc
