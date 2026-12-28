// Rocket soft landing with a thrust cone and thrust box. Port of
// rocket_landing/tinympc/tinympc_generated/examples/rocket_landing_mpc.cpp
#pragma once
#include <cstdlib>

#include "admm.hpp"
#include "problem.hpp"
#include "rocket_landing_params_20hz.hpp"

struct Family {
  static constexpr int NX = NSTATES, NU = NINPUTS, N = NHORIZON;
  static constexpr int kSteps = NTOTAL;
  static constexpr const char* kName = "rocket";
  using Problem = bench::Problem<NX, NU, N>;
  using Step = bench::Step<NX, NU, N>;
  using Result = bench::Result<NX, NU, N>;
  template <int R, int C>
  using RowMap = Eigen::Map<const Eigen::Matrix<tinytype, R, C, Eigen::RowMajor>>;

  TinyBounds bounds;
  TinySocs socs;
  TinyCache cache;
  TinyWorkspace work;
  TinySettings settings;
  TinySolver solver{&settings, &cache, &work};
  tiny_VectorNx x, xinit, xg;
  unsigned seed = 1;  // of the noise; other values than 1 also change the initial state

  void tiny_reset() {
    work.bounds = &bounds;
    work.socs = &socs;
    cache.rho = rho_value;
    cache.Kinf = RowMap<NU, NX>(Kinf_data);
    cache.Pinf = RowMap<NX, NX>(Pinf_data);
    cache.Quu_inv = RowMap<NU, NU>(Quu_inv_data);
    cache.AmBKt = RowMap<NX, NX>(AmBKt_data);
    cache.APf = Eigen::Map<const tiny_VectorNx>(APf_data);
    cache.BPf = Eigen::Map<const tiny_VectorNu>(BPf_data);
    work.Adyn = RowMap<NX, NX>(Adyn_data);
    work.Bdyn = RowMap<NX, NU>(Bdyn_data);
    work.fdyn = Eigen::Map<const tiny_VectorNx>(fdyn_data);
    work.Q = Eigen::Map<const tiny_VectorNx>(Q_data);
    work.R = Eigen::Map<const tiny_VectorNu>(R_data);
    bounds.u_min.setConstant(-10.0);
    bounds.u_max.setConstant(105.0);
    tiny_VectorNx xlo, xhi;
    xlo << -5.0, -5.0, -0.5, -10.0, -10.0, -20.0;
    xhi << 5.0, 5.0, 100.0, 10.0, 10.0, 20.0;
    bounds.x_min = xlo.replicate(1, N);
    bounds.x_max = xhi.replicate(1, N);
    socs.cu[0] = 0.25; socs.cx[0] = 0.6;
    socs.Acu[0] = 0; socs.Acx[0] = 0;
    socs.qcu[0] = 3; socs.qcx[0] = 3;
    settings.abs_pri_tol = 0.01;
    settings.abs_dua_tol = 0.01;
    settings.max_iter = 500;
    settings.check_termination = 1;
    settings.en_state_bound = 0;
    settings.en_input_bound = 1;
    settings.en_state_soc = 0;
    settings.en_input_soc = 1;
    reset_problem(&solver);
    xinit << 4, 2, 20, -3, 2, -4.5;
    xg.setZero();
    for (int i = 0; i < N; i++) work.Xref.col(i) = xinit + (xg - xinit) * tinytype(i) / (NTOTAL);
    work.p.col(N - 1) = -cache.Pinf * work.Xref.col(N - 1);
  }
  void sim_reset() {
    srand(seed);
    xinit << 4, 2, 20, -3, 2, -4.5;
    xg.setZero();
    x = xinit * 1.1;
    if (seed != 1) x += 0.2 * xinit.cwiseProduct(tiny_VectorNx::Random());
  }
  void make_step(int k, Step& s) {
    Eigen::Map<tiny_VectorNx>(s.x0) = x;
    Eigen::Map<tiny_MatrixNxNh> Xref(s.xref);
    for (int i = 0; i < N; i++) {
      if (k + i >= NTOTAL) Xref.col(i) = xg;
      else Xref.col(i) = xinit + (xg - xinit) * tinytype(i + k) / (NTOTAL);
    }
    for (int i = 0; i < N - 1; i++) { s.uref[3 * i] = s.uref[3 * i + 1] = 0; s.uref[3 * i + 2] = 10; }
  }
  void advance(const float* u0) {
    tiny_VectorNx x1 = work.Adyn * x + work.Bdyn * Eigen::Map<const tiny_VectorNu>(u0) + work.fdyn;
    x = x1;
    x += tiny_VectorNx::Random() * 0.01;
  }
  // The input carries two slack copies (box and cone), hence R = R_data - 2 rho = 0.
  Problem problem() const {
    Problem p;
    for (int i = 0; i < NX * NX; i++) { p.A[i] = Adyn_data[i]; p.P[i] = p.Pref[i] = Pinf_data[i]; }
    for (int i = 0; i < NX * NU; i++) p.B[i] = Bdyn_data[i];
    const double xlo[6] = {-5, -5, -0.5, -10, -10, -20}, xhi[6] = {5, 5, 100, 10, 10, 20};
    for (int i = 0; i < NX; i++) {
      p.f[i] = fdyn_data[i];
      p.P[i * NX + i] -= rho_value;
      p.Q[i] = Q_data[i] - rho_value;
      p.Qref[i] = Q_data[i];
      p.xmin[i] = xlo[i]; p.xmax[i] = xhi[i];
    }
    for (int i = 0; i < NU; i++) {
      p.R[i] = R_data[i] - 2 * rho_value;
      p.Rref[i] = R_data[i];
      p.umin[i] = -10; p.umax[i] = 105;
    }
    p.input_cone = true;
    p.cone_mu = 0.25;
    return p;
  }
  static constexpr double kTol = 1e-2;  // TinyMPC's abs_pri_tol and abs_dua_tol
  static constexpr double kTinyRho = 1.0;
  static constexpr bool kHasUref = true;
  void tiny_duals(Result& r) const {
    Eigen::Map<tiny_MatrixNuNhm1>(r.lam_u) = cache.rho * work.bounds->y;
    Eigen::Map<tiny_MatrixNxNh>(r.lam_x) = cache.rho * work.bounds->g;
    Eigen::Map<tiny_MatrixNuNhm1>(r.lam_cone) = cache.rho * work.socs->yc[0];
  }
};
