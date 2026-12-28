// Random tracking QP with input bounds. Port of
// ICRA_benchmarks/teensy_tinympc2_benchmark/src/quadrotor_track_traj.cpp
#pragma once
#include <cstdlib>

#include "admm.hpp"
#include "problem.hpp"
#define PROGMEM
#include "rand_prob_tinympc_params.hpp"
#include "rand_prob_tinympc_xbar.hpp"

struct Family {
  static constexpr int NX = NSTATES, NU = NINPUTS, N = NHORIZON;
  static constexpr int kSteps = NTOTAL - NHORIZON;
  static constexpr const char* kName = "random_qp";
  using Problem = bench::Problem<NX, NU, N>;
  using Step = bench::Step<NX, NU, N>;
  using Result = bench::Result<NX, NU, N>;
  template <int R, int C>
  using RowMap = Eigen::Map<const Eigen::Matrix<tinytype, R, C, Eigen::RowMajor>>;

  TinyCache cache;
  TinyWorkspace work;
  TinySettings settings;
  TinySolver solver{&settings, &cache, &work};
  tiny_VectorNx x;
  unsigned seed = 123;  // without effect, see advance()

  void tiny_reset() {
    cache.rho = rho_value;
    cache.Kinf = RowMap<NU, NX>(Kinf_data);
    cache.Pinf = RowMap<NX, NX>(Pinf_data);
    cache.Quu_inv = RowMap<NU, NU>(Quu_inv_data);
    cache.AmBKt = RowMap<NX, NX>(AmBKt_data);
    cache.coeff_d2p = RowMap<NX, NU>(coeff_d2p_data);
    work.Adyn = RowMap<NX, NX>(Adyn_data);
    work.Bdyn = RowMap<NX, NU>(Bdyn_data);
    work.Q = Eigen::Map<const tiny_VectorNx>(Q_data);
    work.Qf = Eigen::Map<const tiny_VectorNx>(Qf_data);
    work.R = Eigen::Map<const tiny_VectorNu>(R_data);
    work.u_min.setConstant(-3.0);
    work.u_max.setConstant(3.0);
    work.x_min.setConstant(-10000);
    work.x_max.setConstant(10000);
    work.Xref.setZero();
    work.Uref.setZero();
    work.x.setZero(); work.q.setZero(); work.p.setZero();
    work.v.setZero(); work.vnew.setZero(); work.g.setZero();
    work.u.setZero(); work.r.setZero(); work.d.setZero();
    work.z.setZero(); work.znew.setZero(); work.y.setZero();
    work.primal_residual_state = work.primal_residual_input = 0;
    work.dual_residual_state = work.dual_residual_input = 0;
    work.status = 0;
    work.iter = 0;
    settings.abs_pri_tol = 0.0001;
    settings.abs_dua_tol = 0.0001;
    settings.max_iter = 4000;
    settings.check_termination = 1;
    settings.en_input_bound = 1;
    settings.en_state_bound = 0;
  }
  void sim_reset() {
    srand(seed);
    x.setZero();
  }
  void make_step(int k, Step& s) {
    Eigen::Map<tiny_VectorNx>(s.x0) = x;
    for (int i = 0; i < N; i++)
      for (int j = 0; j < NX; j++) s.xref[i * NX + j] = Xref_data[(k + i) * NX + j];
    for (float& v : s.uref) v = 0;
  }
  // As in the original driver, rand() / RAND_MAX is an integer division: the noise is always -0.01.
  void advance(const float* u0) {
    tiny_VectorNx noise;
    for (int j = 0; j < NX; ++j) noise(j) = (float(rand() / RAND_MAX) - 0.5) * 2 * 0.01;
    tiny_VectorNx xn = work.Adyn * x + work.Bdyn * Eigen::Map<const tiny_VectorNu>(u0);
    x = xn + noise;
  }
  // TinyMPC's box slack for inputs, plus the (never projected) state slack.
  Problem problem() const {
    Problem p;
    for (int i = 0; i < NX * NX; i++) p.A[i] = Adyn_data[i];
    for (int i = 0; i < NX * NU; i++) p.B[i] = Bdyn_data[i];
    for (int i = 0; i < NX * NX; i++) p.P[i] = p.Pref[i] = Pinf_data[i];
    for (int i = 0; i < NX; i++) {
      p.P[i * NX + i] -= rho_value;
      p.Q[i] = p.Qref[i] = Q_data[i];
      p.xmin[i] = -10000; p.xmax[i] = 10000;
    }
    for (int i = 0; i < NU; i++) { p.R[i] = p.Rref[i] = R_data[i]; p.umin[i] = -3; p.umax[i] = 3; }
    return p;
  }
  static constexpr double kTol = 1e-4;  // TinyMPC's abs_pri_tol and abs_dua_tol
  static constexpr double kTinyRho = 0.1;
  static constexpr bool kHasUref = false;  // the original driver drops the zero reference
  void tiny_duals(Result& r) const {
    Eigen::Map<tiny_MatrixNuNhm1>(r.lam_u) = cache.rho * work.y;
    Eigen::Map<tiny_MatrixNxNh>(r.lam_x) = cache.rho * work.g;
  }
};
