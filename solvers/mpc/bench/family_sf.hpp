// Predictive safety filter for a chain of double integrators. Port of
// safety_filter/tinympc_f/tinympc_stm32_feather/tinympc_stm32_feather.ino, with the cached matrices
// computed like tinympc-python's code generator does (safety_filter/safety_filter.ipynb).
#pragma once
#include <cmath>
#include <cstdlib>

#include "admm.hpp"
#include <Eigen/LU>
#include "problem.hpp"

struct Family {
  static constexpr int NX = NSTATES, NU = NINPUTS, N = NHORIZON, NPOS = NX / 2;
  static constexpr int kSteps = 190;  // number of solves in the published result sheets
  static constexpr const char* kName = "safety_filter";
  using Problem = bench::Problem<NX, NU, N>;
  using Step = bench::Step<NX, NU, N>;
  using Result = bench::Result<NX, NU, N>;
  using MXd = Eigen::MatrixXd;

  TinyCache cache;
  TinyWorkspace work;
  TinySettings settings;
  TinySolver solver{&settings, &cache, &work};
  tiny_VectorNx x;
  unsigned seed = 1;  // of the initial state
  MXd A, B, Pinf, Kinf, Quu_inv, AmBKt;
  static constexpr double h = 0.05, rho = 1e2, q0 = 0.0, r0 = 1e2, xlim = 1.5, ulim = 2.0;

  Family() {
    A = MXd::Identity(NX, NX);
    B = MXd::Zero(NX, NU);
    for (int i = 0; i < NPOS; i++) {
      A(i, i + NPOS) = h;
      B(i, i) = 0.5 * h * h;
      B(i + NPOS, i) = h;
    }
    MXd Q1 = (q0 + rho) * MXd::Identity(NX, NX), R1 = (r0 + rho) * MXd::Identity(NU, NU);
    MXd K0 = MXd::Zero(NU, NX), P0 = rho * MXd::Identity(NX, NX);
    for (int i = 0; i < 1000; i++) {
      Kinf = (R1 + B.transpose() * P0 * B).inverse() * B.transpose() * P0 * A;
      Pinf = Q1 + A.transpose() * P0 * (A - B * Kinf);
      if ((Kinf - K0).cwiseAbs().maxCoeff() < 1e-5) break;
      K0 = Kinf;
      P0 = Pinf;
    }
    Quu_inv = (R1 + B.transpose() * Pinf * B).inverse();
    AmBKt = (A - B * Kinf).transpose();
  }
  void tiny_reset() {
    cache.rho = rho;
    cache.Kinf = Kinf.cast<float>();
    cache.Pinf = Pinf.cast<float>();
    cache.Quu_inv = Quu_inv.cast<float>();
    cache.AmBKt = AmBKt.cast<float>();
    work.Adyn = A.cast<float>();
    work.Bdyn = B.cast<float>();
    work.Q.setConstant(q0 + rho);
    work.R.setConstant(r0 + rho);
    work.u_min.setConstant(-ulim); work.u_max.setConstant(ulim);
    work.x_min.setConstant(-xlim); work.x_max.setConstant(xlim);
    work.Xref.setZero(); work.Uref.setZero(); work.Qu.setZero();
    work.x.setZero(); work.q.setZero(); work.p.setZero();
    work.v.setZero(); work.vnew.setZero(); work.g.setZero();
    work.u.setZero(); work.r.setZero(); work.d.setZero();
    work.z.setZero(); work.znew.setZero(); work.y.setZero();
    work.status = work.iter = 0;
    settings.abs_pri_tol = settings.abs_dua_tol = 0.01;
    settings.max_iter = 500;
    settings.check_termination = 1;
    settings.en_state_bound = settings.en_input_bound = 1;
  }
  void sim_reset() {
    srand(seed);
    x = tiny_VectorNx::Random() * 0.1;
  }
  void make_step(int step, Step& s) {
    Eigen::Map<tiny_VectorNx>(s.x0) = x;
    for (float& v : s.xref) v = 0;
    Eigen::Map<tiny_MatrixNuNhm1> Uref(s.uref);
    const float kp = 7.0, kd = 3.0;
    const double dt = 0.05;
    tiny_VectorNx xh = x, xd = tiny_VectorNx::Zero();
    for (int k = 0; k < N - 1; k++) {
      float temp = 2.0 * sin(1 * dt * (step + k));
      xd.template head<NPOS>().setConstant(temp);
      Uref.col(k) = kp * (xd.template head<NPOS>() - xh.template head<NPOS>()) +
                    kd * (xd.template tail<NPOS>() - xh.template tail<NPOS>());
      xh = (work.Adyn * xh + work.Bdyn * Uref.col(k)).eval();
    }
  }
  void advance(const float* u0) {
    x = (work.Adyn * x + work.Bdyn * Eigen::Map<const tiny_VectorNu>(u0)).eval();
  }
  Problem problem() const {
    Problem p;
    for (int i = 0; i < NX; i++) {
      for (int j = 0; j < NX; j++) {
        p.A[i * NX + j] = A(i, j);
        p.P[i * NX + j] = p.Pref[i * NX + j] = Pinf(i, j);
      }
      for (int j = 0; j < NU; j++) p.B[i * NU + j] = B(i, j);
      p.P[i * NX + i] -= rho;
      p.Q[i] = q0;
      p.Qref[i] = q0 + rho;
      p.xmin[i] = -xlim; p.xmax[i] = xlim;
    }
    for (int i = 0; i < NU; i++) { p.R[i] = r0; p.Rref[i] = r0 + rho; p.umin[i] = -ulim; p.umax[i] = ulim; }
    p.state_box = true;
    return p;
  }
  static constexpr double kTol = 1e-2;  // TinyMPC's abs_pri_tol and abs_dua_tol
  static constexpr double kTinyRho = 1e2;
  static constexpr bool kHasUref = true;
  void tiny_duals(Result& r) const {
    Eigen::Map<tiny_MatrixNuNhm1>(r.lam_u) = cache.rho * work.y;
    Eigen::Map<tiny_MatrixNxNh>(r.lam_x) = cache.rho * work.g;
  }
};
