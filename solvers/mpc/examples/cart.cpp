#include <cstdio>
#include "ampc/solver.hpp"

int main() {
  constexpr int NX = 2, NU = 1, N = 20;          // states, inputs, and states x_0, ..., x_{N-1} of the horizon
  const double dt = 0.05;
  ampc::Problem<NX, NU, N> p;                    // a cart that moves along a line
  p.A = {1, dt, 0, 1};                           // position and velocity, row by row
  p.B = {dt * dt / 2, dt};                       // the input is the acceleration
  p.Q = p.Qref = {10, 1};                        // weights of the tracking error
  p.R = p.Rref = {0.1};
  p.P = p.Pref = {100, 0, 0, 10};                // weights of the last state
  p.umin = {-2}, p.umax = {2};

  ampc::Solver<NX, NU, N> solver;
  solver.setup(p, ampc::Options{});              // once

  float x0[NX] = {1, 0}, xref[N * NX] = {}, uref[(N - 1) * NU] = {}, x[N * NX], u[(N - 1) * NU];
  for (int step = 0; step < 100; ++step) {       // the control loop: every solve starts from the previous plan
    ampc::Info info = solver.solve(x0, xref, uref, x, u);
    if (info.status != ampc::Status::kSolved) return 1;
    x0[0] += dt * x0[1] + dt * dt / 2 * u[0], x0[1] += dt * u[0];
  }
  std::printf("position %.4f, velocity %.4f\n", x0[0], x0[1]);
}
