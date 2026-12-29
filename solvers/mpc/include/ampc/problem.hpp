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

// Problem data, options and results shared by all ampc solvers.
#pragma once
#include <array>
#include <cstdint>

namespace ampc {

// Linear time-invariant tracking MPC problem
//   min  sum_{k<N-1} 1/2 x_k'diag(Q)x_k + 1/2 u_k'diag(R)u_k
//                    - (Qref.*xref_k)'x_k - (Rref.*uref_k)'u_k
//        + 1/2 x_{N-1}'P x_{N-1} - (Pref xref_{N-1})'x_{N-1}
//   s.t. x_{k+1} = A x_k + B u_k + f,
//        umin <= u_k <= umax,
//        xmin <= x_k <= xmax                  if state_box,
//        |(u_k[0], u_k[1])| <= cone_mu u_k[2] if input_cone.
// The horizon counts states (x_0..x_{N-1}), matrices are row major.
template <int NX, int NU, int N>
struct Problem {
  static constexpr int nx = NX, nu = NU, n = N;
  std::array<double, NX * NX> A{};
  std::array<double, NX * NU> B{};
  std::array<double, NX> f{};
  std::array<double, NX> Q{};
  std::array<double, NU> R{};
  std::array<double, NX * NX> P{};
  std::array<double, NX> Qref{};
  std::array<double, NU> Rref{};
  std::array<double, NX * NX> Pref{};
  std::array<double, NU> umin{}, umax{};
  std::array<double, NX> xmin{}, xmax{};
  bool state_box = false;
  bool input_cone = false;
  double cone_mu = 0;
};

struct Options {
  double tol_pri = 1e-3;  // max-norm constraint violation
  double tol_dua = 1e-3;  // max-norm stationarity residual
  int max_iter = 100;
};

enum class Status : int {
  kSolved = 0,      // KKT conditions hold to the requested tolerances
  kInfeasible = 1,  // constraints cannot be met; least-violation (penalized) solution returned
  kMaxIter = 2,     // not solved: iteration limit reached, or a NaN or infinite value in the input
};

struct Info {
  Status status = Status::kSolved;
  int iters = 0;  // number of Newton / active-set steps
};

}  // namespace ampc
