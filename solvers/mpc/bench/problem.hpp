// Solver-independent description of one benchmark configuration and its instances.
//
// The data of each problem (ampc/problem.hpp) are chosen so that its solution is exactly the fixed
// point of the TinyMPC ADMM iteration of the original benchmark driver (see bench/README.md).
#pragma once
#include "ampc/problem.hpp"

namespace bench {

using ampc::Problem;

template <int NX, int NU, int N>
struct Step {
  float x0[NX];
  float xref[NX * N];
  float uref[NU * (N - 1)];
};

// Primal-dual result. Multipliers are those of the box on u and x and of the input cone, in the
// units of the cost gradient (positive at upper bounds).
template <int NX, int NU, int N>
struct Result {
  float x[NX * N];
  float u[NU * (N - 1)];
  float lam_u[NU * (N - 1)];
  float lam_x[NX * N];
  float lam_cone[NU * (N - 1)];
  int iter;
  int status;  // 0 = solved
};

}  // namespace bench
