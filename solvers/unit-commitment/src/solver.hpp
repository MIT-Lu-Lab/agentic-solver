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

// Top level: root bound, cuts, primal heuristics and parallel branch-and-bound.
#pragma once
#include "engine.hpp"
#include "solution.hpp"

namespace uc {

struct SolverOptions {
  int threads = 8;
  double gap = 1e-4;         // relative gap (UB - LB) / UB, as MIPGap in Gurobi
  double time_limit = 3600;
  int verbose = 1;
};

struct SolverResult {
  Solution best;
  double bound = -kInf;      // kInf: the instance is infeasible
  double gap = kInf;
  double t_root = 0, t_total = 0;
  long nodes = 0;
};

SolverResult solve(const Instance& I, const SolverOptions& opt);

}  // namespace uc
