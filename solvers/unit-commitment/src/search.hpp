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

// Primal heuristics built on the Lagrangian engine.
#pragma once
#include "engine.hpp"
#include "solution.hpp"

namespace uc {

struct DiveOptions {
  double cutoff = kInf;    // steps whose relaxation exceeds this cost are taken back
  int backtracks = 20;     // give up after this many of them
  double share = 0.1;      // of the fractional variables fixed in every step at least
  double tol = 0;          // absolute tolerance of the intermediate relaxations
  double slack = 0;        // absolute: go on without new columns while the relaxation costs no more than this
  double up = 0.8;         // round everything above this value up at once...
  double down = 0.1;       // ...and everything below this one down
  int patience = 0;        // if positive: round one up after this many steps without fewer fractional variables
  bool verbose = false;
};

// Rounds the commitment of the relaxation in `e` step by step, re-solving in between. Returns the
// commitment ([N*T]), empty if the dive was cut off. Leaves the engine fixed at it.
std::vector<unsigned char> dive(Engine& e, const DiveOptions& opt);

// Optimal dispatch for the commitment u ([N*T]), starting from the multipliers in e.center.
// Adds the line limits it runs into to the engine and to `limits`. Gives up, without a solution, once
// it is certain to cost at least `cutoff`.
Solution dispatch(Engine& e, const unsigned char* u, double tol, double cutoff = kInf, std::vector<Violation>* limits = nullptr,
                  bool exact = false);
// Adds the limits that the master's primal solution violates, a few per period. Returns their number.
int add_violated_limits(Engine& e, double tol, int per_period, std::vector<Violation>* limits = nullptr);

}  // namespace uc
