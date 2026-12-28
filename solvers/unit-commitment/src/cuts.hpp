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

// Mixed-integer rounding (MIR) cuts on the hourly power balance, on the hourly committed capacity
// (demand + reserve) and on congested lines. They tighten what the single-unit subproblems cannot
// see: that the commitment of *several* units has to cover the demand, of the whole system or of
// the part of it behind a line.
#pragma once
#include "engine.hpp"

namespace uc {

struct CutOptions {
  int per_period = 2;           // cuts kept per period and base row
  double min_violation = 1e-4;  // relative to the activity of the base row
  int per_round = 10;           // cuts added per period
  double max_parallel = 0.9;    // largest cosine between two of them
};

// Cuts violated by the engine's convexified primal solution. They hold for all schedules, whatever is
// fixed in the engine.
std::vector<Row> find_cuts(const Engine& e, const CutOptions& opt);
// The same, and adds them. Returns their number.
int add_cuts(Engine& e, const CutOptions& opt);

}  // namespace uc
