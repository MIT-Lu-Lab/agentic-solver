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

// Data shared by the dual engine and its master problem.
#pragma once
#include <omp.h>

#include <atomic>
#include <memory>
#include <utility>
#include <vector>

#include "instance.hpp"

namespace uc {

// Tells every part of a running search to stop: on request, or because the time is up.
struct Halt {
  std::atomic<bool> flag{false};
  std::atomic<double> deadline{kInf};  // omp_get_wtime()
  const Halt* also = nullptr;      // another one that stops these parts as well
  Halt& operator=(bool v) { flag = v; return *this; }
  operator bool() const { return flag.load(std::memory_order_relaxed) || omp_get_wtime() > deadline.load(std::memory_order_relaxed) || (also && *also); }
};

// Scalar system variable (load curtailment, line overflow) in [0, ub].
struct Aux {
  double cost = 0, ub = 0;
  std::vector<std::pair<int, double>> coef;  // (row, coefficient)
  int t = -1, bus = -1, line = -1;           // set for curtailment at a bus and for line overflow
};

struct Schedule {
  double value = 0;              // optimal value of the DP (a lower bound if reserve and ramp-down interact)
  std::vector<unsigned char> u;  // [T]
  std::vector<double> x, q;      // [T] output above minimum; output + reserve above minimum
  std::vector<double> seg;       // [T*K] output per cost segment; empty: segments filled in order
};

// One schedule of a unit and its weight in the master.
struct Column {
  std::shared_ptr<const Schedule> s;
  double cost = 0;
  double theta = 0;
  int idle = 0;
  bool banned = false;             // violates the current fixings
};

}  // namespace uc
