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

// Primal solutions: construction from a convexified dispatch, exact cost, and feasibility checking.
#pragma once
#include <string>
#include <vector>

#include "engine.hpp"
#include "instance.hpp"

namespace uc {

struct Solution {
  double cost = kInf;
  std::vector<unsigned char> u;    // [N*T]
  std::vector<double> x, q;        // [N*T] output above minimum; output + reserve above minimum
  std::vector<double> curtail;     // [T] total load curtailment
  std::vector<double> bus_curtail;  // [nbus*T] its location, empty if the network does not matter
  std::vector<double> overflow;    // [lines*T] flow above the limits, empty if there is none
  bool valid() const { return cost < kInf; }
};

// Reads the convexified dispatch of an engine whose commitment is completely fixed, removes the
// remaining imbalance and returns a feasible solution (cost = kInf if that fails).
Solution extract(const Engine& e);

// Same for a given commitment and dispatch; what the units leave open is curtailed, and flows above the
// limits of the network, if there is one, are paid for.
Solution from_dispatch(const Instance& I, const std::vector<unsigned char>& u, const std::vector<double>& x, const Network* net = nullptr,
                       Crew* crew = nullptr);
// Fills in q and the cost of a solution with u, x and curtail set (cost = kInf if reserve is short).
Solution complete(const Instance& I, Solution s, Crew* crew = nullptr);
// Net injections [nbus*T].
std::vector<double> injections(const Instance& I, const Solution& s);

// Largest violation of any constraint (MW), using only the instance data; without a network, flows are
// not looked at.
double max_violation(const Instance& I, const Solution& s, const Network* net = nullptr, std::string* what = nullptr, Crew* crew = nullptr);
double true_cost(const Instance& I, const Solution& s, Crew* crew = nullptr);
// Writes the solution in the JSON format of UnitCommitment.jl.
void write_solution(const Instance& I, const Solution& s, const char* file);

}  // namespace uc
