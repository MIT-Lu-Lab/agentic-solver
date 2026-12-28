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

// DC power flow with N-1 line contingencies. Sensitivities follow UnitCommitment.jl: injection
// shift factors relative to the first bus with entries below 0.005 dropped, line outage factors
// (from the exact shift factors) with entries below 0.001 dropped.
#pragma once
#include <array>
#include <vector>

#include "crew.hpp"
#include "instance.hpp"

namespace uc {

struct Violation {
  int t = 0, line = 0, outage = -1;  // outage: index of the lost line, -1 in the normal state
  int sign = 1;                      // direction of the overload
  double amount = 0;                 // MW above the limit and the overflow already paid for
  int bus = -1;                      // instead of a line: more curtailment at this bus than it has load
  bool same(const Violation& v) const { return t == v.t && line == v.line && outage == v.outage && sign == v.sign && bus == v.bus; }
};

class Network {
 public:
  Network(const Instance& I, Crew* crew);
  bool empty() const { return L_ == 0; }

  // Overloads for net injections inj [nbus*T]: the worst state of every line and period, the
  // `per_period` largest of each period. `overflow` [L*T] may be null.
  std::vector<Violation> overloads(const double* inj, const double* overflow, double tol, int per_period, Crew* crew) const;
  // Flow in line `line` after losing `outage` per MW injected at each bus. Resizes f to [nbus].
  void factors(int line, int outage, std::vector<double>& f) const;

 private:
  const Instance& I;
  int L_ = 0, B_ = 0, T_ = 0;
  // Shift factors by line, those of buses with units first: these are what changes from one call to the next.
  struct Factors {
    std::vector<int> at;         // index into source_ for the first `sources` of them, then buses
    std::vector<double> f;
    size_t sources = 0;
  };
  std::vector<Factors> isf_;
  std::vector<int> source_;      // buses with units
  std::vector<double> base_;     // [L*T] flows that the loads alone cause
  std::vector<double> load_;     // [nbus*T] those loads
  std::vector<double> normal_, emergency_;  // [L*T] limits
  // Outage factors by line. Class k holds the magnitudes from 2^-k to 2^(1-k), class 0 all above 1.
  struct Outage { int line; double f; };
  static constexpr int kClasses = 11;
  struct Outages {
    std::vector<Outage> all;     // by class
    std::array<int, kClasses + 1> begin{};
  };
  std::vector<Outages> lodf_;
};

}  // namespace uc
