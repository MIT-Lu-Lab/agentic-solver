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

// Local search over commitments. A move re-optimizes one unit exactly (with the single-unit DP)
// against the rest of the system, which responds along its merit-order curve: every other unit
// may move within the window allowed by its own neighboring outputs.
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <vector>

#include "crew.hpp"
#include "engine_types.hpp"
#include "instance.hpp"
#include "solution.hpp"
#include "unit_dp.hpp"

namespace uc {

// Best solution shared between the threads of a search.
struct Incumbent {
  mutable std::mutex mu;
  std::atomic<double> obj{kInf};
  std::vector<unsigned char> u;
  std::vector<double> x;
};

// Alternative commitments of the units, collected from the columns of the dual engine.
struct Pool {
  struct Item { int g; double rc; std::vector<unsigned char> u; };
  std::vector<Item> items;      // sorted by reduced cost
  std::vector<int> units;       // units worth re-optimizing
};

// Where local searches start while the root relaxation is still being solved.
struct Start {
  std::vector<int> units;      // as in Pool
  std::vector<unsigned char> u;
  std::vector<double> x;
  double bound = 0;
};

// The cost segments of all units by price, and the place of every segment there. Periods with the same prices share them.
struct MeritOrder {
  struct Step { double price; int unit, k; };
  struct Group { std::vector<Step> step; std::vector<int> rank; };
  std::vector<Group> groups;
  std::vector<int> group, first;                // [T]; [N] the unit's first entry in Group::rank
  explicit MeritOrder(const Instance& I);
  const Group& at(int t) const { return groups[size_t(group[size_t(t)])]; }
};

class LocalSearch {
 public:
  LocalSearch(const Instance& I, std::shared_ptr<const MeritOrder> merit, unsigned seed = 1);

  void load(const unsigned char* u, const double* x, Crew* crew = nullptr);  // state need not be feasible for the system
  double objective() const { return obj_; }            // cost + penalties for unmet requirements
  double penalty() const { return pen_; }
  // Coordinate descent over `cand` until no unit improves by more than tol.
  void descend(const std::vector<int>& cand, double tol, int max_sweeps = 20);
  // Local search guided by the pool: forces one alternative commitment at a time and lets the other
  // units react. Restarts from the shared incumbent when that is better, calls `improved` whenever it
  // beats it, and runs until `stop` returns true.
  void explore(const Pool& pool, double tol, const Incumbent& shared, const std::function<bool()>& stop,
               const std::function<void()>& improved);
  const std::vector<unsigned char>& u() const { return u_; }
  const std::vector<double>& x() const { return x_; }
  const Halt* halt = nullptr;             // aborts descents when set
  std::function<double()> goal;           // so does a feasible solution of this cost, if set
  long evaluations = 0, rounds = 0;

 private:
  struct Offer { double price, mw; int unit; };
  using Step = MeritOrder::Step;
  struct Room { double up, down; };                   // by how much an output may change while the neighboring ones stay
  const Instance& I;
  const int T, N;
  std::mt19937 rng_;
  UnitDP dp_;
  double big_;                                  // penalty per MW of unmet reserve or surplus
  std::vector<unsigned char> u_;
  std::vector<double> x_, q_, curtail_, surplus_, short_;
  std::vector<double> ucost_;                   // [N] cost of each unit's schedule
  double obj_ = 0, pen_ = 0;
  const std::shared_ptr<const MeritOrder> merit_;
  std::vector<int> next_, last_;                // [T] no step before the first has room for more output at its unit, none after the second for less
  std::vector<Room> room_;
  std::vector<std::vector<Offer>> up_, dn_;     // [T]
  std::vector<double> res_;                     // [T] available reserve
  std::vector<char> dirty_;
  double max_p_ = 0;
  std::vector<signed char> fixbuf_;
  std::vector<int> due_;
  std::vector<PeriodCost> pc_;
  std::vector<double> wb_, sb_;
  std::vector<double> offcost_;
  Schedule cand_;
  std::vector<unsigned char> saved_u_;
  std::vector<std::pair<int, double>> undo_;

  size_t at(int g, int t) const { return size_t(g) * T + t; }
  void refresh();                               // brings all dirty periods up to date
  int steps(int t) const { return int(merit_->at(t).step.size()); }
  void place(int g, int t, int* next, int* last) const;  // takes a unit into account in next_ and last_
  double look(int g, int t);                    // finds the limits of its output; returns its reserve
  std::pair<double, double> span(const Step& s, int t) const {  // output of the unit where the segment begins and ends
    const Unit& w = I.units[s.unit];
    const double* mw = w.seg_mw.data() + size_t(t) * w.K;
    double from = 0;
    for (int k = 0; k < s.k; ++k) from += mw[k];
    return {from, from + mw[s.k]};
  }
  void offers(int t);
  double unit_cost(int g);
  void recompute_objective();
  bool reached() const { return goal && obj_ <= goal() && pen_ < 1e-6; }
  bool improve(int g, double tol, const signed char* fixed, bool force);
  void rebalance(int t, double d);
  struct Saved { std::vector<unsigned char> u; std::vector<double> x, curtail, surplus, ucost; double obj = kInf; } best_;
  std::vector<char> touched_;                   // [T] periods changed since best_ was saved
  void save();
  void restore();
};

}  // namespace uc
