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

// Exact dynamic program for a single unit with convex piecewise-linear period costs.
//
// For every start period the DP carries the convex function "cheapest cost so far given the
// current output x". A ramp step is an infimal window: the decreasing part of the function moves
// left by the ramp-down limit, the increasing part moves right by the ramp-up limit, and the gap
// is filled with the minimum. Functions that are dominated by one whose minimum up-time has
// elapsed are dropped, so only a few stay alive.
#pragma once
#include <memory>
#include <vector>

#include "crew.hpp"
#include "engine_types.hpp"
#include "instance.hpp"
#include "master_lp.hpp"

namespace uc {

// Cost of running in one period: c + (piecewise-linear convex function of x) - reward for q,
// where q = x + reserve is the available output above minimum. In period t, q is limited by
//   a = min(qcap, x[t-1] + ru)  (or start_q in the first period on) and
//   b = min(qcap, x[t+1] + rd)  (or stop_q in the last period on).
// The reward is mu*a + mub*b. With mu = theta*m and mub = (1-theta)*m this overestimates m*min(a,b),
// so the DP value is a lower bound for any theta in [0,1] and exact for a suitable one.
struct PeriodCost {
  double c = 0;
  int n = 0;                  // segments; widths must cover [0, cap]
  const double* w = nullptr;  // widths
  const double* s = nullptr;  // nondecreasing slopes
  double mu = 0, mub = 0, qcap = 0;
};

struct Row;

// The extra rows' part of the unit prices at given multipliers, summed up once for all units.
struct RowPrices {
  std::vector<double> on, mw;          // [T*N] reward for being on; per MW above the minimum
  std::vector<double> start, stop;     // [(T+1)*N] extra cost of a start in t, of t as first period off; or empty
  std::vector<std::vector<int>> late;  // [T] rows that do not reward all segments alike
  const std::vector<std::shared_ptr<const Row>>* rows = nullptr;
  const double* pi = nullptr;          // of the extra rows
  bool none = true;

  void set(const Instance& I, const std::vector<std::shared_ptr<const Row>>& rows, const std::vector<double>& pi, Crew* crew = nullptr);
};

class UnitDP {
 public:
  long steps = 0;  // periods passed by the functions so far, a measure of the work

  // Minimizes period costs + startup costs over all feasible schedules. Returns +inf if none exists.
  // `fixed` ([T], -1 free / 0 / 1) replaces g.fixed.
  double solve(const Unit& g, int T, const signed char* fixed, const PeriodCost* pc, Schedule& out);

  // Same, with period costs c0 + C(x) - lam*(pmin+x) - mu*r. `theta` ([T], warm start in and out) splits
  // the reserve reward and is improved for up to `rounds` extra solves. Returns a lower bound on the
  // optimal value (also in out.value); `out` holds the best schedule found, with exact value *actual.
  double solve_priced(const Unit& g, int T, const signed char* fixed, const double* lam, const double* mu, double* theta,
                      Schedule& out, int rounds, double tol, double* actual = nullptr);
  // General form used by the engine, for unit number `gid`: with the prices of extra rows.
  double solve_rows(const Unit& g, int gid, int T, const signed char* fixed, const double* lam, const double* mu,
                    const RowPrices& extra, double* theta, Schedule& out, int rounds, double tol, double* actual = nullptr);
  // Closes the remaining difference to `tol`: the best split by cutting planes, and what is left by branching
  // on the commitment of this unit.
  double solve_exact(const Unit& g, int gid, int T, const signed char* fixed, const double* lam, const double* mu,
                     const RowPrices& extra, double* theta, Schedule& out, double tol, double* actual = nullptr);

 private:
  struct Fn {
    int n = 0;       // number of segments
    double v0 = 0;   // value at x[0]
    std::vector<double> x, s;
  };
  struct Active {
    int start;       // -1: on since before the horizon
    int slot;
    bool flat;       // equals constant + period cost
    double base;     // the constant when flat
    double vmin;     // minimum value
  };
  std::vector<Fn> pool_;
  std::vector<int> free_;
  std::vector<Active> act_;
  Fn tmp_, tmp2_;
  std::vector<double> argm_, W_, startv_, sbuf_, wbuf_;
  double cold_ = 0;                          // cheapest W_ whose start has the full cost by now...
  int cold_from_ = -1, cold_to_ = 0;         // ... its period, and the last one looked at
  std::vector<int> kbuf_;                    // segment behind each entry of sbuf_ / wbuf_
  std::vector<int> wfrom_, spred_;
  std::vector<double> wx_;
  // Exact pricing of the last periods before a stop (see stop_specially).
  static constexpr int kDepth = 8;
  struct Saved { int start; int n; double v0; std::vector<double> x, s; };
  struct History {                           // keeps the memory of its entries
    std::vector<Saved> all;
    size_t used = 0;
    void resize(size_t n) { if (all.size() < n) all.resize(n); used = n; }
    Saved& operator[](size_t i) { return all[i]; }
    Saved* begin() { return all.data(); }
    Saved* end() { return all.data() + used; }
  };
  std::vector<History> hist_;                // [t+1] functions alive after t
  // [t] the function started at t; n < 0 if there is none. Kept even if it is dominated: a stop shortly after limits the
  // reserve of the dominating one more than the prices up to t say.
  std::vector<Saved> born_;
  std::vector<double> env_, sargm_, env_used_, cw2_, cs2_;
  std::vector<int> wspecial_;
  std::vector<PeriodCost> pc_;
  std::vector<double> at_start_, at_stop_;   // [T] extra cost of a start in t, of t as first period off; or empty
  std::vector<double> cw_, cs_;  // period cost merged with the reward on q[t-1]
  Schedule trial_;
  std::vector<double> grad_, gout_, tlo_, thi_;
  Schedule blend_;
  // Best split as a linear program: the bound is the minimum over all schedules of functions that are linear in
  // theta. The dual solution mixes schedules; if they have the same commitment, their mean is optimal.
  struct Splits {
    std::vector<int> row;                    // periods where the split matters
    std::vector<std::vector<Column>> cols;   // one unit; the schedules seen so far
    std::vector<std::vector<double>> A;
    std::vector<double> lo, hi, rhs;
    std::vector<Aux> aux;
    MasterLP lp;
  } splits_;
  bool best_split_ = false;                  // solve_prepared has to find it
  // [T] The first period on is limited by a constant from one side and collects its whole reward itself, which ignores
  // that the output has to come down again. Set where that matters and the split is to be exact.
  std::vector<char> shared_;
  int doubt_ = -1;                           // a period where the schedules mixed last are on and off
  double split_exactly(const Unit& g, int T, const signed char* fixed, const double* mu, double* theta, Schedule& out, double tol,
                       double best, double& actual);
  double split_gradient(const Unit& g, int T, const double* mu, double* nrm);
  double true_value(const Unit& g, int T, const double* mu, const Schedule& z) const;  // at the prices in pc_

  // Solves the period costs prepared in pc_ (with full reserve prices mu).
  double solve_prepared(const Unit& g, int T, const signed char* fixed, const double* mu, double* theta, Schedule& out,
                        int rounds, double tol, double* actual);
  int acquire(size_t cap);
  double solve_scalar(const Unit& g, int T, const signed char* fixed, const PeriodCost* pc, Schedule& out);
  static double eval_min(const PeriodCost& p, double cap, double* x);
  static PeriodCost with_pending(const PeriodCost& p, double mub, double qcap, double rd, std::vector<double>& w, std::vector<double>& s);
  static void save(Saved& h, int start, const Fn& f);
  void stop_specially(const Unit& g, const signed char* fixed, int t, int depth, double stop_lim, const PeriodCost* pc);
  double best_start(const Unit& g, int t, int last_forced, int* pred);
  bool advance(Fn& f, Fn& out, double ru, double rd, double cap, const PeriodCost& pc, double* argmin, bool* flat, double* base);
  static double min_upto(const Fn& f, double lim, double* x);
  static bool dominates(const Fn& a, const Fn& b);
};

// Cost of a schedule under the unit's own cost data (startup + no-load + segments).
double schedule_cost(const Unit& g, int T, const unsigned char* u, const double* x, const double* seg = nullptr);  // seg: as in Schedule
inline double schedule_cost(const Unit& g, int T, const Schedule& s) { return schedule_cost(g, T, s.u.data(), s.x.data(), s.seg.empty() ? nullptr : s.seg.data()); }
// Fills s.q with the largest q compatible with the limits given u and x.
void set_max_q(const Unit& g, int T, Schedule& s);

}  // namespace uc
