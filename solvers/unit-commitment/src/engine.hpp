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

// Lagrangian relaxation engine: stabilized Dantzig-Wolfe column generation. A few cheap proximal
// steps provide starting multipliers, then an exact master (see master_lp.hpp) inside a trust box
// takes over. The same engine solves the root bound, branch-and-bound nodes, dives,
// and the economic dispatch of a fixed commitment (where every unit's feasible set is convex).
//
// Rows (all in the form  sum_g a_g(schedule) + sum aux >= / = rhs):
//   0..T-1    power balance, multiplier lambda
//   T..2T-1   spinning reserve, multiplier mu >= 0
//   2T..      cuts and network rows, each tied to one period
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "crew.hpp"
#include "engine_types.hpp"
#include "instance.hpp"
#include "master_lp.hpp"
#include "network.hpp"
#include "unit_dp.hpp"

namespace uc {

// Coefficient of a unit: alpha*u[t] + beta*max(0, x[t] - (width of the first m segments)), plus
// start[j-1] in its j-th period on after a start, stop[j-1] in its j-th last period on before a stop,
// plus seg[k] per MW in cost segment k.
struct Row {
  int t = 0;
  double rhs = 0;
  double lo = 0, hi = kInf;        // multiplier bounds
  std::vector<double> alpha;       // [N]
  std::vector<double> beta;        // [N]
  std::vector<short> m;            // [N], empty: all zero
  std::vector<double> seg;         // [N*width], or empty; if not, beta is zero
  int width = 0;
  std::vector<double> start, stop;  // [N*kEdge], empty: all zero; used up to edge_up and edge_down
  double curtail = 0;              // coefficient of curtailment, wherever it takes place, unless
  std::vector<double> bus;         // [nbus] it depends on the bus
  double bus_max = 0;              // largest magnitude in `bus`, or |curtail|
  std::vector<std::pair<int, double>> overflow;  // coefficients of the overflow of lines
  int line = -1, outage = -1;      // of a line limit
  int capped = -1;                 // the bus whose curtailment this row limits to its load
  int sign = 0;                    // direction of a line limit; 0: not a limit itself
  bool keep = false;               // a limit that was dropped before and turned out to be needed
  bool decision = false;           // of the search: holds in a part of the tree only
  double curtailed_at(int b) const { return bus.empty() ? curtail : bus[size_t(b)]; }
};

struct EngineOptions {
  int max_iter = 200;
  double tol = 0;                  // absolute: stop when the model promises less improvement than this
  double primal_tol = kInf;        // absolute: also wait until repairing the primal solution costs less
  double cutoff = kInf;            // stop as soon as the bound exceeds this value
  // Close the gap that split reserve prices leave open in the unit problems if it exceeds this share of the way to
  // the cutoff. That takes long; 0: always, kInf: never.
  double exact = kInf;
  std::function<void()> watch;     // called in every iteration, with the bound and the master's solution up to date
  bool verbose = false;
};

class Engine {
 public:
  explicit Engine(const Instance& I, Crew* crew = nullptr);

  const Instance& I;
  const int T, N;
  Crew* crew;                            // shares the loops over units; null: this thread alone
  const Halt* halt = nullptr;            // polled everywhere: once it is set, what the engine returns is valid but of no use
  void alone() { crew = nullptr, dp_[0].steps = dp_steps(), dp_.resize(1); }
  bool halted() const { return halt && *halt; }
  // The unit problems are solved to a small part of a relative gap of 1e-4, or of the gap given here.
  void aim_at(double gap) { precision_ = std::min(1.0, gap / 1e-4), dp_tol_ *= precision_; }

  // Persistent state.
  std::vector<double> center;            // [nrow] best multipliers
  double bound = -kInf;                  // Lagrangian bound at `center`
  std::vector<std::vector<Column>> cols;  // per unit
  std::vector<signed char> fix;          // [N*T] -1 free, 0, 1

  // Convexified primal solution of the last master problem.
  std::vector<double> aux_val;           // [naux]
  std::vector<double> residual;          // [nrow] rhs - activity
  double model = 0;                      // cutting-plane model at the last trial point

  int iterations = 0;
  double t_dp = 0, t_master = 0;
  // Work spent on the unit problems so far. Unlike the times it is the same in every run and on every machine.
  long dp_steps() const {
    long n = 0;
    for (auto& d : dp_) n += d.steps;
    return n;
  }

  int nrow() const { return int(rhs_.size()); }
  const std::vector<std::shared_ptr<const Row>>& extra_rows() const { return rows_; }
  double activity(int g, int row, const Column& c) const;  // coefficient of a column in extra row `row`
  double reduced_cost(int g, const Column& c) const;       // at the center, up to the unit's constant
  int add_row(std::shared_ptr<const Row> r);  // returns the row index
  int add_row(Row r) { return add_row(std::make_shared<const Row>(std::move(r))); }
  int add_aux(Aux a);
  int curtail_aux(int t) const { return curtail_aux_[t]; }  // -1 if the period has no load
  // Limits of lines or of the curtailment at a bus. The rows of one line and period share an overflow variable; from the first limit in
  // a period on, its curtailment is split by bus. Returns false if the engine has this row already.
  const Network* network = nullptr;
  double worst = kInf;                       // no feasible schedule costs more: solve() returns kInf for bounds above it
  bool add_limit(const Violation& v);
  Instance congestion_priced() const;       // unit costs plus the prices of the line limits at the center, loads less the curtailment
  std::vector<double> injections() const;   // [nbus*T] of the master's primal solution
  std::vector<double> overflow() const;     // [lines*T]
  // What the master's primal solution violates by more than tol: line limits, `per_period` of each
  // period, and the load of a bus as the limit of its curtailment, which the master does not know either.
  std::vector<Violation> violated_limits(double tol, int per_period) const;
  // [nbus*T]. Curtailment in periods without line limits has no place in the master; with `all` it is spread by load.
  std::vector<double> bus_curtailments(bool all = true) const;
  // Drops extra rows whose multiplier has been zero for `age` calls. `map`: old index -> new one or -1.
  int remove_idle_rows(int age, std::vector<int>* map = nullptr);
  void keep_row(int i) { row_keep_[size_t(i - 2 * T)] = 1; }  // it is never dropped
  void reset_fixings();                  // back to the instance's own fixings, or those kept
  void keep_fixings();                   // makes the present ones permanent and forgets the columns they rule out
  void apply_fixings();                  // call after editing `fix`
  void warm_up(int rounds);              // cheap first multipliers
  // Column generation from `center`. Returns the bound (kInf when a unit has no schedule). At the end
  // the weights are an optimal basic solution of the relaxation over the known columns.
  double solve(const EngineOptions& opt);
  // Re-solves the relaxation over the known columns, without pricing. Returns its value, kInf when
  // these columns cannot meet the rows. Every unit needs an allowed column.
  double solve_columns();
  bool ensure_columns();                 // prices units whose columns are all banned; false if infeasible
  // Exact Lagrangian value at pi (stores new columns when `add` is set), -kInf if halted.
  double evaluate(const std::vector<double>& pi, bool add);
  double mean_price() const;
  // The basis of the master and its columns, to be taken up again in another engine for the same
  // instance. Aux variables have to be the same in both; `row`: index there of every row here or -1.
  struct State {
    struct Entry { int g; std::shared_ptr<const Schedule> s; double cost; };
    std::vector<Entry> cols;             // the key of every unit first
    std::vector<std::pair<int, int>> basic;  // per slot: unit and position in `cols`, or as in MasterLP::Basis
  };
  State state() const;
  bool restore(const State& s, const std::vector<int>& row);  // false if that is not possible
  int naux() const { return int(aux_.size()); }
  double repair_cost() const;
  double held_back(const std::vector<double>& pi) const;
  bool make_room();            // of the violations left in the master's primal solution
  double mean_u(int g, int t) const;
  // Fixes u[g][t] = v for some units and updates `bound` at the current center (only they are re-priced).
  double tighten(const std::vector<int>& units, int t, int v);
  // Fixes every free u[g][t] whose other value lifts the bound at the current center to `cutoff`.
  // Returns their number.
  int fix_by_cost(double cutoff);
  // Estimate of the bound after such a fixing: re-solves the master over known columns only.
  double probe(const std::vector<int>& units, int t, int v, int max_pivots);
  // Switches an extra row on with a right-hand side, or off (its multiplier is then fixed at zero).
  void set_row(int row, double rhs, bool active);
  void switch_off(bool cuts);                        // the rows of decisions, or those and the cuts
  // Resets the trust box to `factor` times the size of the multipliers.
  void scale_box(double factor);
  const MasterLP& lp() const { return lp_; }

 private:
  std::vector<double> rhs_, lo_, hi_, inv_rho_;
  std::vector<std::shared_ptr<const Row>> rows_;
  std::vector<std::vector<int>> rows_at_;     // [T] extra rows of a period (row indices)
  std::vector<Aux> aux_;
  std::vector<int> curtail_aux_;
  std::vector<std::vector<int>> bus_aux_;     // [T][nbus] curtailment variables, only in periods with line limits
  double bus_curtailment(const std::vector<double>& pi, bool add);
  void place_curtailment(std::vector<double>& c) const;
  std::vector<Violation> dropped_;            // line limits removed as idle
  std::vector<int> row_idle_;                 // per extra row
  std::vector<char> row_keep_;
  std::vector<double> row_mw_;                // per extra row: MW that one unit of the row stands for
  std::vector<std::vector<double>> A_;        // per unit, [ncol][stride]: coefficients of the columns, see entries()
  int stride_ = 0;
  std::vector<UnitDP> dp_;
  std::vector<signed char> base_fix_;         // [N*T] permanent fixings
  std::vector<Schedule> fresh_;
  std::vector<int> like_;                     // [N] earlier unit with the same data and fixings, or the unit itself
  std::vector<double> split_;                 // [N*T] reserve splits
  std::vector<double> val_, val_center_;      // [N] unit values at the last trial point / at the center
  std::vector<double> act_, act_center_;      // [N] exact cost of the schedules behind val_
  double center_bound_ = -kInf;               // Lagrangian value at the center
  double upper_ = 0;                          // value at the last trial point with exact schedule costs
  double dp_tol_ = 0, precision_ = 1;
  std::vector<int> blocks_;                   // units with a choice of columns
  std::vector<int> only_;                     // [N] the column of a unit without a choice; or -1 (none), -2 (several)
  std::vector<double> fixed_part_, grad_;
  std::vector<double> size_;                 // [T] MW: all generation plus the load, the scale of rounding errors
  double fixed_cost_ = 0;
  MasterLP lp_;
  RowPrices extra_;                           // see price_unit()
  bool scarce_ = false;                      // the last master could not meet all demands: prices may have far to go
  std::vector<double> width_;                 // half-width of the trust box of the exact master
  bool center_valid_ = false;                 // `bound` and val_center_ belong to `center` and `fix`

 public:
  void set_center(const std::vector<double>& c) { center = c, center_valid_ = false; }

 private:

  MasterLP::View lp_view() { return {nrow(), &cols, &A_, &aux_, rhs_.data(), crew, stride_, halt}; }
  double* entries(int g, size_t k) { return A_[g].data() + k * stride_; }
  const double* entries(int g, size_t k) const { return A_[g].data() + k * stride_; }
  void gather_blocks();
  void init_prices();
  void coefficients(int g, const std::vector<unsigned char>& u, const std::vector<double>& x, const std::vector<double>& q,
                    const double* delta, double* a) const;
  int add_column(int g, const Schedule& s);  // returns its index; an identical column is reused
  int add_column(int g, const std::shared_ptr<const Schedule>& s, double cost);
  int find_column(int g, const Schedule& s) const;  // -1 if there is none
  int new_column(int g, std::shared_ptr<const Schedule> s, double cost);
  // Prices unit g at pi; extra_ has to hold the prices of the extra rows there.
  double price_unit(int g, const std::vector<double>& pi, UnitDP& dp, Schedule& out, int rounds, double* actual);
  void refine_center(double tol, bool exact);
  // Whether the work of the rough master on n units is divided among the threads. That needs many: each part has to
  // react to the prices about like the whole, and the columns have to travel between the cores.
  bool divided(int n) const { return crew && crew->size() > 1 && n >= 64 * crew->size(); }
  void rough_master(std::vector<double>& pi);
  bool settle(int g, double* rest, double* at, std::vector<double>& v, double weight, double& viol);
  void box(std::vector<double>& lo, std::vector<double>& hi);
  bool evaluate_center();
  double scale_of_row(int i, double level) const;
  double column_model(const double* p);
  // The unit values of the last few points that solve() asked column_model() for: only columns that are new
  // since then need a look.
  struct Seen {
    std::vector<double> at, best;             // the point; [N] smallest reduced cost
    std::vector<int> count;                   // [N] columns behind it
    long used = 0;
  };
  std::array<Seen, 4> seen_;
  long asked_ = 0;
  Seen& seen_at(const double* p);
  void purge();
};

}  // namespace uc
