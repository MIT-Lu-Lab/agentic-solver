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

// Exact restricted master problem: a primal simplex method with generalized upper bounds.
//
//   min  sum c_j theta_j + sum_i (u_i s+_i - l_i s-_i) + aux terms
//   s.t. sum a_j theta_j + s+ - s- + aux = b        (n linking rows)
//        sum of theta over the columns of a unit = 1  (kept implicitly)
//
// The slack costs keep the multipliers in the box [l, u], so the problem is always feasible and
// every change (new columns, new rows, another box, banned columns) keeps the basis primal
// feasible. Every unit has one basic "key" column; the working basis holds the other n basic
// variables. In its inverse W, the column of a row whose slack is basic is +-(unit vector); only
// the columns of the other, "tight" rows are stored.
//
// Two schedules of a unit mostly agree, so the difference of their columns is sparse. The columns of a
// unit are kept as differences to one of them, the key at the time when they were taken.
#pragma once
#include <memory>
#include <random>
#include <vector>

#include "crew.hpp"
#include "engine_types.hpp"

namespace uc {

class MasterLP {
 public:
  // Column data of the units: activities [ncol][stride] per unit.
  struct View {
    int n = 0;
    std::vector<std::vector<Column>>* cols = nullptr;
    const std::vector<std::vector<double>>* A = nullptr;
    const std::vector<Aux>* aux = nullptr;
    const double* rhs = nullptr;
    Crew* crew = nullptr;
    int stride = 0;                                  // between the columns of A, 0: n
    const Halt* halt = nullptr;                      // has the effect of the pivot limit
  };

  std::vector<double> pi;        // [n] multipliers of the last solve
  std::vector<double> slack;     // [n] s+ - s- (violation of the row)
  std::vector<double> aux_val;
  double objective = 0;
  long pivots = 0, pricings = 0, refactorizations = 0;
  // The auxiliary variables have no upper bounds here. If the box holds no multipliers at which they all cost enough, the
  // problem is unbounded: solve() returns false, and these are the rows whose slacks grow without end. A wider box
  // for them helps.
  std::vector<int> ray;

  enum Kind { kUp = -1, kDown = -2, kAux = -3 };
  struct Basis {
    std::vector<int> key;                            // [N] column
    std::vector<std::pair<int, int>> basic;          // unit and column, or a Kind and the row or aux variable
  };
  Basis basis() const;
  void set_basis(const View& v, const Basis& b);     // has to be primal feasible, or solve() starts over

  bool ready() const { return !key_.empty(); }
  void clear() { key_.clear(), diff_.clear(); }
  // Solves to optimality (reduced costs above -tol, in cost units) from the current basis, or from
  // a slack basis if there is none, or until the remaining improvement is below `accuracy` times
  // the excess of the objective over `base`. Returns false when the pivot limit is hit; the
  // solution is primal feasible then as well.
  bool solve(const View& v, const double* lo, const double* hi, double tol, int max_pivots, double accuracy = 0, double base = 0);
  void store(const View& v);                         // writes the weights into Column::theta
  void row_added(const View& v);                     // a row was appended to the data
  void rows_changed() { stale_ = true, diff_.clear(); }             // coefficients of existing rows changed
  bool can_drop_row(int i) const;                    // its slack is basic
  void rows_removed(const std::vector<int>& map);    // old row -> new row or -1; needs can_drop_row
  bool is_basic(int g, int k) const;
  void columns_moved(int g, const std::vector<int>& map);  // old index -> new index

 private:
  struct Var { int g, k; };                          // g >= 0: column k of unit g, else a Kind and its index
  // The columns of a unit as sparse differences to one of them. Copies of the LP share them until one of
  // the copies gets a new column.
  struct Entry { int row; double v; };
  struct Differences {
    int ref = 0;
    std::vector<int> start;                          // [columns+1]
    std::vector<Entry> entry;
  };
  // Working memory of a solve, not copied with the rest.
  struct Data {
    std::vector<int> first;                          // [N+1] position of a unit's first column in the next two
    std::vector<double> cost;                        // relative to the reference as well
    std::vector<char> banned;
    std::vector<double> total;                       // [n] sum of the reference columns
    Data() = default;
    Data(const Data&) {}
    Data& operator=(const Data&) { return *this; }
  };

  // Pivots that the stored inverse W does not know of yet: it stands for W - Y R. Many small updates
  // of a large matrix wait for the memory, one large update does not. Empty between solves.
  static constexpr int kLate = 32;
  static constexpr size_t kSmall = 20000;            // up to this many elements, there is nothing to wait for
  struct Late {
    int count = 0;
    std::vector<double> Y, R;                        // [kLate][stride] each, by slot and by stored column
    Late() = default;
    Late(const Late&) {}
    Late& operator=(const Late&) { count = 0; return *this; }
  };

  const double* column(Var v) const { return (*V_.A)[v.g].data() + size_t(v.k) * (V_.stride ? V_.stride : V_.n); }
  double cost(Var v) const;                          // of a column: relative to the unit's reference
  double priced(int g, int k) const;                 // relative cost of a column minus pi times its entries
  double reduced_cost(Var v) const;
  template <class F> void entries(Var v, F&& f) const;  // f(row, value) of a basic or entering variable
  void take_differences();
  double true_objective() const;
  bool pivot(Var v, double d);                       // false if the pivot was numerically rejected
  void change_key(int g, int slot);
  double* col_of(int p) { return W_.data() + size_t(p) * stride_; }
  const double* col_of(int p) const { return W_.data() + size_t(p) * stride_; }
  void through(const std::vector<double>& a, std::vector<double>& y) const;  // y = inverse times a
  void tighten(int row, int slot, double sign);      // the slack of `row`, basic in `slot`, is about to leave
  void loosen(int row, int slot);                    // ... has entered in `slot`
  void widen(int n);                                 // room for n slots
  void compute_values();
  void compute_prices();
  void refine_prices();
  bool turn_slacks();
  bool refactor();
  void subtract(const double* f, size_t inc, double* w, int from, int to) const;
  void catch_up();                                   // applies the late pivots to W

  View V_;
  int n_ = 0, since_ = 0;
  bool stale_ = false;
  const double *lo_ = nullptr, *hi_ = nullptr;
  double big_ = 0;
  Data D_;
  std::vector<std::shared_ptr<Differences>> diff_;   // [N], or empty
  std::vector<int> key_;
  std::vector<double> key_val_;
  std::vector<Var> basic_;                           // [n] variable of every slot
  std::vector<double> x_;                            // [n] its value
  std::vector<double> W_;                            // stored part of the inverse, column by column
  Late late_;
  int tight_ = 0, stride_ = 0;                       // columns in use, distance between them
  std::vector<int> at_;                              // [n] position of a tight row's column, or -1
  std::vector<int> home_;                            // [n] slot of the row's slack if the row is not tight
  std::vector<int> row_at_;                          // [tight] row of every stored column
  std::vector<double> a_, y_, tmp_, wr_;             // a_ is zero between pivots
  std::vector<int> touched_, where_;
  std::vector<std::pair<double, int>> turning_;      // slacks that reach zero along the ray, by step
  std::minstd_rand rng_;
  std::vector<double> dkey_;                         // [N] change of the key weights along the ray
};

}  // namespace uc
