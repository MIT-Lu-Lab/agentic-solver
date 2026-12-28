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

#include "solver.hpp"

#include <omp.h>

#include <functional>
#include <numeric>
#include <random>
#include <string>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

#include "cuts.hpp"
#include "local_search.hpp"
#include "search.hpp"
#include "work_share.hpp"

namespace uc {
namespace {

// A branching decision: u[g][t] = v for cell = g*T+t < N*T, otherwise the number of units on in
// period cell - N*T is at least k (v = 1) or at most k (v = 0).
struct Branch {
  int cell;
  signed char v;
  short k = 0;
};

struct Node {
  std::vector<Branch> path;
  int last = -1;                    // entry of the last decision in the pseudo-costs
  std::shared_ptr<const std::vector<signed char>> fix;  // fixings before the last decision, from decisions and costs
  std::vector<double> center;       // multipliers of the rows shared by all nodes
  std::vector<std::pair<int, double>> more_center;   // and of the others, see NodeEngine
  std::vector<std::pair<std::shared_ptr<const Row>, double>> cuts;  // found below the root, with multipliers
  std::shared_ptr<const Engine::State> state;        // of the master, and what its rows are, see NodeEngine
  std::shared_ptr<const std::vector<int>> state_rows;
  double bound = -kInf;
};

// The open nodes by bound, and as long as somebody asks for them, by depth.
class Queue {
 public:
  bool empty() const { return by_bound_.empty(); }
  const Node& top() const { return by_bound_.begin()->second; }  // smallest bound
  void push(Node&& n) {
    const Depth d{n.path.size(), -n.bound};
    const auto i = by_bound_.emplace(n.bound, std::move(n));
    if (deep_) by_depth_.emplace(d, i);
  }
  Node pop() {
    const auto i = by_bound_.begin();
    if (deep_) {
      auto [a, b] = by_depth_.equal_range({i->second.path.size(), -i->first});
      while (a != b && a->second != i) ++a;
      by_depth_.erase(a);
    }
    return take(i);
  }
  Node pop_deepest() {
    if (!deep_) {
      deep_ = true;
      for (auto i = by_bound_.begin(); i != by_bound_.end(); ++i) by_depth_.emplace(Depth{i->second.path.size(), -i->first}, i);
    }
    const auto last = std::prev(by_depth_.end());
    const auto i = last->second;
    by_depth_.erase(last);
    return take(i);
  }
  void forget_depth() { deep_ = false, by_depth_.clear(); }

 private:
  using Nodes = std::multimap<double, Node>;
  using Depth = std::pair<size_t, double>;
  Nodes by_bound_;
  std::multimap<Depth, Nodes::iterator> by_depth_;
  bool deep_ = false;

  Node take(Nodes::iterator i) {
    Node n = std::move(i->second);
    by_bound_.erase(i);
    return n;
  }
};

// A way to split a node. Either the number of units on in a period (no `units`), or the number of
// those among some interchangeable units: they have the same data and the same fixings so far, so
// that any of them can stand for the others ("orbital branching"). One child has at most k units on,
// the other at least k+1.
struct Choice {
  int cell = 0;                     // as in Branch; the first identical unit's
  double value = 0;                 // in the relaxation
  int k = 0;
  std::vector<int> units;           // those that are on most come first
  double gain[2] = {0, 0};          // estimated rise of the bound, see choose_branch

  double up() const { return value - k; }
  std::vector<Branch> side(int v, int T) const {
    if (units.empty()) return {{cell, (signed char)v, short(k + v)}};
    std::vector<Branch> r;
    const size_t n = size_t(k) + 1;
    for (size_t i = v ? 0 : n - 1; i < (v ? n : units.size()); ++i) r.push_back({units[i] * T + cell % T, (signed char)v});
    return r;
  }
  std::vector<int> affected(int v) const { return v ? std::vector<int>(units.begin(), units.begin() + k + 1) : std::vector<int>(units.begin() + k, units.end()); }
};

// A number that some threads read while another one changes it, where an old value does no harm.
template <class T>
class Loose {
 public:
  Loose(T v = 0) : v_(v) {}
  Loose(const Loose& o) : v_(T(o)) {}
  Loose& operator=(const Loose& o) { return v_.store(T(o), std::memory_order_relaxed), *this; }
  operator T() const { return v_.load(std::memory_order_relaxed); }

 private:
  std::atomic<T> v_;
};

struct Shared {
  const Instance& I;
  const SolverOptions& opt;
  const double t0 = omp_get_wtime();
  std::mutex mu;
  std::condition_variable cv;
  Halt done;
  std::atomic<bool> dived{false};
  Halt early;                       // stops the heuristics that run before the tree is ready
  std::atomic<bool> bounding{false};  // the cuts raise the bound a lot, so that it deserves more of the threads
  bool go_on = false;               // decision shared by a parallel team
  Solution best;
  Incumbent incumbent;              // commitment and dispatch of `best`, for the local searches
  std::atomic<double> lower{-kInf};
  std::atomic<double> t_best{0};    // when `best` was found
  Pool pool;
  // Line limits found by dispatches after the root node, for the engines of all threads.
  std::unique_ptr<Network> network;  // null if no line limit can bind
  std::unique_ptr<Instance> priced;  // costs include the congestion prices of the root node
  std::vector<Violation> limits;
  const Instance& search_instance() const { return priced ? *priced : I; }
  // Tree.
  std::atomic<bool> tree_ready{false};
  std::unique_ptr<Engine> tree_engine;
  Queue open;
  std::vector<double> active;       // bound of the subtree each worker is holding
  double worst = kInf;              // no feasible schedule costs more
  double unresolved = kInf;         // smallest bound of a node that could be neither branched nor closed
  long nodes = 0;
  std::atomic<int> busy{0};         // workers holding a node
  std::atomic<int> waiting{0};      // 1: the queue is empty
  // Pseudo-costs per 2*cell + direction, where identical units share the cells of the first one:
  // gains seen in solved nodes, and estimates of the master LP over known columns. The latter are
  // too optimistic; `ratio_*` hold the average ratio.
  std::vector<Loose<float>> gain_sum, guess;
  std::vector<Loose<int>> gain_n;
  double ratio_real = 1, ratio_guess = 1;
  // Candidates of the root node whose children are evaluated before the search starts.
  std::vector<Choice> probes, counts;
  std::vector<std::pair<const Choice*, int>> trials;  // with the direction
  std::atomic<int> next{0};
  Crew crew;
  WorkShare share;                  // of trials when choosing a branch
  double t_root = 0;
  // Local searches that run alongside the root relaxation, from one of its intermediate solutions each.
  Halt rooted;                      // the root relaxation is solved
  std::shared_ptr<const Start> start;
  std::atomic<int> starts{0};       // number of those handed out
  std::atomic<int> asking{0};       // threads that could do with a new one

  // For the local searches of all threads; made by the first one that asks.
  std::shared_ptr<const MeritOrder> merit() {
    std::lock_guard<std::mutex> l(merit_mu);
    if (merit_of != &search_instance()) merit_of = &search_instance(), merit_order = std::make_shared<MeritOrder>(*merit_of);
    return merit_order;
  }
  std::mutex merit_mu;
  std::shared_ptr<const MeritOrder> merit_order;
  const Instance* merit_of = nullptr;

  Shared(const Instance& I_, const SolverOptions& o) : I(I_), opt(o), crew(o.threads) {
    done.deadline = t0 + o.time_limit, early.also = rooted.also = &done;
  }

  // Nodes whose bound reaches this value cannot improve the incumbent by more than the gap allows.
  double cutoff() const {
    const double c = incumbent.obj.load();
    return c < kInf ? c * (1 - 0.999 * opt.gap) : kInf;
  }
  // A solution of this cost would end the search. Nodes above it can wait: they matter only once
  // the lower bound has risen.
  double target() const { return std::min(cutoff(), lower / (1 - opt.gap)); }
  // Nodes are worked on until their bound reaches this value: the target, or part of the way to the
  // cutoff if that is far away. (Steps of the size of the target would be too short then, and the
  // pseudo-costs could not tell good decisions from very good ones.)
  double goal() const {
    const double lb = lower, c = cutoff();
    return c < kInf ? std::max(target(), lb + 0.6 * (c - lb)) : target();
  }
  double elapsed() const { return omp_get_wtime() - t0; }
  // Time the workers may spend on dives: half of it, less the longer nothing better has turned up.
  double primal_share() const { return 0.1 + 0.4 * std::min(1.0, 2 * t_best / elapsed()); }
  double gap() const { return best.valid() ? (best.cost - lower) / std::fabs(best.cost) : kInf; }

  void check() {  // caller holds the lock
    if (gap() <= opt.gap || elapsed() > opt.time_limit) done = true, cv.notify_all();
  }
  void offer(Solution&& s, const char* who, Crew* helpers = nullptr) {
    if (!s.valid() || s.cost >= incumbent.obj) return;
    // The schedules come from many places. Flows need no check: whatever exceeds a limit has been paid for.
    if (std::string what; max_violation(I, s, nullptr, &what, helpers) > 1e-6) {
      if (opt.verbose) std::printf("%8.3fs  %-9s rejected: %s\n", elapsed(), who, what.c_str());
      return;
    }
    std::lock_guard<std::mutex> l(mu);
    if (s.cost >= best.cost) return;
    best = std::move(s), t_best = elapsed();
    {
      std::lock_guard<std::mutex> l2(incumbent.mu);
      incumbent.u = best.u, incumbent.x = best.x, incumbent.obj = best.cost;
    }
    if (opt.verbose)
      std::printf("%8.3fs  %-9s ub %.8g  lb %.8g  gap %.3e  nodes %ld\n", elapsed(), who, best.cost, lower.load(), gap(), nodes);
    check();
  }
  void raise_lower(double b) {  // before the tree exists
    std::lock_guard<std::mutex> l(mu);
    if (b > lower) lower = b;
    check();
  }
  Solution dispatch(Engine& e, const unsigned char* u, bool exact = false) {
    const double tol = std::min(1e-6, 1e-2 * opt.gap) * std::fabs(e.bound);
    std::vector<Violation> found;
    e.halt = &done;
    Solution s = uc::dispatch(e, u, tol, incumbent.obj, &found, exact);
    announce(found);
    return s;
  }
  void announce(const std::vector<Violation>& found) {
    if (found.empty()) return;
    std::lock_guard<std::mutex> l(mu);
    for (const Violation& v : found) if (std::none_of(limits.begin(), limits.end(), [&](const Violation& w) { return w.same(v); })) limits.push_back(v);
  }
  void record(size_t i, double gain) {  // caller holds the lock
    gain_sum[i] = gain_sum[i] + float(gain), gain_n[i] = gain_n[i] + 1;
    if (guess[i] >= 0) ratio_real += gain / std::fabs(lower), ratio_guess += guess[i] / std::fabs(lower);
  }
  void update_lower() {  // from the tree; caller holds the lock
    double lb = kInf;
    if (!open.empty()) lb = open.top().bound;
    for (double b : active) lb = std::min(lb, b);
    lb = std::min({lb, unresolved, cutoff()});  // closed nodes are only known to be above the cutoff
    if (lb > lower) lower = lb;
    check();
  }
};

struct Frac { int g, t; double u; };

double frac(double v) { return std::min(v - std::floor(v), std::ceil(v) - v); }

std::vector<Frac> fractional(const Engine& e) {
  std::vector<Frac> r;
  std::vector<double> um(e.T);
  for (int g = 0; g < e.N; ++g) {
    int used = 0;
    for (auto& c : e.cols[g]) used += c.theta > 0;
    if (used < 2) continue;
    std::fill(um.begin(), um.end(), 0);
    for (auto& c : e.cols[g]) if (c.theta > 0) for (int t = 0; t < e.T; ++t) um[t] += c.s->u[t] ? c.theta : 0;
    for (int t = 0; t < e.T; ++t) if (um[t] > 1e-6 && um[t] < 1 - 1e-6) r.push_back({g, t, um[t]});
  }
  return r;
}

// A free variable to branch on when the master's commitment is integral: where the cheapest
// alternative schedule differs from the current one. -1 if everything is fixed.
int undecided(const Engine& e) {
  int free = -1, best = -1;
  double cost = kInf;
  for (int g = 0; g < e.N; ++g) {
    const Column* cur = nullptr;
    for (auto& c : e.cols[g]) if (c.theta > 0) cur = &c;
    for (auto& c : e.cols[g]) {
      if (c.banned || !cur || c.s->u == cur->s->u || std::fabs(c.cost - cur->cost) >= cost) continue;
      for (int t = 0; t < e.T; ++t)
        if (c.s->u[t] != cur->s->u[t] && e.fix[size_t(g) * e.T + t] < 0) { cost = std::fabs(c.cost - cur->cost), best = g * e.T + t; break; }
    }
    for (int t = 0; free < 0 && t < e.T; ++t) if (e.fix[size_t(g) * e.T + t] < 0) free = g * e.T + t;
  }
  return best >= 0 ? best : free;
}

// The cheapest alternative commitments of every unit at the engine's multipliers.
// The units that make_pool finds more than one commitment for.
std::vector<int> undecided(const Engine& e, double max_rc) {
  std::vector<char> open(e.N, 0);
  share(e.crew, e.N, 32, [&](int g, int) {
    static thread_local std::vector<double> rc;
    rc.clear();
    double best = kInf;
    for (auto& c : e.cols[g]) rc.push_back(c.banned ? kInf : e.reduced_cost(g, c)), best = std::min(best, rc.back());
    const std::vector<unsigned char>* one = nullptr;
    for (size_t k = 0; k < rc.size() && !open[g]; ++k) {
      if (rc[k] > best + max_rc || rc[k] >= kInf) continue;
      if (!one) one = &e.cols[g][k].s->u;
      else if (e.cols[g][k].s->u != *one) open[g] = 1;
    }
  });
  std::vector<int> units;
  for (int g = 0; g < e.N; ++g) if (open[g]) units.push_back(g);
  return units;
}

Pool make_pool(const Engine& e, double max_rc, size_t per_unit) {
  std::vector<std::vector<Pool::Item>> found(e.N);
  share(e.crew, e.N, 32, [&](int g, int) {
    auto& v = found[g];
    double best = kInf;
    for (auto& c : e.cols[g]) {
      if (c.banned) continue;
      const double rc = e.reduced_cost(g, c);
      best = std::min(best, rc);
      auto it = std::find_if(v.begin(), v.end(), [&](auto& z) { return z.u == c.s->u; });
      if (it == v.end()) v.push_back({g, rc, c.s->u});
      else it->rc = std::min(it->rc, rc);
    }
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.rc < b.rc; });
    if (v.size() > per_unit) v.resize(per_unit);
    while (!v.empty() && v.back().rc > best + max_rc) v.pop_back();
    for (auto& i : v) i.rc -= best;
  });
  Pool P;
  for (int g = 0; g < e.N; ++g) {
    if (found[g].size() < 2) continue;
    P.units.push_back(g);
    std::move(found[g].begin(), found[g].end(), std::back_inserter(P.items));
  }
  std::sort(P.items.begin(), P.items.end(), [](auto& a, auto& b) { return a.rc < b.rc; });
  return P;
}

// The heaviest column of every unit.
void heaviest(const Engine& e, std::vector<unsigned char>& u, std::vector<double>& x) {
  const int T = e.T;
  u.resize(size_t(e.N) * T), x.resize(u.size());
  share(e.crew, e.N, 32, [&](int g, int) {
    const Column* b = nullptr;
    for (auto& c : e.cols[g]) if (!c.banned && (!b || c.theta > b->theta)) b = &c;
    std::copy(b->s->u.begin(), b->s->u.end(), u.begin() + long(g) * T);
    std::copy(b->s->x.begin(), b->s->x.end(), x.begin() + long(g) * T);
  });
}

// Thresholds of the dives: fix to one above, to zero below, and at least this share per step.
constexpr double kAtOnce[3] = {0.51, 0.49, 1};
constexpr double kRound[][3] = {{0.9, 0.05, 0.1}, {0.8, 0.1, 0.12}, {0.95, 0.02, 0.06}, {0.9, -1, 0.1},
                                {0.99, 0.01, 0.15}, {0.8, 0.02, 0.06}, {0.7, 0.2, 0.1}, {0.95, 0.1, 0.25}};

// A worker's engine together with the rows that are not part of the root relaxation: counts of the
// units on in a period (key 2*t + v), line limits found later (key 2*T + position in the list), and
// cuts found in the tree. Those hold everywhere, but only the nodes below bring them along.
class NodeEngine {
 public:
  explicit NodeEngine(const Engine& root) : e(root), base_(root.nrow()), base_aux_(root.naux()), row_(2 * root.T, -1), level_(2 * root.T, kNone) {
    for (int i = 2 * e.T; i < base_; ++i) e.keep_row(i);
  }
  Engine e;

  // Adds the line limits other threads have found. Returns the number of new rows.
  int update(Shared& S) {
    int n = 0;
    std::vector<Violation> fresh;
    {
      std::lock_guard<std::mutex> l(S.mu);
      fresh.assign(S.limits.begin() + long(late_.size()), S.limits.end());
    }
    for (const Violation& v : fresh) {
      late_.push_back(e.add_limit(v) ? e.nrow() - 1 : -1);
      if (late_.back() >= 0) e.keep_row(late_.back()), ++n;
    }
    return n;
  }
  void load(const Node& node) {
    if (node.fix) e.fix = *node.fix; else e.reset_fixings();
    std::vector<double> c = node.center;
    c.resize(e.nrow(), 0);
    e.set_center(c);
    std::fill(level_.begin(), level_.end(), kNone);
    for (const Branch& b : node.path) if (b.cell < e.N * e.T) e.fix[b.cell] = b.v;
    e.apply_fixings();
    for (const Branch& b : node.path) if (b.cell >= e.N * e.T) count(b);
    for (size_t i = 0; i < row_.size(); ++i) if (row_[i] >= 0 && level_[i] == kNone) e.set_row(row_[i], 0, false);
    c = e.center;
    for (auto& [r, v] : node.cuts) {
      auto it = std::find_if(cuts_.begin(), cuts_.end(), [&](auto& c) { return c.first == r; });
      if (it == cuts_.end()) cuts_.push_back({r, e.add_row(r)}), c.push_back(0), it = cuts_.end() - 1;
      c[it->second] = v;
    }
    for (auto [i, v] : node.more_center)
      if (const int r = i < 2 * e.T ? row_[i] : i - 2 * e.T < int(late_.size()) ? late_[i - 2 * e.T] : -1; r >= 0) c[r] = v;
    e.set_center(c);
    if (!node.state) return;
    std::vector<int> row = *node.state_rows;
    for (int& i : row) {
      if (i == kNone) i = -1;
      else if (i < 0) i = std::find_if(cuts_.begin(), cuts_.end(), [&, j = size_t(-i - 1)](auto& q) { return q.first == node.cuts[j].first; })->second;
      else if (i >= base_ + 2 * e.T) i = i - base_ - 2 * e.T < int(late_.size()) ? late_[i - base_ - 2 * e.T] : -1;
      else if (i >= base_) i = row_[i - base_];
    }
    if (e.restore(*node.state, row)) e.apply_fixings();
  }
  void store_center(Node& node) const {
    node.center.assign(e.center.begin(), e.center.begin() + base_);
    node.more_center.clear();
    for (size_t i = 0; i < row_.size(); ++i) if (level_[i] != kNone && e.center[row_[i]] != 0) node.more_center.push_back({int(i), e.center[row_[i]]});
    for (size_t i = 0; i < late_.size(); ++i) if (late_[i] >= 0 && e.center[late_[i]] != 0) node.more_center.push_back({int(2 * e.T + i), e.center[late_[i]]});
    node.cuts.clear();
    std::vector<int> code(size_t(e.nrow()), kNone);
    std::iota(code.begin(), code.begin() + base_, 0);
    for (size_t i = 0; i < row_.size(); ++i) if (row_[i] >= 0) code[row_[i]] = base_ + int(i);
    for (size_t i = 0; i < late_.size(); ++i) if (late_[i] >= 0) code[late_[i]] = base_ + 2 * e.T + int(i);
    for (auto& [r, i] : cuts_)
      if (e.center[i] != 0 || !e.lp().can_drop_row(i)) node.cuts.push_back({r, e.center[i]}), code[i] = -int(node.cuts.size());
    node.state_rows = std::make_shared<const std::vector<int>>(std::move(code));
    node.state.reset();
    auto state = e.state();
    // Engines agree on the aux variables of the root only.
    if (std::none_of(state.basic.begin(), state.basic.end(), [&](auto& b) { return b.first == MasterLP::kAux && b.second >= base_aux_; }))
      node.state = std::make_shared<const Engine::State>(std::move(state));
  }
  // Adds cuts violated by the relaxation. Returns their number.
  int separate(const CutOptions& opt) {
    auto found = find_cuts(e, opt);
    for (Row& r : found) {
      auto p = std::make_shared<const Row>(std::move(r));
      cuts_.push_back({p, e.add_row(p)});
    }
    return int(found.size());
  }
  // Drops cuts that are not in use (any more).
  void clean(int age) {
    if (cuts_.empty()) return;
    std::vector<int> to;
    if (!e.remove_idle_rows(age, &to)) return;
    for (int& i : row_) if (i >= 0) i = to[i];
    for (int& i : late_) if (i >= 0) i = to[i];
    size_t k = 0;
    for (auto& c : cuts_) if (to[c.second] >= 0) cuts_[k++] = {c.first, to[c.second]};
    cuts_.resize(k);
  }
  // Applies one more decision. Returns a bound for the child.
  double branch(const Choice& c, int v) {
    if (c.units.empty()) return count(c.side(v, e.T)[0]), e.bound;
    return e.tighten(c.affected(v), c.cell % e.T, v);
  }

 private:
  static constexpr int kNone = INT_MIN;
  int base_, base_aux_;
  std::vector<int> row_;              // per 2*t + v: row index or -1
  std::vector<int> level_;            // current right-hand side
  std::vector<int> late_;             // per entry of Shared::limits: row index or -1 (known before)
  std::vector<std::pair<std::shared_ptr<const Row>, int>> cuts_;  // with the row index
  void count(const Branch& b) {
    const int t = b.cell - e.N * e.T, i = 2 * t + b.v;
    level_[i] = std::max(level_[i], b.v ? int(b.k) : -int(b.k));
    if (row_[i] < 0) {
      Row r;
      r.t = t, r.rhs = level_[i], r.alpha.assign(e.N, b.v ? 1 : -1), r.beta.assign(e.N, 0), r.decision = true;
      row_[i] = e.add_row(std::move(r));
      e.keep_row(row_[i]);
    }
    e.set_row(row_[i], level_[i], true);
  }
};

EngineOptions node_options(double bound, double cutoff) {
  EngineOptions o;
  const double scale = std::fabs(bound);
  o.cutoff = cutoff, o.max_iter = 30;
  o.tol = cutoff < kInf ? std::clamp(0.05 * (cutoff - bound), 1e-7 * scale, 1e-5 * scale) : 1e-5 * scale;
  o.primal_tol = 10 * o.tol;
  return o;
}

// The split of the units interchangeable with g by their number on in period t.
Choice unit_choice(const Engine& e, int g, int t) {
  const int T = e.T;
  Choice c;
  c.cell = e.I.twin[g] * T + t;
  std::vector<std::pair<double, int>> v;
  const auto f = e.fix.begin() + long(g) * T;
  for (int h : e.I.kin[e.I.twin[g]])
    if (std::equal(f, f + T, e.fix.begin() + long(h) * T)) v.push_back({e.mean_u(h, t), h}), c.value += v.back().first;
  std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
  for (auto& [u, h] : v) c.units.push_back(h);
  // If the number is integral, split at the side of it where unit g would have to change.
  const double near = std::round(c.value);
  c.k = std::fabs(c.value - near) > 1e-6 ? int(std::floor(c.value)) : e.mean_u(g, t) < 0.5 ? int(near) : int(near) - 1;
  c.k = std::clamp(c.k, 0, int(v.size()) - 1);
  return c;
}

// Fractional candidates: the most fractional period of every set of interchangeable units and, given
// the decisions so far, the count of every period.
std::vector<Choice> candidates(const Engine& e, const std::vector<Frac>& fr, const std::vector<Branch>* path) {
  const int T = e.T, N = e.N;
  std::vector<Choice> r;
  std::vector<char> seen(N, 0);
  std::vector<double> sum(T);
  for (size_t i = 0; i < fr.size(); ++i) {
    const int g = fr[i].g;
    if (seen[g]) continue;
    const auto f = e.fix.begin() + long(g) * T;
    std::fill(sum.begin(), sum.end(), 0);
    for (int h : e.I.kin[e.I.twin[g]]) {
      if (h != g && !std::equal(f, f + T, e.fix.begin() + long(h) * T)) continue;
      seen[h] = 1;
      for (auto& c : e.cols[h]) if (c.theta > 0) for (int t = 0; t < T; ++t) sum[t] += c.s->u[t] ? c.theta : 0;
    }
    int b = 0;
    for (int t = 1; t < T; ++t) if (frac(sum[t]) > frac(sum[b])) b = t;
    if (frac(sum[b]) > 1e-6) r.push_back(unit_choice(e, g, b));
  }
  std::fill(sum.begin(), sum.end(), 0);
  if (path)
    for (int g = 0; g < N; ++g)
      for (auto& c : e.cols[g]) if (c.theta > 0) for (int t = 0; t < T; ++t) sum[t] += c.s->u[t] ? c.theta : 0;
  for (int t = 0; t < T; ++t) {
    if (frac(sum[t]) <= 1e-2) continue;
    const int cell = N * T + t, k = int(std::floor(sum[t]));
    // Rows hold up to a tolerance only: a count can stay fractional after the decision about it.
    if (std::any_of(path->begin(), path->end(), [&](const Branch& b) { return b.cell == cell && (b.v ? b.k > k : b.k <= k); })) continue;
    r.push_back({cell, sum[t], k, {}, {}});
  }
  if (r.empty() && !fr.empty()) {  // only the roles within sets of interchangeable units are open
    const Frac& f = *std::max_element(fr.begin(), fr.end(), [](const Frac& a, const Frac& b) { return frac(a.u) < frac(b.u); });
    r.push_back(unit_choice(e, f.g, f.t));
  }
  return r;
}

// Chooses among the candidates by the product of the expected gains, capped at what is needed to
// close the node.
// `solve` (optional) returns the true gain of a candidate's child; it is asked about up to `max_solves`
// promising candidates of which little is known yet. Threads without work join in. Where even the best of them
// leaves the children far from the cutoff, more candidates are tried. Some congested networks need that; trying as many
// in every node slows down the others.
Choice choose_branch(Engine& e, Shared& S, const std::vector<Frac>& fr, const std::vector<Branch>* path, double cutoff, int max_probe,
                     int max_solves = 0, const std::function<double(const Choice&, int)>& solve = {}) {
  auto cand = candidates(e, fr, path);
  std::sort(cand.begin(), cand.end(), [&](auto& a, auto& b) { return frac(a.value) > frac(b.value); });
  const double scale = std::fabs(e.bound), eps = 1e-7 * scale, need = cutoff < kInf ? std::max(cutoff - e.bound, 10 * eps) : 1e-3 * scale;
  double best = -1, ratio;
  { std::lock_guard<std::mutex> l(S.mu); ratio = std::min(1.0, S.ratio_real / S.ratio_guess); }
  Choice* pick = &cand[0];
  auto score = [&](const Choice& c) {
    const double lo = std::min(c.gain[0], c.gain[1]), hi = std::max(c.gain[0], c.gain[1]);
    return std::clamp(lo, eps, need) * std::clamp(hi, eps, need);
  };
  int probes = 0;
  for (auto& c : cand) {
    auto& gain = c.gain;
    for (int v = 0; v < 2; ++v) {
      const size_t i = 2 * size_t(c.cell) + v;
      if (S.gain_n[i] > 0) { gain[v] = S.gain_sum[i] / S.gain_n[i]; continue; }
      if (c.units.empty()) { gain[v] = 0; continue; }
      if (S.guess[i] < 0) {
        if (probes >= max_probe) { gain[v] = eps; continue; }
        ++probes;
        S.guess[i] = float(std::clamp(e.probe(c.affected(v), c.cell % e.T, v, 200) - e.bound, 0.0, 2 * need));
      }
      gain[v] = ratio * S.guess[i];
    }
    const double s = score(c);
    if (s > best) best = s, pick = &c;
  }
  if (max_solves > 0) {
    std::sort(cand.begin(), cand.end(), [&](auto& a, auto& b) { return score(a) > score(b); });
    best = -1, pick = &cand[0];
    int look = 4, enough = 4;  // candidates without improvement before the search ends, and trials that make a gain known
    auto unknown = [&](const Choice& c) { return std::min<int>(S.gain_n[2 * size_t(c.cell)], S.gain_n[2 * size_t(c.cell) + 1]) < enough; };
    std::vector<char> known(cand.size(), 0);
    int worse = 0;
    bool thorough = e.N * e.T < 1000;  // nodes of tiny instances cost less than the trials
    for (size_t k = 0; k < cand.size(); ++k) {
      if (score(cand[k]) <= best && ++worse > look) {
        if (thorough || 20 * std::sqrt(best) > need) break;
        thorough = true, look = 32, enough = 8, max_solves += 24, worse = 0;
      }
      if (!known[k] && max_solves > 0 && unknown(cand[k])) {
        std::vector<size_t> now{k};
        const int idle = S.opt.threads - S.busy;
        for (size_t j = k + 1; j < cand.size() && 2 * int(now.size()) <= idle && int(now.size()) < max_solves; ++j)
          if (unknown(cand[j])) now.push_back(j);
        max_solves -= int(now.size());
        S.share.run(2 * int(now.size()), [&](int i) { Choice& c = cand[now[size_t(i) / 2]]; c.gain[i % 2] = solve(c, i % 2); });
        for (size_t j : now) known[j] = 1;
      }
      if (const double s = score(cand[k]); s > best) best = s, pick = &cand[k], worse = 0;
    }
  }
  return *pick;
}

// Hands the schedules in u of interchangeable units round so that they resemble the relaxation.
void match_roles(const Engine& e, std::vector<unsigned char>& u) {
  const int T = e.T, N = e.N;
  std::vector<char> seen(N, 0);
  std::vector<int> set;
  for (int g = 0; g < N; ++g) {
    if (seen[g]) continue;
    const auto f = e.fix.begin() + long(g) * T;
    set.clear();
    for (int h : e.I.kin[e.I.twin[g]])
      if (h >= g && std::equal(f, f + T, e.fix.begin() + long(h) * T)) set.push_back(h), seen[h] = 1;
    if (set.size() < 2) continue;
    struct Pair { double agree; int unit, from; };
    std::vector<Pair> pairs;
    for (int a : set)
      for (int b : set) {
        double agree = 0;
        for (auto& c : e.cols[a]) {
          if (c.theta <= 0) continue;
          int same = 0;
          for (int t = 0; t < T; ++t) same += c.s->u[t] == u[size_t(b) * T + t];
          agree += c.theta * same;
        }
        pairs.push_back({agree, a, b});
      }
    std::stable_sort(pairs.begin(), pairs.end(), [](auto& p, auto& q) { return p.agree > q.agree; });
    std::vector<unsigned char> old;
    for (int h : set) old.insert(old.end(), u.begin() + long(h) * T, u.begin() + long(h + 1) * T);
    std::vector<char> filled(set.size(), 0), used(set.size(), 0);
    auto index = [&](int h) { return size_t(std::lower_bound(set.begin(), set.end(), h) - set.begin()); };
    for (auto& p : pairs) {
      const size_t a = index(p.unit), b = index(p.from);
      if (filled[a] || used[b]) continue;
      filled[a] = used[b] = 1;
      std::copy_n(old.begin() + long(b) * T, T, u.begin() + long(p.unit) * T);
    }
  }
}

// Primal side: rounding dives and local search, until `stop`.
class Heuristics {
 public:
  Heuristics(Shared& S_, unsigned seed) : S(S_), ls_(S_.search_instance(), S_.merit(), seed), rng_(seed) { until(S.early); }
  void until(const Halt& h) { halt_ = ls_.halt = &h; }

  void local(const Engine& from, const char* who) {
    std::vector<unsigned char> u;
    std::vector<double> x;
    heaviest(from, u, x);
    ls_.load(u.data(), x.data());
    descend(from);
    offer_local(from, who);
  }
  // The heaviest schedules of the relaxation, made to fit together. With many units, that is often good enough.
  // Returns its cost.
  double simple(const Engine& from, const char* who) {
    std::vector<unsigned char> u;
    std::vector<double> x;
    heaviest(from, u, x);
    ls_.load(u.data(), x.data(), from.crew);
    if (ls_.penalty() < 1e-6 && ls_.objective() <= S.target()) {
      if (!S.I.lines.empty() && !S.network) S.network = std::make_unique<Network>(S.I, from.crew);
      Solution s = from_dispatch(S.I, ls_.u(), ls_.x(), S.network.get(), from.crew);
      const double cost = s.cost;
      if (cost <= S.target()) S.offer(std::move(s), who, from.crew);
      return cost;
    }
    return ls_.objective();
  }
  // Without line limits only.
  void local(const Start& from, const char* who) {
    ls_.load(from.u.data(), from.x.data());
    if (*halt_) return;
    aim();
    ls_.descend(from.units, 1e-7 * std::fabs(from.bound));
    if (ls_.penalty() < 1e-6) S.offer(from_dispatch(S.I, ls_.u(), ls_.x()), who);
  }
  void round(const Engine& from, const double* rule, const char* who, Crew* crew = nullptr) {
    Engine d = from;
    d.crew = crew, d.halt = halt_;
    DiveOptions o;
    const double scale = std::fabs(from.bound);
    o.tol = 1e-5 * scale, o.slack = 0.5 * S.opt.gap * scale, o.up = rule[0], o.down = rule[1], o.share = rule[2];
    o.cutoff = std::min(S.incumbent.obj.load(), from.bound + (S.tree_ready ? 1e-2 : 5e-2) * scale);
    if (!crew) o.patience = 3;  // with many units (see `search`) a few more cost more than some steps
    const auto u = dive(d, o);
    if (u.empty()) return;
    Solution s = S.dispatch(d, u.data());
    if (!s.valid()) return;
    ls_.load(s.u.data(), s.x.data());
    S.offer(std::move(s), who);
    descend(from);
    offer_local(from, who);
  }
  // Looks for a better solution among those that differ from the incumbent in a few consecutive periods
  // only, by a depth-first tree search. The number of periods adapts itself, so that most of these
  // searches are just about completed within the node limit.
  void neighborhood(const Engine& from, int max_nodes) {
    const int N = from.N, T = from.T;
    std::vector<unsigned char> u;
    {
      std::lock_guard<std::mutex> l(S.incumbent.mu);
      u = S.incumbent.u;
    }
    if (u.empty()) return;
    match_roles(from, u);
    // Prefer windows where the relaxation disagrees with the incumbent.
    const int len = std::clamp(int(window_), 1, T);
    std::vector<double> miss(T + 1, 0.0);
    for (int g = 0; g < N; ++g)
      for (auto& c : from.cols[g])
        if (c.theta > 0) for (int t = 0; t < T; ++t) if (c.s->u[t] != u[size_t(g) * T + t]) miss[t] += c.theta;
    std::vector<double> weight(size_t(T - len + 1));
    for (int a = 0; a + len <= T; ++a) weight[a] = 0.1 + std::accumulate(miss.begin() + a, miss.begin() + a + len, 0.0);
    const int first = std::discrete_distribution<int>(weight.begin(), weight.end())(rng_);
    std::vector<signed char> fix = from.fix;
    for (int g = 0; g < N; ++g)
      for (int t = 0; t < T; ++t) {
        const size_t i = size_t(g) * T + t;
        if (t < first || t >= first + len) fix[i] = (signed char)u[i];
        else if (fix[i] >= 0 && fix[i] != u[i]) fix[i] = -1;
      }
    Engine e = from;
    const double scale = std::fabs(from.bound);
    struct Open { std::vector<signed char> fix; double bound; };
    std::vector<Open> stack{{std::move(fix), -kInf}};
    int nodes = 0;
    e.halt = halt_;
    while (!stack.empty() && nodes < max_nodes && !*halt_) {
      const double ub = S.incumbent.obj, cutoff = ub - std::max(0.25 * (ub - S.target()), 1e-6 * scale);
      Open n = std::move(stack.back());
      stack.pop_back();
      if (n.bound >= cutoff) continue;
      ++nodes;
      e.fix = std::move(n.fix);
      e.apply_fixings();
      if (!e.ensure_columns()) continue;
      EngineOptions o;
      o.max_iter = 15, o.tol = 5e-6 * scale, o.primal_tol = 1e-4 * o.tol, o.cutoff = cutoff;
      e.scale_box(0.1);
      e.bound = -kInf;
      const double b = e.solve(o);
      if (*halt_) break;
      if (b >= cutoff) continue;
      if (e.fix_by_cost(cutoff) && !e.ensure_columns()) continue;
      if (nodes == 1) e.keep_fixings();
      const auto fr = fractional(e);
      if (fr.empty()) {
        for (int g = 0; g < N; ++g)
          for (auto& c : e.cols[g]) if (c.theta > 0) { std::copy(c.s->u.begin(), c.s->u.end(), u.begin() + long(g) * T); break; }
        Engine d = e;
        Solution s = S.dispatch(d, u.data());
        S.offer(std::move(s), "window");
        continue;
      }
      if (nodes % 4 == 1) local(e, "window+");
      const Choice c = choose_branch(e, S, fr, nullptr, cutoff, 8);
      int v = c.up() > 0.3;
      if (std::fabs(c.gain[0] - c.gain[1]) > 0.1 * std::max(c.gain[0], c.gain[1])) v = c.gain[1] < c.gain[0];
      for (int side : {1 - v, v}) {
        Open child{e.fix, b};
        for (const Branch& f : c.side(side, T)) child.fix[size_t(f.cell)] = f.v;
        stack.push_back(std::move(child));
      }
    }
    if (!*halt_) window_ = std::clamp(!stack.empty() ? window_ / 1.32 : window_ * 1.15, 2.0, double(T));
  }
  template <class Stop>
  void explore(const Engine& from, Stop stop) {
    if (S.incumbent.obj >= kInf || S.priced) return;
    aim();
    ls_.explore(S.pool, tol(from), S.incumbent, [&] { return S.done || stop(); },
                [&] { S.offer(from_dispatch(S.I, ls_.u(), ls_.x(), S.network.get()), "local"); });
  }

 private:
  Shared& S;
  const Halt* halt_;
  LocalSearch ls_;
  std::mt19937 rng_;
  double window_ = 6;  // periods left open by neighborhood()
  // Ends the local search with a solution that ends everything. With line limits, it cannot tell.
  void aim() {
    if (S.priced) ls_.goal = nullptr;
    else ls_.goal = [this] { return S.target(); };
  }
  void descend(const Engine& from) {
    aim();
    ls_.descend(S.pool.units, tol(from));
  }
  // The local search does not know line limits; if there are any, the dispatch takes care of them.
  void offer_local(const Engine& from, const char* who) {
    if (ls_.penalty() >= 1e-6) return;
    if (!S.priced) return S.offer(from_dispatch(S.I, ls_.u(), ls_.x(), S.network.get()), who);
    Engine d = from;
    S.offer(S.dispatch(d, ls_.u().data()), who);
  }
  double tol(const Engine& e) const { return 1e-7 * std::fabs(e.bound); }
};

// Evaluates the candidates of the root node with all threads: single variables by the master LP
// first, then the best of them and the counts by column generation.
void run_trials(Shared& S) {
  const int T = S.tree_engine->T, cells = S.tree_engine->N * T;
  const Node root = S.open.top();
  const double scale = std::fabs(root.bound);
  NodeEngine ne(*S.tree_engine);
#pragma omp barrier
  for (int k; (k = S.next++) < 2 * int(S.probes.size()) && !S.done;) {
    const Choice& c = S.probes[k / 2];
    const double gain = ne.e.probe(c.affected(k % 2), c.cell % T, k % 2, 200) - root.bound;
    S.guess[2 * size_t(c.cell) + k % 2] = float(std::clamp(gain, 0.0, 0.01 * scale));
  }
  auto run = [&] {
    for (int k; (k = S.next++) < int(S.trials.size()) && !S.done;) {
      Node n = root;
      const auto [c, v] = S.trials[k];
      n.path = c->side(v, T);
      ne.load(n);
      const double cutoff = S.cutoff();
      ne.e.scale_box(0.1);
      EngineOptions o = node_options(root.bound, cutoff);
      o.max_iter = 10;
      const double b = std::min(ne.e.solve(o), cutoff < kInf ? cutoff : kInf);
      std::lock_guard<std::mutex> l(S.mu);
      if (!S.done) S.record(2 * size_t(c->cell) + v, std::clamp(b - root.bound, 0.0, 0.01 * scale));
    }
  };
#pragma omp barrier
#pragma omp single
  {
    auto score = [&](const Choice& c) { return std::max<double>(S.guess[2 * size_t(c.cell)], 1e-7 * scale) * std::max<double>(S.guess[2 * size_t(c.cell) + 1], 1e-7 * scale); };
    std::sort(S.probes.begin(), S.probes.end(), [&](auto& a, auto& b) { return score(a) > score(b); });
    for (size_t i = 0; i < std::min<size_t>(S.probes.size(), 12); ++i) for (int v = 0; v < 2; ++v) S.trials.push_back({&S.probes[i], v});
    // A sample of the counts tells whether they are of any use in this instance.
    std::sort(S.counts.begin(), S.counts.end(), [](auto& a, auto& b) { return frac(a.value) > frac(b.value); });
    for (size_t i = 0; i < std::min<size_t>(S.counts.size(), 8); ++i) for (int v = 0; v < 2; ++v) S.trials.push_back({&S.counts[i], v});
    S.next = 0;
  }
  run();
#pragma omp barrier
#pragma omp single
  {
    double single = 0, count = 0;
    for (auto& [c, v] : S.trials) {
      const size_t i = 2 * size_t(c->cell);
      double& best = c->cell < cells ? single : count;
      if (S.gain_n[i] && S.gain_n[i + 1]) best = std::max(best, double(S.gain_sum[i]) * S.gain_sum[i + 1]);
    }
    std::vector<std::pair<const Choice*, int>> more;
    if (count > 0.01 * single)
      for (const Choice& c : S.counts)
        if (S.gain_n[2 * size_t(c.cell)] == 0) for (int v = 0; v < 2; ++v) more.push_back({&c, v});
    S.trials.swap(more), S.next = 0;
  }
  run();
}

void worker(Shared& S, int id, Heuristics& heur) {
  NodeEngine ne(*S.tree_engine);
  Engine& e = ne.e;
  const int T = e.T;
  Node node;
  bool have = false;
  long local = 0, dives = id, fixed = 0;
  double t_start = omp_get_wtime(), t_dive = 0, t_local = 0;
  while (true) {
    if (!have) {
      std::unique_lock<std::mutex> l(S.mu);
      S.active[id] = kInf;
      --S.busy;
      S.update_lower();
      while (!S.done && S.open.empty() && S.busy > 0) {  // use the time while others are branching
        l.unlock();
        while (S.share.help()) {}
        heur.explore(e, [&] { return S.waiting == 0 || S.busy == 0 || S.share.wanted(); });
        l.lock();
        if (S.open.empty() && S.busy > 0 && !S.done) S.cv.wait_for(l, std::chrono::microseconds(200));
      }
      if (S.done || S.open.empty()) { S.done = true; S.cv.notify_all(); return; }
      // Without a solution there is nothing to prune with, and following the bound may never get to the bottom of the tree.
      if (S.incumbent.obj < kInf) S.open.forget_depth(), node = S.open.pop();
      else node = id % 2 ? S.open.pop_deepest() : S.open.pop();
      S.waiting = int(S.open.empty());
      S.active[id] = node.bound;
      ++S.busy;
      l.unlock();
      if (node.bound >= S.cutoff()) continue;
      ne.update(S);
      ne.load(node);
      have = true;
    }
    const double scale = std::fabs(node.bound), before = node.bound, lower = S.lower;
    // Nodes above the target are worked on only while the better ones are in other hands.
    const bool early = before >= S.goal();
    const double cutoff = early ? S.cutoff() : S.goal();
    // A node whose bound has risen this far goes back to the queue.
    const double limit = early ? before + 0.25 * (std::min(cutoff, before + S.opt.gap * scale) - before) : lower + 0.25 * (cutoff - lower);
    EngineOptions o = node_options(node.bound, cutoff);
    o.exact = 0.1;
    e.scale_box(0.1);
    double b = e.solve(o);
    if (b < cutoff && b < S.cutoff() && e.fix_by_cost(S.cutoff())) {
      ++fixed;
      if (!e.ensure_columns()) b = kInf;
    }
    ++local;
    if (b > S.worst) b = kInf;           // infeasible
    {
      std::lock_guard<std::mutex> l(S.mu);
      ++S.nodes;
      node.bound = std::max(node.bound, b);
      if (node.last >= 0 && !S.done)
        S.record(size_t(node.last), std::min(node.bound, std::max(cutoff < kInf ? cutoff : before + 0.01 * scale, before)) - before);
      S.active[id] = node.bound;
      S.update_lower();
      if (S.done) return;
    }
    ne.clean(1);
    for (int r = 0; r < 10 && node.bound < limit; ++r) {
      CutOptions co;
      co.per_round = 8;
      if (!ne.separate(co)) break;
      const double old = node.bound;
      b = e.solve(o);
      ne.clean(2);
      std::lock_guard<std::mutex> l(S.mu);
      node.bound = std::max(node.bound, b);
      S.active[id] = node.bound;
      S.update_lower();
      if (S.done) return;
      if (node.bound - old < 0.02 * (limit - old)) break;
    }
    if (node.bound >= limit && node.bound > before) {
      if (node.bound < S.cutoff()) {
        ne.store_center(node);
        if (fixed) node.fix = std::make_shared<std::vector<signed char>>(e.fix), fixed = 0;
        std::lock_guard<std::mutex> l(S.mu);
        S.open.push(std::move(node));
        S.waiting = 0;
      }
      have = false;
      continue;
    }
    auto fr = fractional(e);
    if (S.network && fr.empty()) {
      // Limits that the relaxation does not know yet have to come first: no branching can make up for them.
      S.announce(e.violated_limits(1e-5, 5));
      if (ne.update(S)) continue;
    }
    if (fr.empty()) {
      // The master's commitment is integral. If the node is solved, its dispatch closes it through
      // the cutoff; otherwise the master was not converged and the node has to go on.
      std::vector<unsigned char> u(size_t(e.N) * T);
      for (int g = 0; g < e.N; ++g)
        for (auto& c : e.cols[g]) if (c.theta > 0) { std::copy(c.s->u.begin(), c.s->u.end(), u.begin() + long(g) * T); break; }
      {
        const bool leaf = undecided(e) < 0;
        Engine d = e;
        S.offer(S.dispatch(d, u.data(), leaf), "node");
        if (leaf) node.bound = std::max(node.bound, d.bound);  // nothing left to decide
      }
      if (node.bound >= S.cutoff()) { have = false; continue; }
      ne.update(S);
      o.cutoff = S.cutoff(), o.tol = o.primal_tol = 1e-7 * scale, o.max_iter = 100, o.exact = 0;
      node.bound = std::max(node.bound, e.solve(o));
      if (node.bound >= S.cutoff()) { have = false; continue; }
      fr = fractional(e);
      if (fr.empty()) {
        const int i = undecided(e);
        if (i < 0) {
          std::lock_guard<std::mutex> l(S.mu);
          S.unresolved = std::min(S.unresolved, node.bound);
          have = false;
          continue;
        }
        fr.push_back({i / T, i % T, e.mean_u(i / T, i % T)});
      }
    }
    auto child_gain = [&](const Choice& c, int v) {
      NodeEngine t(ne);
      const double cut = S.cutoff();
      t.branch(c, v);
      t.e.scale_box(0.1);
      EngineOptions q = node_options(node.bound, cut);
      q.max_iter = 10;
      const double gain = std::clamp(std::min(t.e.solve(q), cut < kInf ? cut : kInf) - e.bound, 0.0, 0.01 * scale);
      std::lock_guard<std::mutex> l(S.mu);
      if (!S.done) S.record(2 * size_t(c.cell) + v, gain);
      return gain;
    };
    const Choice c = choose_branch(e, S, fr, &node.path, std::max(S.goal(), node.bound * (1 + 1e-7)), node.path.size() < 4 ? 32 : 8,
                                   node.path.size() < 30 ? 8 : 0, child_gain);
    // First into the direction the relaxation prefers; the sibling waits in the queue.
    const int v = c.up() > (c.units.empty() ? 0.5 : 0.3);
    Node sibling = node;
    ne.store_center(sibling);
    if (fixed) sibling.fix = std::make_shared<std::vector<signed char>>(e.fix), fixed = 0;
    node.fix = sibling.fix;
    node.center = sibling.center, node.more_center = sibling.more_center, node.cuts = sibling.cuts;
    node.state = sibling.state, node.state_rows = sibling.state_rows;
    for (const Branch& b : c.side(!v, T)) sibling.path.push_back(b);
    for (const Branch& b : c.side(v, T)) node.path.push_back(b);
    sibling.last = 2 * c.cell + !v, node.last = 2 * c.cell + v;
    {
      std::lock_guard<std::mutex> l(S.mu);
      S.open.push(std::move(sibling));
      S.waiting = 0;
      S.cv.notify_one();
    }
    // Primal side, within a share of the time. The node returns to the queue before a dive, which
    // can take long: others may go on with it, and it does not hold up the lower bound.
    double now = omp_get_wtime();
    if (t_dive < S.primal_share() * (now - t_start)) {
      {
        std::lock_guard<std::mutex> l(S.mu);
        S.open.push(std::move(node));
        S.active[id] = kInf;
        S.cv.notify_one();
      }
      have = false;
      if (t_local < 0.1 * (now - t_start)) heur.local(e, "rounding"), t_local += omp_get_wtime() - now, now = omp_get_wtime();
      ++dives;
      if (S.incumbent.obj < kInf && dives > id + 1) heur.neighborhood(e, 100);
      else heur.round(e, kRound[dives % 8], "dive");
      t_dive += omp_get_wtime() - now;
      continue;
    }
    if (ne.branch(c, v) >= S.cutoff()) have = false;
  }
}

// Cut rounds on the root relaxation while they pay off, then hands the root node to the workers.
void prepare_tree(Shared& S, const Engine& root) {
  auto e = std::make_unique<Engine>(root);
  e->crew = &S.crew;
  const double scale = std::fabs(root.bound);
  const double unit = S.opt.gap * scale;
  EngineOptions o;
  // New cuts serve the bound better than a converged master, unless line limits have to be found as well.
  // Over a long horizon, the cuts of all periods make a large master LP. Fewer of them at a time do better there.
  const bool lengthy = root.T > 100;
  CutOptions few;
  if (lengthy) few.per_round = 5;
  o.max_iter = S.network ? 15 : lengthy ? 10 : 5, o.tol = o.primal_tol = 2e-6 * scale;
  o.watch = [&] { S.raise_lower(e->bound); };  // it may do before the round has converged
  std::vector<std::pair<double, double>> past{{omp_get_wtime(), e->bound}};  // time and bound after each round
  int rounds = 0;
  for (bool paid = true; rounds < 150 && paid && !S.done && e->bound < S.cutoff(); ++rounds) {
    e->remove_idle_rows(lengthy ? 1 : 2);
    int n = add_cuts(*e, few);
    if (S.network) n += add_violated_limits(*e, 1e-3, 3);
    const bool open = e->iterations >= o.max_iter && (e->model > e->bound + 0.3 * unit || e->repair_cost() > 0.3 * unit);  // not converged
    if (!n && !open) break;
    e->solve(o);
    S.raise_lower(e->bound);
    if (e->bound > root.bound + unit) S.bounding = true;
    // The search would raise the bound by about one unit per second. Judged by a few rounds, as single ones vary a lot.
    past.push_back({omp_get_wtime(), e->bound});
    if (past.size() > 4 && !open) {
      const auto& [time, bound] = past[past.size() - 5];
      paid = e->bound - bound >= 2 * unit * (past.back().first - time);
    }
  }
  if (S.done) return;
  if (e->bound < S.cutoff() && e->model > e->bound + 0.03 * unit) {
    o.exact = 0.1;
    e->solve(o);
    S.raise_lower(e->bound);
  }
  // Rows cost time in every node: go on without the cuts if they have achieved nothing.
  if (e->bound < root.bound + 0.1 * S.opt.gap * scale) e = std::make_unique<Engine>(root), e->crew = &S.crew;
  e->remove_idle_rows(1);
  if (S.cutoff() < kInf && e->bound < S.cutoff() && e->fix_by_cost(S.cutoff())) {
    if (e->ensure_columns()) e->keep_fixings();
    else S.raise_lower(S.cutoff());
  }
  if (S.opt.verbose)
    std::printf("%8.3fs  cuts      lb %.8g  rounds %d  rows %zu\n", S.elapsed(), S.lower.load(), rounds, e->extra_rows().size());
  Node n;
  n.center = e->center, n.bound = S.lower;
  for (Choice& c : candidates(*e, fractional(*e), &n.path)) (c.units.empty() ? S.counts : S.probes).push_back(std::move(c));
  std::sort(S.probes.begin(), S.probes.end(), [](auto& a, auto& b) { return frac(a.value) > frac(b.value); });
  if (S.probes.size() > 64) S.probes.resize(64);
  S.open.push(std::move(n));
  e->alone();
  S.tree_engine = std::move(e);
  // The search starts once all threads are there. They may take as long again, unless it is the bound that matters.
  S.early.deadline = omp_get_wtime() + (S.bounding ? 0.2 : 1.0) * S.elapsed();
  S.tree_ready = true;
}

// What one of the threads does after the root relaxation. All of them have to call it.
void search(Shared& S, const Engine& root, int id, Heuristics& heur) {
  // Where the unit problems take most of the time, all threads work on one thing at a time.
  // So they do where the master LP is large and full of line limits: dives without the cuts come to nothing there.
  const bool priced = root.t_dp > 0.6 * root.t_master && root.dp_steps() > 3000000, large = S.priced && root.t_master > 0.3;
  if (priced || large) {
    if (id == 0) {
      if (priced) heur.round(root, kAtOnce, "dive", &S.crew);
      else heur.local(root, "local");
      if (!S.done) prepare_tree(S, root);
      if (!S.done && priced) heur.until(S.done), heur.round(*S.tree_engine, kRound[2], "dive", &S.crew);
      S.dived = true;
    } else {
      // Many similar units need no dive, and one of theirs takes long.
      if (priced && id == 1) heur.local(root, "local");
      S.crew.help(id, [&] { return S.dived.load(); });
    }
  } else if (id == 0) prepare_tree(S, root);
  else {
    if (id == 1) heur.round(root, kRound[0], "dive");
    else heur.local(root, "local");
    // The local search cannot handle line limits, nor do anything without an incumbent.
    while (!S.done && !S.tree_ready) {
      // Where the master LP is large, half of the threads are of more use to that.
      if (S.priced || S.incumbent.obj >= kInf || (id >= 4 && root.t_master > 0.05) || (id >= 5 && S.bounding)) S.crew.help(id, [&] { return S.done || S.tree_ready; });
      else heur.neighborhood(root, 100);
    }
  }
  // The trials contain barriers, so all threads have to take the same decision.
#pragma omp barrier
#pragma omp single
  S.go_on = !S.done;
  if (S.go_on) run_trials(S);
#pragma omp barrier
  heur.until(S.done);
  if (!S.done) worker(S, id, heur);
}

// No feasible schedule costs more than this.
double worst_cost(const Instance& I, bool network) {
  double sum = 0;
  for (int t = 0; t < I.T; ++t) sum += I.curtail_cost[t] * std::max(0.0, I.demand[t]);
  for (const Unit& g : I.units) {
    for (int t = 0; t < I.T; ++t) {
      double c = std::max(0.0, g.c0[t]);
      for (int k = 0; k < g.K; ++k) c += std::max(0.0, g.seg_mw[size_t(t) * g.K + k] * g.seg_cost[size_t(t) * g.K + k]);
      sum += c;
    }
    sum += (I.T / 2 + 1) * std::max(0.0, *std::max_element(g.su_cost.begin(), g.su_cost.end()));
  }
  if (!network) return sum;
  for (int t = 0; t < I.T; ++t) {
    double mw = 0, penalty = 0;  // no flow exceeds all generation plus all load times the largest factor
    for (const Unit& g : I.units) mw += g.pmin[t] + g.cap[t];
    for (int b = 0; b < I.nbus; ++b) mw += std::fabs(I.load[size_t(b) * I.T + t]);
    for (const Line& l : I.lines) penalty += l.penalty[t];
    sum += 3 * mw * penalty;
  }
  return sum;
}

int scouts(const Shared& S) { return S.I.lines.empty() ? std::min(3, S.opt.threads / 2) : 0; }

// Local searches of one thread while the root relaxation is being solved. Often its first rough solutions will do.
void scout(Shared& S, int id, std::unique_ptr<Heuristics>& heur) {
  if (id == 1) S.merit();
  int seen = id - 1;  // each begins with another one
  while (!S.rooted) {
    if (S.starts <= seen) {
      S.crew.help(id, [&] { return S.rooted || S.starts > seen; });
      continue;
    }
    std::shared_ptr<const Start> from;
    { std::lock_guard<std::mutex> l(S.mu); from = S.start, seen = S.starts; }
    if (!heur) heur = std::make_unique<Heuristics>(S, 1 + unsigned(id));
    heur->until(S.rooted);
    heur->local(*from, "scout");
    ++S.asking;
    S.crew.help(id, [&] { return S.rooted || S.starts > seen; });
    --S.asking;
  }
}

// Bound of the root relaxation with the line limits that matter, and what the search needs of it.
void solve_root(Shared& S, Engine& e) {
  const Instance& I = S.I;
  const int T = I.T, N = int(I.units.size());
  // The scouts take threads away from the unit problems. Where those are large, that does not pay.
  bool scouting = scouts(S) > 0;
  auto report = [&](bool hand_out) {
    S.raise_lower(e.bound);
    if (!scouting || !hand_out) return;
    auto start = std::make_shared<Start>();
    start->units = undecided(e, S.opt.gap * std::fabs(e.bound)), start->bound = e.bound;
    heaviest(e, start->u, start->x);
    std::lock_guard<std::mutex> l(S.mu);
    S.start = std::move(start), ++S.starts;
  };
  std::optional<Heuristics> simple;
  // One unit more or less than needed costs too much where there are few. The scouts do better then.
  int chances = N >= 200 || !scouting ? 2 : 0;
  double nearest = kInf;
  for (int round = 1; round <= 15 && !S.done && e.bound < kInf; ++round) {
    const double before = e.bound, small = S.opt.gap * std::fabs(before);
    e.warm_up(1);
    // The simplest solution gets good as fast as the prices do, or it never does.
    if (chances > 0 && round >= 3 && e.bound - before <= 4 * small) {
      S.raise_lower(e.bound);
      if (!simple) simple.emplace(S, 1);
      const double excess = simple->simple(e, "rounding") - e.bound;
      if (S.done) break;
      if (excess > std::min(0.6 * nearest, 10 * small)) --chances;
      nearest = std::min(nearest, excess);
    }
    if (round == 5 && e.dp_steps() > 1000000) scouting = false;
    if (round >= 5) report(round % 3 == 2 || S.asking > 0);
  }
  EngineOptions o;
  o.watch = [&] { report(S.asking > 0); };
  o.tol = o.primal_tol = 2e-6 * std::fabs(e.bound);
  S.worst = e.worst = worst_cost(I, false);
  if (e.bound < kInf) e.solve(o);
  if (e.bound > S.worst) { S.lower = kInf; return; }  // a unit without a schedule, or not enough reserve
  S.raise_lower(e.bound);
  if (S.done) return;
  if (!S.network) S.network = std::make_unique<Network>(I, e.crew);
  if (S.network->empty()) S.network.reset();
  else {
    e.network = S.network.get();
    S.worst = e.worst = worst_cost(I, true);
    int rows = 0;
    double last = -kInf;
    for (int round = 0; round < 200 && !S.done; ++round) {
      // This takes long for a few congested networks. Have a solution by then, whatever its flows cost.
      if (S.incumbent.obj >= kInf && S.elapsed() > 1) Heuristics(S, 1).local(e, "early");
      // Limits that have been idle for two rounds go. Most of them are close to parallel to others,
      // and they make the master degenerate.
      e.remove_idle_rows(2);
      const int n = add_violated_limits(e, 1e-3, 3);
      // Go on until the master has converged, or nearly so and at a crawl.
      const double small = S.opt.gap * std::fabs(e.bound);
      if (!n && (round == 0 || e.iterations < o.max_iter || (e.bound < last + 0.25 * small && e.model < e.bound + small && e.repair_cost() < small))) break;
      last = e.bound, rows += n;
      o.max_iter = std::min(30, 5 + 5 * round);  // first find the right rows, then the prices
      e.solve(o);
      S.raise_lower(e.bound);
      if (S.opt.verbose) std::printf("%8.3fs  limits    lb %.8g  model %.8g  repair %.1e  new %d  iterations %d\n", S.elapsed(), e.bound, e.model, e.repair_cost(), n, e.iterations);
    }
    if (rows) S.priced = std::make_unique<Instance>(e.congestion_priced());
    else if (S.opt.verbose) std::printf("%8.3fs  no line limit binds\n", S.elapsed());
  }
  if (S.done) return;
  if (S.opt.verbose) std::printf("%8.3fs  root      lb %.8g  iterations %d\n", S.elapsed(), e.bound, e.iterations);
  S.pool = make_pool(e, S.opt.gap * std::fabs(e.bound), 12);
  S.gain_sum.assign(size_t(N + 1) * T * 2, 0), S.gain_n.assign(size_t(N + 1) * T * 2, 0), S.guess.assign(size_t(N + 1) * T * 2, -1);
  S.active.assign(S.opt.threads, kInf);
  S.busy = S.opt.threads;
}

}  // namespace

SolverResult solve(const Instance& I, const SolverOptions& opt) {
  Shared S(I, opt);
  std::optional<Engine> e;
#pragma omp parallel num_threads(opt.threads)
  {
    const int id = omp_get_thread_num();
    std::unique_ptr<Heuristics> heur;
    auto prepare = [&] { heur = std::make_unique<Heuristics>(S, 1 + unsigned(id)); };
    if (id == 0) {
      e.emplace(I, &S.crew);
      e->aim_at(opt.gap), e->halt = &S.done;
      solve_root(S, *e);
      S.t_root = S.elapsed();
      e->alone();
      S.go_on = !S.done && S.lower < kInf;  // the threads have to agree on the way they take
      S.rooted = true;
    } else {
      if (id <= scouts(S)) scout(S, id, heur);
      S.crew.help(id, [&] { return S.rooted.flag.load(); });
    }
    if (S.go_on) {
      if (!heur) prepare();
      heur->until(S.early);
      search(S, *e, id, *heur);
    }
  }
  SolverResult r;
  r.best = S.best, r.bound = S.lower, r.gap = S.gap(), r.nodes = S.nodes, r.t_total = S.elapsed(), r.t_root = S.t_root;
  return r;
}

}  // namespace uc
