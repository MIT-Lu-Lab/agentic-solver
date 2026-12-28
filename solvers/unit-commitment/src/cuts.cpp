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

#include "cuts.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace uc {
namespace {

// Integer-rounding coefficient for  sum a_j z_j + y >= b  scaled by d, with f0 = frac(b/d).
inline double mir(double a, double d, double f0) {
  const double r = a / d, fl = std::floor(r + 1e-10), f = std::max(0.0, r - fl);
  return fl + std::min(1.0, f / f0);
}

// What a unit can be doing in a period: off, in its j-th period on after a start, in its j-th last one
// before a stop, or on otherwise. Its output is bounded differently in each of these states.
constexpr int kStates = 2 + 2 * kEdge;
constexpr int kOff = 0, kOn = 1;
inline int started(int j) { return 1 + j; }           // j = 1..kEdge
inline int stopping(int j) { return 1 + kEdge + j; }

// The master's convexified solution in one period.
struct Point {
  std::vector<double> x;                    // [N]
  std::vector<std::array<double, kStates>> z;  // [N] weight of every state
  std::vector<std::vector<double>> seg;     // [N][K]
  std::vector<std::pair<int, double>> cut;  // curtailment by bus (-1: anywhere)
  std::vector<double> overflow;             // [lines]
  double u(int g) const { return 1 - z[g][kOff]; }
};

// Base inequality of one period:  sum_g c_g p_g + sum_b k_b curtailment_b + sum_l o_l overflow_l >= rhs,  where
// p_g is the output, or the committed capacity of the units that offer reserve if `capacity`.
struct Base {
  std::vector<double> c;    // [N]
  double rhs = 0;
  double curtail = 1;       // k_b, unless it depends on the bus
  std::vector<double> bus;  // [nbus] or empty
  std::vector<std::pair<int, double>> overflow;  // coefficients of the overflow of lines
  bool capacity = false;
};

// Finds the divisors d for which the rounding of  sum_j a_j z_j + rest >= b  cuts off most, z being
// fractional now and `rest` nonnegative.
class Rounding {
 public:
  void clear() { terms_.clear(), steps_.clear(); }
  void add(double a, double z) {
    if (z <= 1e-9 || a == 0) return;
    terms_.push_back({a, z});
    if (z > 1e-6 && std::fabs(a) > 1e-3) steps_.push_back(std::fabs(a));
  }
  // Calls found(violation, d) for up to `most` of them that cut off at least `least`, in units of the row.
  template <class F>
  void search(double b, double rest, double least, int most, F&& found) {
    if (steps_.empty()) return;
    std::sort(steps_.begin(), steps_.end());
    steps_.erase(std::unique(steps_.begin(), steps_.end(), [](double v, double w) { return w - v < 1e-6 * w; }), steps_.end());
    best_.clear();
    for (double s : steps_) for (double f : {1.0, 0.5, 0.25}) best_.push_back({violation(s * f, b, rest), s * f});
    std::sort(best_.rbegin(), best_.rend());
    double last = -1;
    int n = 0;
    for (auto& [v, d] : best_) {
      if (n >= most || v < least) break;
      if (last > 0 && std::fabs(v - last) < 1e-9 * last) continue;
      last = v, ++n;
      found(v, d);
    }
  }

 private:
  std::vector<double> steps_;
  std::vector<std::pair<double, double>> terms_;  // (a, z)
  std::vector<std::pair<double, double>> best_;   // (violation, d)

  double violation(double d, double b, double rest) const {
    const double r = b / d, f0 = r - std::floor(r);
    if (f0 < 0.02 || f0 > 0.98) return -1;
    double lhs = rest / (d * f0);
    for (auto [a, z] : terms_) lhs += mir(a, d, f0) * z;
    return (std::ceil(r) - lhs) * d * f0;
  }
};

// The cuts found in a period, with the distance that each cuts off.
struct Found {
  std::vector<Row> rows;
  std::vector<double> score;
  void add(Row&& r, double violation) {
    double norm = 0;
    for (double a : r.alpha) norm += a * a;
    rows.push_back(std::move(r)), score.push_back(norm > 0 ? violation / std::sqrt(norm) : 0);
  }
};

class Separator {
 public:
  Separator(const Instance& I_, int t_, const Point& p_, const CutOptions& opt_) : I(I_), t(t_), p(p_), opt(opt_), N(int(I_.units.size())), size_(N), extra_(N), beta_(N), base_(N), m_(N) {}

  void run(const Base& B, Found& out) {
    separate(B, 0.5, out);
    if (!B.capacity) separate(B, -1, out);
  }

 private:
  // Attributes a segment to the states of a unit if it is used by more than `share`, else to the
  // continuous part. A negative share gives a cut in the commitment alone.
  void separate(const Base& B, double share, Found& out) {
    double rest = 0, activity = 0, b = B.rhs;        // rest: continuous part of the left-hand side
    for (auto [l, c] : B.overflow) rest += c * p.overflow[size_t(l)];
    for (auto [i, v] : p.cut) rest += v * (B.bus.empty() || i < 0 ? B.curtail : std::max(0.0, B.bus[size_t(i)]));
    for (int g = 0; g < N; ++g) rest += relax(g, B, share), activity += std::fabs(B.c[g]) * (I.units[g].pmin[t] * p.u(g) + p.x[g]);
    // Every unit is in exactly one state. Substitute the likeliest one, and round the others.
    rounding_.clear();
    for (int g = 0; g < N; ++g) {
      const auto& z = p.z[g];
      const int i = base_[g] = int(std::max_element(z.begin(), z.end()) - z.begin());
      b -= size_[g][i];
      for (int k = 0; k < kStates; ++k) if (k != i) rounding_.add(size_[g][k] - size_[g][i], z[k]);
    }
    rounding_.search(b, rest, opt.min_violation * std::max(1.0, activity), opt.per_period, [&](double v, double d) { out.add(cut(B, b, d), v); });
  }

  const Instance& I;
  const int t;
  const Point& p;
  const CutOptions& opt;
  const int N;
  // c_g p_g <= size_g[state] + (extra_g u_g + beta_g * output above the first m_g segments), where
  // the part in brackets is nonnegative.
  std::vector<std::array<double, kStates>> size_;
  std::vector<double> extra_, beta_;
  std::vector<int> base_;
  std::vector<short> m_;
  Rounding rounding_;

  // Returns the value of the part in brackets.
  double relax(int g, const Base& B, double share) {
    const Unit& w = I.units[g];
    const double c = B.c[g], pmin = w.pmin[t], cap = w.cap[t];
    auto& size = size_[g];
    size.fill(c * pmin), size[kOff] = 0;
    extra_[g] = beta_[g] = 0, m_[g] = 0;
    if (c == 0) return 0;
    const bool with_reserve = B.capacity && w.reserve;
    if (c < 0) {
      if (with_reserve || p.x[g] <= 0.5 * cap * p.u(g)) return 0;
      for (int s = 1; s < kStates; ++s) size[s] += c * cap;
      extra_[g] = -c * cap, beta_[g] = c;
      return -c * std::max(0.0, cap * p.u(g) - p.x[g]);
    }
    std::array<double, kStates> limit;  // largest output above minimum
    limit.fill(cap);
    for (int j = 1; j <= w.edge_up && t - j + 1 >= 0; ++j) limit[started(j)] = w.start_limit(t, j);
    for (int j = 1; j <= w.edge_down && t + j < I.T; ++j) limit[stopping(j)] = w.stop_limit(t, j, with_reserve);
    double y = 0, full = cap;  // output up to `full` is attributed to the states
    if (!with_reserve) {
      beta_[g] = c, full = 0;
      while (m_[g] < w.K) {
        const double width = w.seg_mw[size_t(t) * w.K + m_[g]];
        double room = 0;
        for (int s = 1; s < kStates; ++s) room += p.z[g][s] * std::clamp(limit[s] - full, 0.0, width);
        if (p.seg[g][m_[g]] <= share * room) break;
        full += width, ++m_[g];
      }
      for (int k = m_[g]; k < w.K; ++k) y += c * p.seg[g][k];
    }
    for (int s = 1; s < kStates; ++s) size[s] += c * std::min(full, limit[s]);
    return y;
  }

  Row cut(const Base& B, double b, double d) const {
    const double r = b / d, f0 = r - std::floor(r), sc = d * f0;
    Row row;
    row.t = t, row.m = m_, row.beta = beta_, row.overflow = B.overflow;
    row.alpha.resize(N);
    double rhs = std::ceil(r);
    for (int g = 0; g < N; ++g) {
      const Unit& w = I.units[g];
      const auto& size = size_[g];
      auto round = [&](int s) { return mir(size[s] - size[base_[g]], d, f0); };
      const double off = round(kOff), on = round(kOn);
      rhs -= off;
      row.alpha[g] = (on - off) * sc + extra_[g];
      if (w.edge_up + w.edge_down == 0) continue;
      if (row.start.empty()) row.start.assign(size_t(N) * kEdge, 0.0), row.stop = row.start;
      for (int j = 1; j <= w.edge_up; ++j) row.start[size_t(g) * kEdge + j - 1] = (round(started(j)) - on) * sc;
      for (int j = 1; j <= w.edge_down; ++j) row.stop[size_t(g) * kEdge + j - 1] = (round(stopping(j)) - on) * sc;
    }
    row.rhs = rhs * sc;
    row.curtail = B.curtail, row.bus_max = B.bus.empty() ? std::fabs(B.curtail) : 0;
    if (!B.bus.empty()) {
      row.bus = B.bus;
      for (double& v : row.bus) v = std::max(v, 0.0), row.bus_max = std::max(row.bus_max, v);
    }
    return row;
  }
};

// The terms of a row that holds already, by state and cost segment:
// sum_g (state_g[s] + sum_k seg_gk * output in segment k) + sum_b k_b curtailment_b + sum_l o_l overflow_l >= rhs.
struct Terms {
  std::vector<std::array<double, kStates>> state;  // [N]
  std::vector<double> seg;                         // [N*K]
  double rhs = 0;
  double curtail = 0;                              // k_b, unless it depends on the bus
  std::vector<double> bus;                         // [nbus] or empty
  std::vector<std::pair<int, double>> overflow;

  void add(double f, const Terms& a) {
    for (size_t g = 0; g < state.size(); ++g) for (int s = 0; s < kStates; ++s) state[g][s] += f * a.state[g][s];
    for (size_t i = 0; i < seg.size(); ++i) if (seg[i] += f * a.seg[i]; std::fabs(seg[i]) < 1e-9) seg[i] = 0;
    if (bus.empty() && !a.bus.empty()) bus.assign(a.bus.size(), curtail);
    for (size_t b = 0; b < bus.size(); ++b) bus[b] += f * (a.bus.empty() ? a.curtail : a.bus[b]);
    rhs += f * a.rhs, curtail += f * a.curtail;
    for (auto [l, c] : a.overflow) {
      auto it = std::find_if(overflow.begin(), overflow.end(), [l = l](auto& o) { return o.first == l; });
      if (it == overflow.end()) overflow.push_back({l, f * c});
      else it->second += f * c;
    }
  }
};

// Rounds combinations of rows in which outputs drop out that are free to move, because these make up
// the continuous part, which weakens a cut.
class Combiner {
 public:
  Combiner(const Instance& I_, int t_, const Point& p_, const CutOptions& opt_) : I(I_), t(t_), p(p_), opt(opt_), N(int(I_.units.size())), limit_(N), size_(N), extra_(N), base_(N) {
    for (const Unit& w : I.units) K = std::max(K, w.K);
    rest_.resize(size_t(N) * K);
    for (int g = 0; g < N; ++g) {
      const Unit& w = I.units[g];
      limit_[g].fill(w.cap[t]);
      for (int j = 1; j <= w.edge_up && t - j + 1 >= 0; ++j) limit_[g][started(j)] = w.start_limit(t, j);
      for (int j = 1; j <= w.edge_down && t + j < I.T; ++j) limit_[g][stopping(j)] = w.stop_limit(t, j, false);
    }
    balance_.state.resize(N), balance_.seg.assign(size_t(N) * K, 1), balance_.rhs = I.demand[t], balance_.curtail = 1;
    for (int g = 0; g < N; ++g) balance_.state[g].fill(I.units[g].pmin[t]), balance_.state[g][kOff] = 0;
    for (int g = 0; g < N; ++g)
      for (int k = 0; k < I.units[g].K; ++k) {
        const double width = I.units[g].seg_mw[size_t(t) * I.units[g].K + k] * p.u(g), used = p.seg[g][k], room = std::min(used, width - used);
        if (room > 1e-3 * std::max(1.0, width)) free_.push_back({room, size_t(g) * K + k});
      }
    std::sort(free_.rbegin(), free_.rend());
    if (free_.size() > 6) free_.resize(6);
  }

  Terms terms(const Row& r) const {
    Terms a;
    a.state.resize(N), a.seg.assign(size_t(N) * K, 0.0), a.rhs = r.rhs, a.curtail = r.curtail, a.bus = r.bus, a.overflow = r.overflow;
    for (int g = 0; g < N; ++g) {
      const Unit& w = I.units[g];
      a.state[g].fill(r.alpha[g]), a.state[g][kOff] = 0;
      if (!r.start.empty()) {
        for (int j = 1; j <= w.edge_up; ++j) a.state[g][started(j)] += r.start[size_t(g) * kEdge + j - 1];
        for (int j = 1; j <= w.edge_down; ++j) a.state[g][stopping(j)] += r.stop[size_t(g) * kEdge + j - 1];
      }
      for (int k = 0; k < w.K; ++k) a.seg[size_t(g) * K + k] = !r.seg.empty() ? r.seg[size_t(g) * r.width + k] : r.m.empty() || k >= r.m[g] ? r.beta[g] : 0;
    }
    return a;
  }
  // `row` alone, and with the multiples of the balance that take out one of the free outputs.
  void run(const Terms& row, Found& out) {
    std::vector<double> tried;
    auto with = [&](double f) {
      if (std::any_of(tried.begin(), tried.end(), [&](double v) { return std::fabs(v - f) < 1e-3; })) return;
      tried.push_back(f);
      Terms a = row;
      if (f != 0) a.add(f, balance_);
      separate(a, out);
    };
    with(0);
    for (auto& [room, i] : free_) with(-row.seg[i]);
  }

 private:
  const Instance& I;
  const int t;
  const Point& p;
  const CutOptions& opt;
  const int N;
  int K = 0;
  Terms balance_;
  std::vector<std::pair<double, size_t>> free_;        // (room to move, segment), sorted
  std::vector<std::array<double, kStates>> limit_;     // largest output above minimum
  // The row is at most  size_g[state] + extra_g u_g + sum_k rest_gk * output in segment k, where the
  // last two together are nonnegative.
  std::vector<std::array<double, kStates>> size_;
  std::vector<double> extra_, rest_;
  std::vector<int> base_;
  Rounding rounding_;

  void separate(Terms& a, Found& out) {
    double rest = 0, activity = 0;
    for (auto& [l, c] : a.overflow) c = std::max(c, 0.0), rest += c * p.overflow[size_t(l)];
    a.curtail = std::max(a.curtail, 0.0);
    for (double& c : a.bus) c = std::max(c, 0.0);
    for (auto [b, v] : p.cut) {
      // Where most of the load of a bus is curtailed, all of it is taken to be, as a constant.
      if (const double load = b < 0 ? kInf : I.load[size_t(b) * I.T + t]; v > 0.5 * load) {
        if (a.bus.empty()) a.bus.assign(I.nbus, a.curtail);
        a.rhs -= a.bus[b] * load, a.bus[b] = 0;
      }
      rest += v * (b < 0 || a.bus.empty() ? a.curtail : a.bus[b]);
    }
    double b = a.rhs;
    std::fill(rest_.begin(), rest_.end(), 0.0);
    rounding_.clear();
    std::vector<std::pair<double, double>> take;       // (coefficient, width) of segments that go with the states
    for (int g = 0; g < N; ++g) {
      const Unit& w = I.units[g];
      const auto& z = p.z[g];
      auto& size = size_[g] = a.state[g];
      const double on = p.u(g);
      extra_[g] = 0;
      take.clear();
      for (int k = 0; k < w.K; ++k) {
        const size_t i = size_t(g) * K + k;
        const double c = a.seg[i], width = w.seg_mw[size_t(t) * w.K + k], used = p.seg[g][k];
        activity += std::fabs(c) * used;
        if (c == 0 || width <= 0) continue;
        if (c > 0 && used > 0.5 * width * on) take.push_back({c, width});
        else if (c > 0) rest_[i] = c, rest += c * used;
        else if (used > 0.5 * width * on) {            // what it leaves unused counts
          for (int s = 1; s < kStates; ++s) size[s] += c * width;
          extra_[g] -= c * width, rest_[i] = c, rest -= c * std::max(0.0, width * on - used);
        }
      }
      std::sort(take.rbegin(), take.rend());
      if (!take.empty())
        for (int s = 1; s < kStates; ++s) {
          double room = limit_[g][s];
          for (auto [c, width] : take) size[s] += c * std::min(room, width), room = std::max(0.0, room - width);
        }
      const int i = base_[g] = int(std::max_element(z.begin(), z.end()) - z.begin());
      b -= size[i];
      for (int s = 0; s < kStates; ++s) {
        activity += std::fabs(a.state[g][s]) * z[s];
        if (const double d = size[s] - size[i]; s != i && std::fabs(d) > 1e-9) rounding_.add(d, z[s]);
      }
    }
    rounding_.search(b, rest, opt.min_violation * std::max(1.0, activity), opt.per_period, [&](double v, double d) { out.add(cut(a, b, d), v); });
  }

  Row cut(const Terms& a, double b, double d) const {
    const double r = b / d, f0 = r - std::floor(r), sc = d * f0;
    Row row;
    row.t = t, row.seg = rest_, row.width = K, row.overflow = a.overflow;
    row.alpha.resize(N), row.beta.assign(N, 0.0), row.start.assign(size_t(N) * kEdge, 0.0), row.stop = row.start;
    double rhs = std::ceil(r);
    for (int g = 0; g < N; ++g) {
      const Unit& w = I.units[g];
      auto round = [&](int s) { return mir(size_[g][s] - size_[g][base_[g]], d, f0); };
      const double off = round(kOff), on = round(kOn);
      rhs -= off;
      row.alpha[g] = (on - off) * sc + extra_[g];
      for (int j = 1; j <= w.edge_up; ++j) row.start[size_t(g) * kEdge + j - 1] = (round(started(j)) - on) * sc;
      for (int j = 1; j <= w.edge_down; ++j) row.stop[size_t(g) * kEdge + j - 1] = (round(stopping(j)) - on) * sc;
    }
    row.rhs = rhs * sc, row.curtail = a.curtail, row.bus = a.bus, row.bus_max = a.curtail;
    if (!a.bus.empty()) row.bus_max = *std::max_element(a.bus.begin(), a.bus.end());
    return row;
  }
};

// Keeps the deepest cuts of a period, leaving out those nearly parallel to a deeper one.
void select(Found& found, const CutOptions& opt) {
  auto& [rows, score] = found;
  std::vector<int> order(rows.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
  std::vector<Row> kept;
  for (int i : order) {
    if (int(kept.size()) >= opt.per_round) break;
    auto dot = [](const Row& a, const Row& b) { return std::inner_product(a.alpha.begin(), a.alpha.end(), b.alpha.begin(), 0.0); };
    const double own = dot(rows[i], rows[i]);
    if (std::any_of(kept.begin(), kept.end(), [&](const Row& k) { return dot(rows[i], k) > opt.max_parallel * std::sqrt(own * dot(k, k)); })) continue;
    kept.push_back(std::move(rows[i]));
  }
  rows.swap(kept);
}

}  // namespace

std::vector<Row> find_cuts(const Engine& e, const CutOptions& opt) {
  const Instance& I = e.I;
  const int T = e.T, N = e.N;
  std::vector<double> curtailed, overflow;
  if (e.network) curtailed = e.bus_curtailments(false), overflow = e.overflow();
  std::vector<Found> found(T);
  share(e.crew, T, 1, [&](int t, int) {
    if (e.halted()) return;
    Point p;
    std::vector<int> count(N);
    p.z.resize(N), p.x.assign(N, 0), p.seg.resize(N);
    for (int g = 0; g < N; ++g) {
      const Unit& w = I.units[g];
      p.seg[g].assign(w.K, 0.0), p.z[g].fill(0);
      for (auto& c : e.cols[g]) {
        if (c.theta <= 0 || !c.s->u[t]) continue;
        int s = kOn;
        for (int j = 1; j <= w.edge_up && t - j + 1 >= 0 && s == kOn; ++j) if (t == j - 1 ? !w.init_on() : !c.s->u[t - j]) s = started(j);
        for (int j = 1; j <= w.edge_down && t + j < T && s == kOn; ++j) if (!c.s->u[t + j]) s = stopping(j);
        p.z[g][s] += c.theta, p.x[g] += c.theta * c.s->x[t];
        double r = c.s->x[t];
        for (int k = 0; k < w.K; ++k) {
          const double v = c.s->seg.empty() ? std::min(r, w.seg_mw[size_t(t) * w.K + k]) : c.s->seg[size_t(t) * w.K + k];
          p.seg[g][k] += c.theta * v, r -= v;
        }
      }
    }
    // Identical units share their mean values, which are an equally good solution of the master, and
    // so get the same coefficients in every cut.
    for (int g = 0; g < N; ++g) {
      const int h = I.twin[g];
      if (h == g) { count[g] = 1; continue; }
      ++count[h], p.x[h] += p.x[g];
      for (int s = 0; s < kStates; ++s) p.z[h][s] += p.z[g][s];
      for (size_t k = 0; k < p.seg[g].size(); ++k) p.seg[h][k] += p.seg[g][k];
    }
    for (int g = 0; g < N; ++g) {
      if (const int h = I.twin[g]; h != g) { p.z[g] = p.z[h], p.x[g] = p.x[h], p.seg[g] = p.seg[h]; continue; }
      p.x[g] /= count[g];
      double on = 0;
      for (int s = 1; s < kStates; ++s) on += p.z[g][s] /= count[g];
      p.z[g][kOff] = on > 1 - 1e-7 ? 0 : 1 - on;
      for (double& v : p.seg[g]) v /= count[g];
    }
    if (const int a = e.curtail_aux(t); a >= 0 && e.aux_val[a] > 0) p.cut.push_back({-1, e.aux_val[a]});
    if (!curtailed.empty()) for (int b = 0; b < I.nbus; ++b) if (const double v = curtailed[size_t(b) * T + t]; v > 0) p.cut.push_back({b, v});

    if (!overflow.empty()) for (size_t l = 0; l < I.lines.size(); ++l) p.overflow.push_back(overflow[l * T + t]);

    Separator sep(I, t, p, opt);
    // Where most of the load of a bus is curtailed, all of it is taken to be, as a constant.
    auto separate = [&](Base& B) {
      if (e.halted()) return;
      for (auto [b, v] : p.cut) {
        const double load = b < 0 ? 0 : I.load[size_t(b) * T + t];
        if (v <= 0.5 * load || b < 0) continue;
        if (B.bus.empty()) B.bus.assign(I.nbus, B.curtail);
        if (B.bus[b] > 0) B.rhs -= B.bus[b] * load, B.bus[b] = 0;
      }
      sep.run(B, found[t]);
    };
    // The cuts of this period that count most, once more, with multiples of the balance.
    auto add_combinations = [&] {
      std::vector<std::pair<double, const Row*>> active;
      for (size_t i = 0; i < e.extra_rows().size(); ++i)
        if (const Row& r = *e.extra_rows()[i]; r.t == t && r.sign == 0 && r.capped < 0 && !r.decision && e.center[2 * T + i] > 0) active.push_back({e.center[2 * T + i], &r});
      if (active.empty()) return;
      std::sort(active.begin(), active.end(), [](auto& a, auto& b) { return a.first > b.first; });
      if (active.size() > 8) active.resize(8);
      Combiner c(I, t, p, opt);
      for (auto& [v, r] : active) if (!e.halted()) c.run(c.terms(*r), found[t]);
    };
    Base B;
    B.c.assign(N, 1), B.rhs = I.demand[t];
    if (I.reserve[t] > 0) {
      Base C = B;
      C.rhs += I.reserve[t], C.capacity = true;
      separate(C);
    }
    separate(B);
    {
      Base C;                                        // no more power than the load can take
      C.c.assign(N, -1), C.rhs = -I.demand[t], C.curtail = 0;
      separate(C);
    }
    if (!e.network) return add_combinations(), select(found[t], opt);
    // Congested lines. Adding a multiple of the power balance moves the reference of the shift
    // factors, so that the units on one side of the line drop out.
    for (size_t i = 0; i < e.extra_rows().size(); ++i) {
      const Row& r = *e.extra_rows()[i];
      if (r.t != t || r.sign == 0 || e.center[2 * T + i] <= 0) continue;
      double lo = kInf, hi = -kInf, far = 0, most = -1;
      std::vector<std::pair<double, double>> v;
      for (int g = 0; g < N; ++g) {
        const double size = I.units[g].pmin[t] + I.units[g].cap[t];
        if (size > 0) lo = std::min(lo, r.beta[g]), hi = std::max(hi, r.beta[g]), v.push_back({r.beta[g], size});
      }
      std::sort(v.begin(), v.end());
      double sum = 0;  // the factor shared, within a hundredth, by the largest capacity
      for (size_t a = 0, z = 0; z < v.size(); ++z) {
        sum += v[z].second;
        while (v[a].first < v[z].first - 0.01) sum -= v[a++].second;
        if (sum > most) most = sum, far = v[(a + z) / 2].first;
      }
      double tried[4] = {kInf, kInf, kInf, kInf};
      int n = 0;
      for (double shift : {0.0, -far, -lo, -hi}) {
        if (std::any_of(tried, tried + n, [&](double s) { return std::fabs(s - shift) < 1e-3; })) continue;
        tried[n++] = shift;
        Base L;
        L.c = r.beta, L.bus = r.bus, L.rhs = r.rhs + shift * I.demand[t], L.overflow = r.overflow;
        for (double& c : L.c) c += shift;
        for (double& c : L.bus) c += shift;
        separate(L);
      }
    }
    {
      // Combinations of two congested lines and the balance in which two outputs (or curtailments)
      // drop out that are free to move, one of them if there is a single line.
      std::vector<const Row*> tight;
      for (size_t i = 0; i < e.extra_rows().size(); ++i) if (const Row& r = *e.extra_rows()[i]; r.t == t && r.sign != 0 && e.center[2 * T + i] > 0) tight.push_back(&r);
      struct Free { double room; int bus; };
      std::vector<Free> free;
      for (int g = 0; g < N; ++g) {
        const double cap = I.units[g].cap[t] * p.u(g), room = std::min(p.x[g], cap - p.x[g]);
        if (room > 0.02 * cap && room > 1e-3) free.push_back({room, I.units[g].bus});
      }
      for (auto [b, v] : p.cut) if (b >= 0) if (const double room = std::min(v, I.load[size_t(b) * T + t] - v); room > 1e-3) free.push_back({room, b});
      std::sort(free.begin(), free.end(), [](auto& a, auto& b) { return a.room > b.room; });
      if (free.size() > 6) free.resize(6);
      auto combine = [&](const Row& r, const Row* q, double w, double shift) {
        Base L;
        L.c = r.beta, L.bus = r.bus, L.rhs = r.rhs + shift * I.demand[t], L.overflow = r.overflow;
        for (double& c : L.c) c += shift;
        for (double& c : L.bus) c += shift;
        if (q) {
          for (int g = 0; g < N; ++g) L.c[g] += w * q->beta[g];
          for (int b = 0; b < I.nbus; ++b) L.bus[b] += w * q->bus[b];
          L.rhs += w * q->rhs;
          for (auto [l, c] : q->overflow) L.overflow.push_back({l, w * c});
        }
        for (double& c : L.c) if (std::fabs(c) < 1e-9) c = 0;
        for (double& c : L.bus) if (std::fabs(c) < 1e-9) c = 0;
        separate(L);
      };
      for (const Row* r : tight)
        for (size_t a = 0; a < free.size(); ++a) {
          const double fa = r->bus[free[a].bus];
          combine(*r, nullptr, 0, -fa);
          for (const Row* q : tight) {
            if (q == r) continue;
            for (size_t b = 0; b < a; ++b) {
              const double qa = q->bus[free[a].bus], fb = r->bus[free[b].bus], qb = q->bus[free[b].bus];
              if (std::fabs(qa - qb) < 1e-3) continue;
              const double w = -(fa - fb) / (qa - qb);
              if (w > 0.03 && w < 30) combine(*r, q, w, -fa - w * qa);
            }
          }
        }
    }
    add_combinations();
    select(found[t], opt);
  });
  std::vector<Row> all;
  for (auto& f : found) std::move(f.rows.begin(), f.rows.end(), std::back_inserter(all));
  return all;
}

int add_cuts(Engine& e, const CutOptions& opt) {
  auto cuts = find_cuts(e, opt);
  for (Row& r : cuts) e.add_row(std::move(r));
  return int(cuts.size());
}

}  // namespace uc
