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

#include "engine.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "dense.hpp"

namespace uc {

Engine::Engine(const Instance& I_, Crew* c) : I(I_), T(I_.T), N(int(I_.units.size())), crew(c) {
  cols.resize(N);
  A_.resize(N);
  dp_.resize(1);
  fresh_.resize(N);
  val_.resize(N), act_.resize(N);
  split_.assign(size_t(N) * T, 1.0);
  rows_at_.resize(T);
  stride_ = 2 * T;
  rhs_.assign(2 * T, 0);
  lo_.assign(2 * T, -kInf);
  hi_.assign(2 * T, kInf);
  inv_rho_.assign(2 * T, 0);
  center.assign(2 * T, 0);
  for (int t = 0; t < T; ++t) {
    rhs_[t] = I.demand[t];
    rhs_[T + t] = I.reserve[t];
    lo_[T + t] = 0;
    if (I.reserve[t] <= 0) hi_[T + t] = 0;
    curtail_aux_.push_back(I.demand[t] > 0 ? add_aux({I.curtail_cost[t], I.demand[t], {{t, 1.0}}}) : -1);
  }
  bus_aux_.resize(T);
  size_.assign(T, 1);
  for (int t = 0; t < T; ++t) size_[t] += std::fabs(I.demand[t]);
  for (const Unit& u : I.units) for (int t = 0; t < T; ++t) size_[t] += u.pmin[t] + u.cap[t];
  init_prices();
  fix.resize(size_t(N) * T);
  reset_fixings();
}

void Engine::reset_fixings() {
  if (base_fix_.empty()) for (auto& g : I.units) base_fix_.insert(base_fix_.end(), g.fixed.begin(), g.fixed.end());
  fix = base_fix_;
  apply_fixings();
}

void Engine::keep_fixings() {
  base_fix_ = fix;
  const size_t n = size_t(nrow());
  for (int g = 0; g < N; ++g) {
    std::vector<int> map(cols[g].size(), -1);
    size_t m = 0;
    for (size_t k = 0; k < map.size(); ++k) {
      if (cols[g][k].banned && !lp_.is_basic(g, int(k))) continue;
      if (m != k) cols[g][m] = std::move(cols[g][k]), std::copy_n(entries(g, k), n, entries(g, m));
      map[k] = int(m++);
    }
    if (m == map.size()) continue;
    cols[g].resize(m), A_[g].resize(m * stride_);
    lp_.columns_moved(g, map);
  }
}

void Engine::apply_fixings() {
  center_valid_ = false;
  share(crew, N, 64, [&](int g, int) {
    const signed char* f = fix.data() + size_t(g) * T;
    double kept = 0;
    for (auto& c : cols[g]) {
      c.banned = false;
      for (int t = 0; t < T && !c.banned; ++t) c.banned = f[t] >= 0 && f[t] != c.s->u[t];
      if (c.banned) c.theta = 0;
      kept += c.theta;
    }
    if (kept > 0) {
      for (auto& c : cols[g]) c.theta /= kept;
    } else {
      for (auto& c : cols[g]) if (!c.banned) { c.theta = 1; break; }
    }
  });
}

double Engine::activity(int g, int row, const Column& c) const {
  const Row& w = *rows_[row];
  if (!c.s->u[w.t]) return 0;
  const Unit& u = I.units[g];
  double alpha = w.alpha[g];
  if (!w.start.empty()) {
    for (int j = 1; j <= u.edge_up && w.t - j + 1 >= 0; ++j)
      if (const int a = w.t - j; a < 0 ? !u.init_on() : !c.s->u[a]) { alpha += w.start[size_t(g) * kEdge + j - 1]; break; }
    for (int j = 1; j <= u.edge_down && w.t + j < T; ++j)
      if (!c.s->u[w.t + j]) { alpha += w.stop[size_t(g) * kEdge + j - 1]; break; }
  }
  if (!w.seg.empty()) {
    const double* b = w.seg.data() + size_t(g) * w.width;
    double left = c.s->x[w.t];
    for (int j = 0; j < u.K; ++j) {
      const size_t i = size_t(w.t) * u.K + j;
      const double v = c.s->seg.empty() ? std::min(left, u.seg_mw[i]) : c.s->seg[i];
      alpha += b[j] * v, left -= v;
    }
    return alpha;
  }
  if (!c.s->seg.empty()) {
    double y = 0;
    for (int j = w.m.empty() ? 0 : w.m[g]; j < u.K; ++j) y += c.s->seg[size_t(w.t) * u.K + j];
    return alpha + w.beta[g] * y;
  }
  double skip = 0;
  if (!w.m.empty())
    for (int j = 0; j < w.m[g]; ++j) skip += u.seg_mw[size_t(w.t) * u.K + j];
  return alpha + w.beta[g] * std::max(0.0, c.s->x[w.t] - skip);
}

double Engine::reduced_cost(int g, const Column& c) const {
  const Unit& u = I.units[g];
  double v = c.cost;
  for (int t = 0; t < T; ++t)
    if (c.s->u[t]) v -= center[t] * (u.pmin[t] + c.s->x[t]) + center[T + t] * (c.s->q[t] - c.s->x[t]);
  for (size_t i = 0; i < rows_.size(); ++i)
    if (center[2 * T + i] != 0) v -= center[2 * T + i] * activity(g, int(i), c);
  return v;
}

int Engine::add_row(std::shared_ptr<const Row> row) {
  const Row& r = *row;
  const int id = nrow();
  center_valid_ = false;
  rhs_.push_back(r.rhs), lo_.push_back(r.lo), hi_.push_back(r.hi);
  center.push_back(std::clamp(0.0, r.lo, r.hi));
  rows_at_[r.t].push_back(id);
  // Same price sensitivity as the balance row, corrected for the scale of the coefficients.
  double sum = 0, squares = 0;
  for (int g = 0; g < N; ++g) {
    double p = I.units[g].pmin[r.t] + I.units[g].cap[r.t], a = std::fabs(r.alpha[g]) + std::fabs(r.beta[g]) * I.units[g].cap[r.t];
    if (!r.seg.empty()) for (int k = 0; k < I.units[g].K; ++k) a += std::fabs(r.seg[size_t(g) * r.width + k]) * I.units[g].seg_mw[size_t(r.t) * I.units[g].K + k];
    if (p > 0) sum += a, squares += a * a / p;
  }
  double scale = squares > 0 ? sum / squares : 1;
  // A line can be out of reach for all units, or almost. Then curtailment is what counts.
  if (r.sign != 0) scale = std::min(scale, 1e3 / r.bus_max);
  inv_rho_.push_back(inv_rho_[r.t] * scale * scale);
  row_mw_.push_back(scale);
  auto extend = [&](int aux, double c) { if (aux >= 0 && c != 0) aux_[aux].coef.push_back({id, c}), lp_.rows_changed(); };
  extend(curtail_aux_[r.t], r.curtail);
  for (size_t b = 0; b < bus_aux_[r.t].size(); ++b) extend(bus_aux_[r.t][b], r.curtailed_at(int(b)));
  for (auto [l, c] : r.overflow) for (size_t j = 0; j < aux_.size(); ++j) if (aux_[j].line == l && aux_[j].t == r.t) extend(int(j), c);
  rows_.push_back(std::move(row));
  row_idle_.push_back(0), row_keep_.push_back(r.keep);
  if (id == stride_) {
    const int wider = (id + id / 4 + 8) / 8 * 8;
    share(crew, N, 32, [&](int g, int) {
      const size_t K = cols[g].size();
      std::vector<double> B(K * wider);
      for (size_t k = 0; k < K; ++k) std::copy_n(entries(g, k), id, B.begin() + long(k * wider));
      A_[g].swap(B);
    });
    stride_ = wider;
  }
  share(crew, N, 64, [&](int g, int) {
    for (size_t k = 0; k < cols[g].size(); ++k) entries(g, k)[id] = activity(g, id - 2 * T, cols[g][k]);
  });
  lp_.row_added(lp_view());
  return id;
}

int Engine::remove_idle_rows(int age, std::vector<int>* map) {
  const int base = 2 * T, n = nrow();
  std::vector<int> to(n, -1);
  int k = base;
  const double level = mean_price();
  for (int i = 0; i < base; ++i) to[i] = i;
  for (int i = base; i < n; ++i) {
    int& idle = row_idle_[i - base];
    // The center approaches a multiplier of zero in steps; a tiny one counts as zero.
    idle = std::fabs(center[i]) > 1e-3 * level * row_mw_[i - base] ? 0 : idle + 1;
    const Row& r = *rows_[i - base];
    if (idle < age || row_keep_[i - base] || !lp_.can_drop_row(i)) to[i] = k++;
    else {
      center_valid_ &= center[i] == 0;
      if (r.sign != 0) dropped_.push_back({r.t, r.line, r.outage, r.sign});
    }
  }
  if (map) *map = to;
  if (k == n) return 0;
  for (int i = base; i < n; ++i) {
    const int j = to[i];
    if (j < 0 || j == i) continue;
    rhs_[j] = rhs_[i], lo_[j] = lo_[i], hi_[j] = hi_[i], inv_rho_[j] = inv_rho_[i], center[j] = center[i];
    if (i < int(width_.size())) width_[j] = width_[i];
    rows_[j - base] = std::move(rows_[i - base]), row_idle_[j - base] = row_idle_[i - base];
    row_keep_[j - base] = row_keep_[i - base], row_mw_[j - base] = row_mw_[i - base];
  }
  rhs_.resize(k), lo_.resize(k), hi_.resize(k), inv_rho_.resize(k), center.resize(k);
  if (int(width_.size()) > k) width_.resize(k);
  rows_.resize(k - base), row_idle_.resize(k - base), row_keep_.resize(k - base), row_mw_.resize(k - base);
  for (auto& v : rows_at_) v.clear();
  for (int i = base; i < k; ++i) rows_at_[rows_[i - base]->t].push_back(i);
  for (auto& a : aux_) {
    size_t w = 0;
    for (auto& [r, c] : a.coef) if (to[r] >= 0) a.coef[w++] = {to[r], c};
    a.coef.resize(w);
  }
  for (int g = 0; g < N; ++g) {
    for (size_t c = 0; c < cols[g].size(); ++c) {
      double* a = entries(g, c);
      for (int i = base; i < n; ++i) if (to[i] >= 0) a[to[i]] = a[i];
    }
  }
  lp_.rows_removed(to);
  return n - k;
}

int Engine::add_aux(Aux a) {
  aux_.push_back(std::move(a));
  aux_val.push_back(0);
  return int(aux_.size()) - 1;
}

void Engine::init_prices() {
  // Merit order on average full-load cost gives starting prices and the slope of the supply curve.
  const auto cost = std::make_unique_for_overwrite<double[]>(size_t(N) * T), mw = std::make_unique_for_overwrite<double[]>(size_t(N) * T);
  std::vector<char> own(T, 0);                       // the units differ from those of the period before
  own[0] = 1;
  share(crew, N, 64, [&](int g, int) {
    const Unit& u = I.units[g];
    double *c = cost.get() + size_t(g) * T, *p = mw.get() + size_t(g) * T;
    for (int t = 0; t < T; ++t) {
      double full = u.c0[t];
      for (int k = 0; k < u.K; ++k) full += u.seg_mw[size_t(t) * u.K + k] * u.seg_cost[size_t(t) * u.K + k];
      p[t] = u.pmin[t] + u.cap[t], c[t] = u.must_run || p[t] <= 0 ? -kInf : full / p[t];
      if (t && (c[t] != c[t - 1] || p[t] != p[t - 1])) std::atomic_ref<char>(own[t]).store(1, std::memory_order_relaxed);
    }
  });
  std::vector<std::vector<std::pair<double, double>>> merit(T);  // by cost: this, and the output of all units up to here
  share(crew, T, 1, [&](int t, int) {
    if (!own[t]) return;
    auto& m = merit[t];
    m.resize(N);
    for (int g = 0; g < N; ++g) m[g] = {cost[size_t(g) * T + t], mw[size_t(g) * T + t]};
    std::sort(m.begin(), m.end());
    for (int g = 1; g < N; ++g) m[g].second += m[g - 1].second;
  });
  for (int t = 0, at = 0; t < T; ++t) {
    if (own[t]) at = t;
    const auto& m = merit[at];
    auto price = [&](double q) {
      if (m.empty()) return 0.0;
      auto it = std::lower_bound(m.begin(), m.end(), q, [](auto& u, double v) { return u.second < v; });
      const double c = it == m.end() ? m.back().first : it->first;
      return c > -kInf ? c : 0.0;
    };
    const double D = I.demand[t] + I.reserve[t], total = m.empty() ? 0 : m.back().second;
    center[t] = std::min(price(D), I.curtail_cost[t]);
    double hi = price(std::min(1.1 * D, total)), lo = price(0.9 * D);
    double slope = std::max(hi - lo, 0.02 * std::fabs(center[t]) + 1e-6) / std::max(0.2 * D, 1e-3);
    inv_rho_[t] = inv_rho_[T + t] = slope;
    dp_tol_ += 1e-6 * std::fabs(center[t]) * I.demand[t] / N;  // relative to total cost
  }
}

double Engine::price_unit(int g, const std::vector<double>& pi, UnitDP& dp, Schedule& out, int rounds, double* actual) {
  return dp.solve_rows(I.units[g], g, T, fix.data() + size_t(g) * T, pi.data(), pi.data() + T, extra_, split_.data() + size_t(g) * T, out,
                       rounds, dp_tol_, actual);
}

double Engine::evaluate(const std::vector<double>& pi, bool add) {
  const double t0 = omp_get_wtime();
  // Units with the same data and fixings have the same answer.
  like_.resize(N);
  for (int g = 0; g < N; ++g) {
    like_[g] = g;
    const signed char* f = fix.data() + size_t(g) * T;
    for (int h : I.kin[I.twin[g]])
      if (h >= g) break;
      else if (like_[h] == h && std::equal(f, f + T, fix.data() + size_t(h) * T)) { like_[g] = h; break; }
  }
  if (crew) dp_.resize(crew->size());
  extra_.set(I, rows_, pi, crew);
  std::atomic<bool> stopped{false};
  // The threads also store the new columns, and add up their activities.
  const int n = nrow();
  auto store = [&](int g, double* sum) {
    const double* a = entries(g, size_t(add_column(g, fresh_[g])));
#pragma omp simd
    for (int i = 0; i < n; ++i) sum[i] += a[i];
  };
  std::vector<double> found = sum_up(crew, N, 4, add ? n : 0, [&](int g, double* sum, int member) {
    if (like_[g] != g) return;
    if (halted()) { stopped = true; return; }
    val_[g] = price_unit(g, pi, dp_[member], fresh_[g], 4, &act_[g]);
    if (add && val_[g] < kInf) store(g, sum);
  });
  if (stopped) return upper_ = kInf, -kInf;
  for (int g = 0; g < N; ++g)
    if (const int h = like_[g]; h != g) {
      val_[g] = val_[h], act_[g] = act_[h], fresh_[g] = fresh_[h];
      std::copy_n(split_.begin() + long(h) * T, T, split_.begin() + long(g) * T);
      if (add && val_[g] < kInf) store(g, found.data());
    }
  double L = 0, slack = 0;
  for (int g = 0; g < N; ++g) {
    if (val_[g] >= kInf) { L = kInf; break; }
    L += val_[g], slack += act_[g] - val_[g];
  }
  if (L < kInf) {
    // Prices of demands that can only just be met may grow without end, until rounding decides on the bound.
    double worth = 0;
    for (int i = 0; i < nrow(); ++i) {
      L += pi[i] * rhs_[i];
      worth += std::fabs(pi[i]) * (i < 2 * T ? size_[i % T] : size_[rows_[i - 2 * T]->t] / row_mw_[i - 2 * T]);
    }
    L -= 1e-13 * worth;
    for (auto& a : aux_) {
      double rc = a.cost;
      for (auto& [r, c] : a.coef) rc -= pi[r] * c;
      if (rc < 0) L += rc * a.ub;
    }
    L += bus_curtailment(pi, add);
    if (add) {
      // The supergradient at pi.
      grad_.assign(rhs_.begin(), rhs_.end());
      for (int i = 0; i < n; ++i) grad_[i] -= found[i];
      for (auto& a : aux_) {
        double rc = a.cost;
        for (auto& [r, c] : a.coef) rc -= pi[r] * c;
        if (rc < 0) for (auto& [r, c] : a.coef) grad_[r] -= c * a.ub;
      }
    }
  }
  upper_ = L < kInf ? L + slack : kInf;
  t_dp += omp_get_wtime() - t0;
  return L;
}

std::vector<Violation> Engine::violated_limits(double tol, int per_period) const {
  std::vector<Violation> v;
  if (!network) return v;
  for (size_t j = 0; j < aux_.size(); ++j)
    if (aux_[j].bus >= 0 && aux_val[j] > aux_[j].ub + tol) v.push_back({aux_[j].t, -1, -1, 0, aux_val[j] - aux_[j].ub, aux_[j].bus});
  const auto lines = network->overloads(injections().data(), overflow().data(), tol, per_period, crew);
  v.insert(v.end(), lines.begin(), lines.end());
  return v;
}

bool Engine::add_limit(const Violation& v) {
  for (int i : rows_at_[v.t]) {
    const Row& r = *rows_[i - 2 * T];
    if (v.bus >= 0 ? r.capped == v.bus : r.sign != 0 && r.line == v.line && r.outage == v.outage && r.sign == v.sign) return false;
  }
  // sign * flow <= limit + overflow, with flow = sum_b f_b (generation - load + curtailment).
  const int B = I.nbus, t = v.t;
  if (bus_aux_[t].empty()) {
    bus_aux_[t].assign(B, -1);
    if (curtail_aux_[t] >= 0) aux_[curtail_aux_[t]].cost = 1e9;  // replaced by the variables of the buses
  }
  Row r;
  if (v.bus >= 0) {                                  // -curtailment >= -load
    r.t = t, r.capped = v.bus, r.rhs = -std::max(0.0, I.load[size_t(v.bus) * T + t]), r.bus.assign(B, 0), r.bus[v.bus] = -1, r.bus_max = 1;
    r.alpha.assign(N, 0), r.beta.assign(N, 0);
    add_row(std::move(r));
    return true;
  }
  r.t = t, r.line = v.line, r.outage = v.outage, r.sign = v.sign, r.overflow = {{v.line, 1.0}};
  r.keep = std::any_of(dropped_.begin(), dropped_.end(), [&](const Violation& w) { return w.same(v); });
  network->factors(v.line, v.outage, r.bus);
  const Line& l = I.lines[v.line];
  r.rhs = -(v.outage < 0 ? l.normal[t] : l.emergency[t]);
  double cap = 0;
  for (int b = 0; b < B; ++b) r.bus[b] *= -v.sign, r.rhs += r.bus[b] * I.load[size_t(b) * T + t], r.bus_max = std::max(r.bus_max, std::fabs(r.bus[b]));
  const double steepest = std::max(1.0, r.bus_max);
  r.alpha.resize(N), r.beta.resize(N);
  for (int g = 0; g < N; ++g) {
    const Unit& u = I.units[g];
    r.alpha[g] = r.bus[u.bus] * u.pmin[t], r.beta[g] = r.bus[u.bus], cap += u.pmin[t] + u.cap[t];
  }
  if (std::none_of(aux_.begin(), aux_.end(), [&](const Aux& a) { return a.line == v.line && a.t == t; })) {
    // No flow exceeds all generation plus all load times the largest factor.
    Aux a{l.penalty[t], 3 * steepest * (cap + I.demand[t]), {}};
    a.t = t, a.line = v.line;
    add_aux(std::move(a));
  }
  add_row(std::move(r));
  return true;
}

// Value of curtailment at single buses for the multipliers pi, beyond the variables the master
// knows. Adds the most attractive ones to the master.
double Engine::bus_curtailment(const std::vector<double>& pi, bool add) {
  if (!network) return 0;
  struct Best { double gain = 0; std::vector<std::pair<double, int>> buses; };
  std::vector<Best> best(T);
  share(crew, T, 1, [&](int t, int) {
    if (bus_aux_[t].empty()) return;
    double most = 0;
    for (int i : rows_at_[t]) most += std::fabs(pi[i]) * rows_[i - 2 * T]->bus_max;
    if (I.curtail_cost[t] - pi[t] - most > 0) return;
    static thread_local std::vector<double> rc;
    rc.assign(I.nbus, I.curtail_cost[t] - pi[t]);
    for (int i : rows_at_[t]) {
      const Row& r = *rows_[i - 2 * T];
      if (r.bus_max == 0 || pi[i] == 0) continue;
      for (int b = 0; b < I.nbus; ++b) rc[b] -= pi[i] * r.curtailed_at(b);
    }
    auto& [gain, buses] = best[t];
    for (int b = 0; b < I.nbus; ++b) {
      const double load = I.load[size_t(b) * T + t];
      if (rc[b] >= 0 || load <= 0 || bus_aux_[t][b] >= 0) continue;
      gain += rc[b] * load, buses.push_back({rc[b] * load, b});
    }
    std::sort(buses.begin(), buses.end());
  });
  double L = 0;
  for (int t = 0; t < T; ++t) {
    L += best[t].gain;
    for (size_t k = 0; add && k < std::min<size_t>(best[t].buses.size(), 10); ++k) {
      const int b = best[t].buses[k].second;
      Aux a{I.curtail_cost[t], I.load[size_t(b) * T + t], {{t, 1.0}}};
      a.t = t, a.bus = b;
      for (int i : rows_at_[t]) if (const double f = rows_[i - 2 * T]->curtailed_at(b); f != 0) a.coef.push_back({i, f});
      bus_aux_[t][b] = add_aux(std::move(a));
    }
  }
  return L;
}

Instance Engine::congestion_priced() const {
  Instance J = I;
  for (size_t i = 0; i < rows_.size(); ++i) {
    const Row& r = *rows_[i];
    const double p = center[2 * T + i];
    if (r.sign == 0 || p == 0) continue;
    for (Unit& u : J.units) {
      const double f = p * r.bus[u.bus];
      u.c0[r.t] -= f * u.pmin[r.t];
      for (int k = 0; k < u.K; ++k) u.seg_cost[size_t(r.t) * u.K + k] -= f;
    }
  }
  // Curtailment that a line forces on the buses behind it hardly depends on the commitment. Without this, the units would
  // have to serve load that no commitment can reach.
  const std::vector<double> cut = bus_curtailments();
  for (int b = 0; b < I.nbus; ++b)
    for (int t = 0; t < T; ++t) {
      const double v = cut[size_t(b) * T + t];
      if (v > 0) J.demand[t] -= v, J.load[size_t(b) * T + t] -= v;
    }
  return J;
}

std::vector<double> Engine::injections() const {
  std::vector<double> p(size_t(I.nbus) * T);
  for (size_t i = 0; i < p.size(); ++i) p[i] = -I.load[i];
  for (int g = 0; g < N; ++g) {
    double* q = p.data() + size_t(I.units[g].bus) * T;
    for (auto& c : cols[g])
      if (c.theta > 0) for (int t = 0; t < T; ++t) if (c.s->u[t]) q[t] += c.theta * (I.units[g].pmin[t] + c.s->x[t]);
  }
  for (size_t j = 0; j < aux_.size(); ++j) if (aux_[j].bus >= 0) p[size_t(aux_[j].bus) * T + aux_[j].t] += aux_val[j];
  place_curtailment(p);
  return p;
}

// Adds the curtailment whose place the master leaves open, in proportion to the loads.
void Engine::place_curtailment(std::vector<double>& c) const {
  for (int t = 0; t < T; ++t) {
    const int a = curtail_aux_[t];
    if (a < 0 || aux_val[a] <= 0) continue;
    double total = 0;
    for (int b = 0; b < I.nbus; ++b) total += std::max(0.0, I.load[size_t(b) * T + t]);
    for (int b = 0; b < I.nbus; ++b) c[size_t(b) * T + t] += aux_val[a] * std::max(0.0, I.load[size_t(b) * T + t]) / total;
  }
}

std::vector<double> Engine::bus_curtailments(bool all) const {
  std::vector<double> c(size_t(I.nbus) * T, 0);
  for (size_t j = 0; j < aux_.size(); ++j)
    if (aux_[j].bus >= 0) c[size_t(aux_[j].bus) * T + aux_[j].t] = std::clamp(aux_val[j], 0.0, aux_[j].ub);
  if (all) place_curtailment(c);
  return c;
}

std::vector<double> Engine::overflow() const {
  std::vector<double> o(I.lines.size() * T, 0);
  for (size_t j = 0; j < aux_.size(); ++j) if (aux_[j].line >= 0) o[size_t(aux_[j].line) * T + aux_[j].t] = aux_val[j];
  return o;
}

// Tightens the bound at the center where the reserve splits of the unit problems are not optimal yet.
void Engine::refine_center(double tol, bool exact) {
  const double t0 = omp_get_wtime();
  if (crew) dp_.resize(crew->size());
  std::vector<double> gain(N, 0.0);
  std::vector<char> found(N, 0);
  // What all units together may leave open, shared by those that leave something.
  int loose = 0;
  for (int g = 0; g < N; ++g) loose += act_center_[g] - val_center_[g] > dp_tol_;
  const double fine = std::max(dp_tol_, 3e-6 * precision_ * std::fabs(bound) / std::max(loose, 1));
  extra_.set(I, rows_, center);
  share(crew, N, exact ? 1 : 4, [&](int g, int member) {
    if (I.units[g].scalar || act_center_[g] - val_center_[g] <= (exact ? fine : std::max(dp_tol_, tol / N)) || halted()) return;
    double actual = 0;
    const double v = !exact ? price_unit(g, center, dp_[member], fresh_[g], 40, &actual)
                            : dp_[member].solve_exact(I.units[g], g, T, fix.data() + size_t(g) * T, center.data(), center.data() + T, extra_,
                                                      split_.data() + size_t(g) * T, fresh_[g], fine, &actual);
    if (v > val_center_[g]) gain[g] = v - val_center_[g], val_center_[g] = v;
    act_center_[g] = actual, found[g] = exact;
  });
  for (int g = 0; g < N; ++g) if (found[g]) add_column(g, fresh_[g]);
  center_bound_ += std::accumulate(gain.begin(), gain.end(), 0.0);
  bound = std::max(bound, center_bound_);
  t_dp += omp_get_wtime() - t0;
}

Engine::State Engine::state() const {
  State r;
  if (!lp_.ready()) return r;
  const MasterLP::Basis b = lp_.basis();
  auto entry = [&](int g, int k) { r.cols.push_back({g, cols[g][k].s, cols[g][k].cost}); };
  for (int g = 0; g < N; ++g) entry(g, b.key[g]);
  for (auto [g, k] : b.basic) {
    if (g >= 0) entry(g, k), k = int(r.cols.size()) - 1;
    r.basic.push_back({g, k});
  }
  return r;
}

bool Engine::restore(const State& st, const std::vector<int>& row) {
  if (st.cols.empty()) return false;
  const int n = nrow();
  std::vector<int> at;                   // of the state's columns in this engine
  for (auto& c : st.cols) {
    at.push_back(add_column(c.g, c.s, c.cost));
    cols[c.g][at.back()].idle = 0;
  }
  MasterLP::Basis b;
  b.key.assign(at.begin(), at.begin() + N);
  std::vector<char> known(n, 0);
  for (int i : row) if (i >= 0) known[i] = 1;
  for (auto [g, k] : st.basic) {
    if (g >= 0) k = at[k];
    else if (g != MasterLP::kAux) {
      if (k = row[k]; k < 0) continue;   // a row that has gone together with its slack
    } else if (k >= int(aux_.size())) return false;
    b.basic.push_back({g, k});
  }
  for (int i = 0; i < n; ++i) if (!known[i]) b.basic.push_back({MasterLP::kUp, i});
  if (int(b.basic.size()) != n) return false;
  lp_.set_basis(lp_view(), b);
  return true;
}

int Engine::add_column(int g, const Schedule& s) {
  if (const int k = find_column(g, s); k >= 0) return k;
  return new_column(g, std::make_shared<const Schedule>(s), schedule_cost(I.units[g], T, s));
}

int Engine::add_column(int g, const std::shared_ptr<const Schedule>& s, double cost) {
  for (size_t k = 0; k < cols[g].size(); ++k) if (cols[g][k].s == s) return int(k);
  if (const int k = find_column(g, *s); k >= 0) return k;
  return new_column(g, s, cost);
}

int Engine::find_column(int g, const Schedule& s) const {
  for (size_t k = 0; k < cols[g].size(); ++k) {
    const Column& c = cols[g][k];
    bool same = c.s->u == s.u && c.s->seg == s.seg;
    for (int t = 0; same && t < T; ++t) same = std::fabs(c.s->x[t] - s.x[t]) < 1e-7 && std::fabs(c.s->q[t] - s.q[t]) < 1e-7;
    if (same) return int(k);
  }
  return -1;
}

int Engine::new_column(int g, std::shared_ptr<const Schedule> p_, double cost) {
  const Unit& u = I.units[g];
  const Schedule& s = *p_;
  Column c;
  c.s = std::move(p_), c.cost = cost;
  double have = 0;
  for (auto& o : cols[g]) have += o.theta;
  c.theta = have > 0 ? 0 : 1;
  A_[g].resize(A_[g].size() + stride_);
  double* p = entries(g, cols[g].size());
  for (int t = 0; t < T; ++t) p[t] = s.u[t] ? u.pmin[t] + s.x[t] : 0, p[T + t] = s.q[t] - s.x[t];
  for (size_t i = 0; i < rows_.size(); ++i) p[2 * T + i] = activity(g, int(i), c);
  cols[g].push_back(std::move(c));
  return int(cols[g].size()) - 1;
}

void Engine::purge() {
  const int nr = nrow();
  std::vector<int> map;
  for (int g = 0; g < N; ++g) {
    auto& cs = cols[g];
    if (cs.size() < 10) continue;
    size_t k = 0;
    map.assign(cs.size(), -1);
    long usable = std::count_if(cs.begin(), cs.end(), [](const Column& c) { return !c.banned; });
    for (size_t i = 0; i < cs.size(); ++i) {
      if (cs[i].theta <= 0 && cs[i].idle > 8 && !lp_.is_basic(g, int(i)) && (cs[i].banned || usable-- > 1)) continue;
      map[i] = int(k);
      if (k != i) {
        cs[k] = std::move(cs[i]);
        std::copy_n(entries(g, i), nr, entries(g, k));
      }
      ++k;
    }
    if (k == cs.size()) continue;
    lp_.columns_moved(g, map);
    for (Seen& s : seen_) if (!s.at.empty()) s.best[g] = kInf, s.count[g] = 0;
    cs.resize(k);
    A_[g].resize(k * stride_);
  }
}

void Engine::gather_blocks() {
  const int n = nrow();
  blocks_.clear();
  fixed_part_.assign(rhs_.begin(), rhs_.end());  // rhs minus the activity of units without a choice
  fixed_cost_ = 0;
  constexpr int kNone = -1, kSeveral = -2;
  only_.resize(N);
  share(crew, N, 64, [&](int g, int) {
    int k = kNone;
    for (size_t j = 0; j < cols[g].size() && k != kSeveral; ++j) if (!cols[g][j].banned) k = k == kNone ? int(j) : kSeveral;
    only_[g] = k;
  });
  for (int g = 0; g < N; ++g) {
    const int last = only_[g];
    if (last == kSeveral) { blocks_.push_back(g); continue; }
    if (last == kNone) continue;
    const double* a = entries(g, size_t(last));
#pragma omp simd
    for (int i = 0; i < n; ++i) fixed_part_[i] -= a[i];
    fixed_cost_ += cols[g][last].cost;
  }
}

// Cutting-plane model at p over all columns; needs blocks_ and the fixed parts of the last master.
Engine::Seen& Engine::seen_at(const double* p) {
  const size_t n = size_t(nrow());
  Seen* oldest = &seen_[0];
  for (Seen& s : seen_) {
    if (s.at.size() == n && std::equal(p, p + n, s.at.begin())) return s.used = ++asked_, s;
    if (s.used < oldest->used) oldest = &s;
  }
  oldest->used = ++asked_;
  oldest->at.assign(p, p + n), oldest->best.assign(N, kInf), oldest->count.assign(N, 0);
  return *oldest;
}

double Engine::column_model(const double* p) {
  const int n = nrow();
  double m = fixed_cost_;
  for (int i = 0; i < n; ++i) m += p[i] * fixed_part_[i];
  for (auto& a : aux_) {
    double rc = a.cost;
    for (auto& [r, c] : a.coef) rc -= p[r] * c;
    if (rc < 0) m += rc * a.ub;
  }
  Seen& seen = seen_at(p);
  share(crew, int(blocks_.size()), 16, [&](int b, int) {
    const int g = blocks_[b];
    double best = seen.best[g];
    for (size_t k = size_t(seen.count[g]); k < cols[g].size(); ++k) {
      if (cols[g][k].banned) continue;
      const double* a = entries(g, k);
      best = std::min(best, cols[g][k].cost - dense::dot(p, a, n));
    }
    seen.best[g] = best, seen.count[g] = int(cols[g].size());
  });
  for (int g : blocks_) m += seen.best[g];
  return m;
}

// Rough cost of repairing the violations of the master's primal solution: balance and reserve
// residuals at a tenth of the energy price.
double Engine::repair_cost() const {
  double c = 0;
  const double level = mean_price();
  for (int t = 0; t < T; ++t)
    c += (std::fabs(residual[t]) + std::max(0.0, residual[T + t])) * 0.1 * std::max(level, std::fabs(center[t]));
  for (int i = 2 * T; i < int(residual.size()); ++i) {  // without rows added since the last solve
    if (lo_[i] == 0 && hi_[i] == 0) continue;  // switched off
    const double v = lo_[i] < 0 && hi_[i] > 0 ? std::fabs(residual[i]) : std::max(0.0, residual[i]);
    if (v > 1e-9) c += v * 0.1 * scale_of_row(i, level);
  }
  return c;
}

// The counterpart of repair_cost: rows with room to spare whose multipliers would go to their bounds if the trust box let
// them. Without it, a box in the way looks like convergence.
double Engine::held_back(const std::vector<double>& pi) const {
  double c = 0;
  for (int i = T; i < int(residual.size()); ++i) if (residual[i] < -1e-9) c -= residual[i] * std::max(0.0, pi[i] - lo_[i]);
  return c;
}

// Widens the trust box if the master has no solution in it: true if it did.
bool Engine::make_room() {
  for (int i : lp_.ray) width_[i] *= 4;
  return !lp_.ray.empty();
}

// Trust box of the exact master.
void Engine::box(std::vector<double>& lo, std::vector<double>& hi) {
  const int n = nrow();
  const double level = mean_price();
  for (int i = int(width_.size()); i < n; ++i)
    width_.push_back(0.03 * scale_of_row(i, level));
  lo.resize(n), hi.resize(n);
  // Prices beyond this only tell infeasible from feasible, and the master LP loses its precision.
  for (int i = 0; i < n; ++i) {
    const double mw = i < 2 * T ? 1 : row_mw_[i - 2 * T], size = size_[i < 2 * T ? i % T : rows_[i - 2 * T]->t];
    width_[i] = std::min(width_[i], std::max(1e4 * mw, scarce_ ? 3 * std::fabs(center[i]) : 0));
    // At the highest price, a millionth of the system's size is worth more than any schedule costs.
    const double most = std::max(std::min(1e6 * worst, 1e16) / size * mw, std::fabs(center[i]));
    lo[i] = std::max({lo_[i], center[i] - width_[i], -most}), hi[i] = std::min({hi_[i], center[i] + width_[i], most});
  }
}

double Engine::scale_of_row(int i, double level) const {
  if (i < 2 * T) return std::max(std::fabs(center[i % T]), 0.2 * level);
  return std::max(level * row_mw_[i - 2 * T], std::fabs(center[i]));
}

void Engine::scale_box(double factor) {
  const double level = mean_price();
  width_.resize(nrow());
  for (int i = 0; i < nrow(); ++i) width_[i] = factor * scale_of_row(i, level);
}

double Engine::mean_price() const {
  double s = 0;
  for (int t = 0; t < T; ++t) s += std::fabs(center[t]);
  return s / T;
}

// Shifts weight between the columns of g until they are worth the same at the prices `at`, which react to the
// part `rest` of the demand that is left open, while `weight` units do so at the same time. Returns whether
// anything changed.
bool Engine::settle(int g, double* __restrict rest, double* __restrict at, std::vector<double>& v, double weight, double& viol) {
  auto& cg = cols[g];
  const int K = int(cg.size()), n = nrow();
  if (int(v.size()) < K) v.resize(K);
  const double *A = A_[g].data(), *ce = center.data(), *ir = inv_rho_.data(), *lo = lo_.data(), *hi = hi_.data();  // see entries()
  for (int inner = 0; inner < 2; ++inner) {
    int in = -1, out = -1;
    for (int k = 0; k < K; ++k) {
      if (cg[k].banned) continue;
      const double* a = A + size_t(k) * stride_;
      double s = 0;
#pragma omp simd reduction(+ : s)
      for (int i = 0; i < n; ++i) s += at[i] * a[i];
      v[k] = cg[k].cost - s;
      if (in < 0 || v[k] < v[in]) in = k;
      if (cg[k].theta > 0 && (out < 0 || v[k] > v[out])) out = k;
    }
    const double gap = v[out] - v[in];
    if (inner == 0) for (int k = 0; k < K; ++k) if (cg[k].theta > 0) viol += cg[k].theta * (v[k] - v[in]);
    if (gap <= 0) return inner > 0;
    const double *ai = A + size_t(in) * stride_, *ao = A + size_t(out) * stride_;
    double h = 1e-12;
#pragma omp simd reduction(+ : h)
    for (int i = 0; i < n; ++i) h += (ai[i] - ao[i]) * (ai[i] - ao[i]) * ir[i];
    const double step = std::min(cg[out].theta, gap / (weight * h)), move = weight * step;
    cg[in].theta += step;
    cg[out].theta = step >= cg[out].theta - 1e-12 ? 0 : cg[out].theta - step;
#pragma omp simd
    for (int i = 0; i < n; ++i) {
      const double r = rest[i] - move * (ai[i] - ao[i]);
      rest[i] = r, at[i] = std::min(std::max(ce[i] + ir[i] * r, lo[i]), hi[i]);
    }
  }
  return true;
}

// max_pi  pi*rhs + sum_g min_k (c_gk - pi*a_gk) + aux terms - 1/2 |pi - center|^2_rho,
// solved roughly in the column weights by block coordinate descent.
void Engine::rough_master(std::vector<double>& pi) {
  const double t0 = omp_get_wtime();
  const int n = nrow();
  const double *ce = center.data(), *ir = inv_rho_.data(), *lo = lo_.data(), *hi = hi_.data();
  gather_blocks();
  pi.resize(n);
  double* p = pi.data();
  residual.assign(fixed_part_.begin(), fixed_part_.end());
  double* y = residual.data();
  const std::vector<double> chosen = sum_up(crew, int(blocks_.size()), 32, n, [&](int b, double* sum, int) {
    const int g = blocks_[b];
    for (size_t k = 0; k < cols[g].size(); ++k)
      if (const double th = cols[g][k].theta; th > 0) {
        const double* a = entries(g, k);
#pragma omp simd
        for (int i = 0; i < n; ++i) sum[i] += th * a[i];
      }
  });
  for (int i = 0; i < n; ++i) y[i] -= chosen[i];
  for (size_t j = 0; j < aux_.size(); ++j)
    for (auto& [r, c] : aux_[j].coef) y[r] -= c * aux_val[j];
  auto price = [&](const double* rest, double* at) { for (int i = 0; i < n; ++i) at[i] = std::min(std::max(ce[i] + ir[i] * rest[i], lo[i]), hi[i]); };
  price(y, p);
  struct Local { std::vector<double> rest, at, v; double viol = 0; };
  std::vector<Local> local(crew ? crew->size() : 1);
  std::vector<char> moves;
  double last = kInf;
  const double enough = bound > -kInf ? 5e-6 * precision_ * std::fabs(bound) : 0;
  std::vector<int> todo = blocks_, moved;
  for (int sw = 0; sw < 30; ++sw) {
    double viol = 0;
    moved.clear();
    const int size = int(todo.size()), parts = int(local.size());
    if (divided(size)) {
      // Each thread settles its own units as if those of the others did the same at the time.
      moves.assign(todo.size(), 0);
      for (Local& l : local) l.rest.clear(), l.viol = 0;
      crew->run(size, 16, [&](int b, int member) {
        Local& l = local[size_t(member)];
        if (l.rest.empty()) l.rest = residual, l.at = pi;
        moves[size_t(b)] = settle(todo[size_t(b)], l.rest.data(), l.at.data(), l.v, parts, l.viol);
      });
      const std::vector<double> before = residual;
      for (const Local& l : local) {
        viol += l.viol;
        if (!l.rest.empty()) for (int i = 0; i < n; ++i) y[i] += (l.rest[i] - before[i]) / parts;
      }
      price(y, p);
      for (int b = 0; b < size; ++b) if (moves[size_t(b)]) moved.push_back(todo[size_t(b)]);
    } else {
      for (int g : todo) if (settle(g, y, p, local[0].v, 1, viol)) moved.push_back(g);
    }
    for (size_t j = 0; j < aux_.size(); ++j) {
      const Aux& a = aux_[j];
      double rc = a.cost, h = 1e-12;
      for (auto& [r, c] : a.coef) rc -= p[r] * c, h += c * c * ir[r];
      if (rc >= 0 && aux_val[j] <= 0) continue;
      const double nv = std::clamp(aux_val[j] - rc / h, 0.0, a.ub), d = nv - aux_val[j];
      if (d == 0) continue;
      viol += std::fabs(d * rc);
      aux_val[j] = nv;
      for (auto& [r, c] : a.coef) y[r] -= c * d, p[r] = std::min(std::max(ce[r] + ir[r] * y[r], lo[r]), hi[r]);
    }
    if (viol <= enough || (sw >= 1 && viol > 0.4 * last)) break;
    if (4 * moved.size() < todo.size()) todo.swap(moved);  // the others will hardly move now
    last = viol;
  }
  t_master += omp_get_wtime() - t0;
}

void Engine::warm_up(int rounds) {
  std::vector<double> pi;
  for (int it = 0; it < rounds; ++it) {
    if (!center_valid_ && !evaluate_center()) return;
    rough_master(pi);
    const double pred = column_model(pi.data()) - bound, L = evaluate(pi, true), got = L - bound;
    const double f = got > 0.7 * pred ? 2.0 : got > 0.4 * pred ? 1.3 : got > 0.1 * pred ? 1.0 : 0.6;
    for (int i = 0; i < nrow(); ++i) {
      // Rows whose multiplier keeps being pushed the same way get longer steps than the others.
      const double d = got > 0.1 * pred ? (pi[i] - center[i]) * grad_[i] : 0;
      inv_rho_[i] *= f * (d > 0 ? 2 : d < 0 ? 0.7 : 1);
    }
    if (got > 0) bound = center_bound_ = L, center = pi, val_center_ = val_, act_center_ = act_;
  }
}

bool Engine::evaluate_center() {
  center_bound_ = evaluate(center, true);
  if (center_bound_ >= kInf) { bound = kInf; return false; }
  bound = center_bound_, val_center_ = val_, act_center_ = act_, center_valid_ = true;
  return true;
}

// Relaxation over the known columns only. The multipliers may move freely (within ten times their
// size), so remaining violations mean that the columns do not suffice.
double Engine::solve_columns() {
  const double t0 = omp_get_wtime(), level = mean_price();
  const int n = nrow();
  std::vector<double> lo(n), hi(n);
  for (int i = 0; i < n; ++i) {
    const double w = 10 * std::max(std::fabs(center[i]), level);
    lo[i] = std::max(lo_[i], center[i] - w), hi[i] = std::min(hi_[i], center[i] + w);
  }
  for (int tries = 0; tries < 10; ++tries) {
    if (lp_.solve(lp_view(), lo.data(), hi.data(), 1e-9 * std::fabs(bound), 5000, 1e-6) || lp_.ray.empty()) break;
    for (int i : lp_.ray) lo[i] = std::max(lo_[i], center[i] - 4 * (center[i] - lo[i])), hi[i] = std::min(hi_[i], center[i] + 4 * (hi[i] - center[i]));
  }
  lp_.store(lp_view());
  aux_val = lp_.aux_val, residual = lp_.slack, model = lp_.objective;
  t_master += omp_get_wtime() - t0;
  return repair_cost() > 1e-9 * std::fabs(bound) ? kInf : model;
}

// Column generation with an exact master inside a trust box around the center. Ends with a basic
// optimal solution of the relaxation over all columns when the box does not bind.
double Engine::solve(const EngineOptions& opt) {
  iterations = 0;
  for (Seen& s : seen_) s.at.clear();  // the columns and rows may have changed in the meantime
  if (!center_valid_ && !evaluate_center()) return bound;
  if (bound >= kInf) return bound;
  std::vector<double> pi, lo, hi;
  double tol = 0;
  scarce_ = false;
  bool refined = false;
  auto worthwhile = [&](double base) { return opt.exact < kInf && (opt.cutoff >= kInf || base - bound > opt.exact * (opt.cutoff - bound)); };
  // Moves the center to pi, where the unit problems have just been priced, if exact prices make it the better one.
  double bound_at_pi = -kInf;
  auto exactly_at = [&] {
    std::vector<double> old = center, val = val_center_, act = act_center_;
    const double b = center_bound_;
    center = pi, center_bound_ = bound_at_pi, val_center_ = val_, act_center_ = act_;
    refine_center(tol, true);
    if (center_bound_ < b) center.swap(old), center_bound_ = b, val_center_.swap(val), act_center_.swap(act);
  };
  // The master often has a whole face of optimal multipliers (line limits above all), and the LP
  // returns a vertex far away from the center. After a failure, the next trial point is therefore
  // taken on the way to that vertex.
  double step = 1;
  const double limit = std::min(opt.cutoff, worst);
  // The center moves by the cost of the schedules found, which can be far above the bound there. The best
  // center left behind is kept until the columns show whether the move was right.
  struct { std::vector<double> pi, val, act; double bound = -kInf; } best;
  auto swap_best = [&] { center.swap(best.pi), val_center_.swap(best.val), act_center_.swap(best.act), std::swap(center_bound_, best.bound); };
  for (int it = 1; it <= opt.max_iter && bound < limit && !halted(); ++it) {
    iterations = it, tol = std::max(opt.tol, 1e-9 * std::fabs(bound));
    const int n = nrow();
    if (best.bound > -kInf) {
      gather_blocks();
      if (column_model(center.data()) < best.bound) swap_best(), best.bound = -kInf, step = 1;
    }
    double pred = 0, repair = 0, base = 0, held = 0;
    for (int tries = 0;; ++tries) {
      const double t0 = omp_get_wtime();
      box(lo, hi);
      bool ok = lp_.solve(lp_view(), lo.data(), hi.data(), 0.02 * tol, 20000, 0.1, bound);
      if (halted()) return bound;
      if (tries <= 20 && make_room()) continue;
      if (!ok) lp_.clear(), ok = lp_.solve(lp_view(), lo.data(), hi.data(), 0.02 * tol, 20000, 0.1, bound);
      lp_.store(lp_view());
      pi = lp_.pi, aux_val = lp_.aux_val, residual = lp_.slack;
      // Only the signs matter for a valid bound. Moving the multipliers back into the trust box
      // as well would change the value of the model by the tiny excess times the system load.
      for (int i = 0; i < n; ++i) pi[i] = std::clamp(pi[i], lo_[i], hi_[i]);
      gather_blocks();
      model = column_model(pi.data());
      // The unit problems return lower bounds that can lie below the cost of their columns, so
      // progress is measured against the columns' own value at the center.
      base = std::max(bound, column_model(center.data()));
      pred = model - base, repair = repair_cost(), held = held_back(pi), scarce_ = repair > opt.primal_tol;
      t_master += omp_get_wtime() - t0;
      if (!ok || pred > tol || (repair <= opt.primal_tol && held <= 10 * tol) || tries > 20) break;
      for (int i = 0; i < n; ++i) if (residual[i] != 0) width_[i] *= 4;  // only the box is in the way
    }
    for (auto& cg : cols) for (auto& c : cg) c.idle = c.theta > 0 ? 0 : c.idle + 1;
    if (opt.watch) opt.watch();
    if (pred <= tol && repair <= opt.primal_tol) {
      if (refined || base - bound <= tol) break;
      refine_center(tol, worthwhile(base)), refined = true;
      continue;
    }
    // Between the center and the vertex, the model is at least their average. Points where it promises nothing are useless.
    for (std::vector<double> at(n); step < 1; step = std::min(1.0, 2 * step)) {
      for (int i = 0; i < n; ++i) at[i] = center[i] + step * (pi[i] - center[i]);
      if (column_model(at.data()) - base > 0) break;
    }
    if (step < 1) {
      const double level = mean_price();
      std::vector<double> clean(n);  // the same point with tiny multipliers set to zero
      for (int i = 0; i < n; ++i) {
        const bool zero = i >= T && pi[i] == 0;
        clean[i] = pi[i] = center[i] + step * (pi[i] - center[i]);
        if (zero && std::fabs(pi[i]) < 1e-3 * level * (i < 2 * T ? 1 : row_mw_[i - 2 * T])) clean[i] = 0;
      }
      pred = column_model(pi.data()) - base;
      if (const double p = column_model(clean.data()) - base; p >= 0.5 * pred) pi.swap(clean), pred = p;
    }
    const double L = bound_at_pi = evaluate(pi, true), got = upper_ - base;
    if (L == -kInf) break;
    // No column that improves the master: it is optimal even though the center lags behind. (The
    // unit problems price some cuts through a relaxed cost, which can keep the two apart.)
    gather_blocks();
    const bool solved = lp_.objective - model <= tol;  // the LP itself, which stops early while there is much to gain
    const bool settled = step >= 1 && solved && model - column_model(pi.data()) <= tol && repair <= opt.primal_tol && held <= 10 * tol;
    if (opt.verbose)
      std::printf("    it %3d bound %.8g model %.8g L %.8g pred %.2e got %.2e floor %.1e repair %.1e pivots %ld pricings %ld refact %ld\n", it, bound, model, L, pred, got, base - bound, repair, lp_.pivots, lp_.pricings, lp_.refactorizations);
    for (int i = 0; i < n; ++i) {
      if (got > 0.1 * pred) { if (residual[i] != 0) width_[i] *= got > 0.5 * pred ? 3 : 1.5; }
      else if (std::fabs(pi[i] - center[i]) > 0.3 * width_[i]) width_[i] *= 0.8;
    }
    if (got > 0.5 * pred) step = std::min(1.0, 2 * step);
    else if (got <= 0.1 * pred) step = std::max(0.05, 0.7 * step);
    if (got > 0) {
      if (L < center_bound_ && center_bound_ > best.bound) swap_best();
      center = pi, center_bound_ = L, val_center_ = val_, act_center_ = act_, refined = false;
    }
    bound = std::max(bound, L);
    if (settled) {
      if (worthwhile(model) && model - bound > tol) {  // only the relaxed prices are in the way
        exactly_at();
        if (model - column_model(pi.data()) > tol) continue;  // the exact prices found columns that the others missed
      }
      break;
    }
    // No progress because the relaxed prices are too far from the truth here to find the columns that are missing.
    if (got <= 0.1 * pred && upper_ - L > 0.1 * pred && worthwhile(model)) exactly_at();
    // Neither do they have to stand between this node and its end.
    else if (upper_ > limit && L <= limit && (upper_ > worst || worthwhile(upper_))) exactly_at();
    purge();
  }
  if (bound > worst) bound = kInf;
  return bound;
}

bool Engine::ensure_columns() {
  bool ready = false;
  for (int g = 0; g < N; ++g) {
    if (std::any_of(cols[g].begin(), cols[g].end(), [](const Column& c) { return !c.banned; })) continue;
    if (!ready) extra_.set(I, rows_, center), ready = true;
    if (price_unit(g, center, dp_[0], fresh_[g], 4, nullptr) >= kInf) return false;
    add_column(g, fresh_[g]);
  }
  return true;
}

double Engine::tighten(const std::vector<int>& units, int t, int v) {
  if (!center_valid_ && !evaluate_center()) return bound;
  int done = -1;                         // unit priced last
  extra_.set(I, rows_, center);
  for (int g : units) {
    signed char* f = fix.data() + size_t(g) * T;
    f[t] = (signed char)v;
    double kept = 0;
    for (auto& c : cols[g]) {
      if (c.s->u[t] != v) c.banned = true, c.theta = 0;
      kept += c.theta;
    }
    if (kept > 0) for (auto& c : cols[g]) c.theta /= kept;
    double nv;
    if (done >= 0 && I.twin[done] == I.twin[g] && std::equal(f, f + T, fix.data() + size_t(done) * T))
      nv = val_center_[done], act_center_[g] = act_center_[done], fresh_[g] = fresh_[done];
    else nv = price_unit(g, center, dp_[0], fresh_[g], 4, &act_center_[g]);
    if (nv >= kInf) return bound = kInf;
    done = g;
    center_bound_ += nv - val_center_[g];
    val_center_[g] = nv;
    add_column(g, fresh_[g]);
    if (kept <= 0) {
      bool any = false;
      for (auto& c : cols[g]) any |= c.theta > 0;
      if (!any) for (auto& c : cols[g]) if (!c.banned) { c.theta = 1; break; }
    }
  }
  return bound = std::max(bound, center_bound_);
}

int Engine::fix_by_cost(double cutoff) {
  if (!center_valid_ && !evaluate_center()) return 0;
  const double room = cutoff - center_bound_;
  if (cutoff >= kInf || room <= 0) return 0;
  std::atomic<int> count{0};
  if (crew) dp_.resize(crew->size());
  extra_.set(I, rows_, center);
  share(crew, N, 1, [&](int g, int member) {
    if (halted()) return;  // fewer fixings do no harm
    if (I.twin[g] != g && std::equal(fix.begin() + long(g) * T, fix.begin() + long(g + 1) * T, fix.begin() + long(I.twin[g]) * T)) return;
    UnitDP& dp = dp_[member];
    std::vector<signed char> f(fix.begin() + long(g) * T, fix.begin() + long(g + 1) * T);
    // Schedules that are cheap enough show that a cell has to stay free.
    std::vector<char> open(2 * size_t(T), 0);
    auto show = [&](const std::vector<unsigned char>& u) { for (int t = 0; t < T; ++t) open[2 * t + u[t]] = 1; };
    double base = kInf;
    std::vector<double> rc(cols[g].size(), kInf);
    for (size_t k = 0; k < rc.size(); ++k) if (!cols[g][k].banned) rc[k] = reduced_cost(g, cols[g][k]), base = std::min(base, rc[k]);
    for (size_t k = 0; k < rc.size(); ++k) if (rc[k] < val_center_[g] + room) show(cols[g][k].s->u);
    Schedule s;
    std::vector<double> split(split_.begin() + long(g) * T, split_.begin() + long(g + 1) * T);
    for (int t = 0; t < T; ++t)
      for (int v = 0; v < 2; ++v) {
        if (f[t] >= 0 || open[2 * t + v]) continue;
        f[t] = (signed char)v;
        const double val = dp.solve_rows(I.units[g], g, T, f.data(), center.data(), center.data() + T, extra_, split.data(), s, 4, dp_tol_, nullptr);
        f[t] = -1;
        if (val >= val_center_[g] + room) f[t] = (signed char)!v;
        else show(s.u);
      }
    for (int h : I.kin[I.twin[g]]) {
      if (h < g || (h != g && !std::equal(fix.begin() + long(g) * T, fix.begin() + long(g + 1) * T, fix.begin() + long(h) * T))) continue;
      for (int t = 0; t < T; ++t) count += fix[size_t(h) * T + t] < 0 && f[t] >= 0;
      if (h != g) std::copy(f.begin(), f.end(), fix.begin() + long(h) * T);
    }
    std::copy(f.begin(), f.end(), fix.begin() + long(g) * T);
  });
  if (count) apply_fixings(), center_valid_ = true;  // the best schedules at the center comply anyway
  return count;
}

void Engine::switch_off(bool cuts) {
  for (int i = 2 * T; i < nrow(); ++i)
    if (const Row& r = *rows_[i - 2 * T]; r.decision || (cuts && r.sign == 0 && r.capped < 0)) set_row(i, 0, false);
}

void Engine::set_row(int i, double rhs, bool active) {
  rhs_[i] = rhs, hi_[i] = active ? kInf : 0;
  if (!active) center[i] = 0;
  center_valid_ = false;
}

double Engine::probe(const std::vector<int>& units, int t, int v, int max_pivots) {
  std::vector<std::vector<char>> ban;
  double m = 0;
  for (int g : units) {
    auto& cg = cols[g];
    ban.emplace_back(cg.size());
    bool any = false;
    for (size_t k = 0; k < cg.size(); ++k) ban.back()[k] = cg[k].banned;
    for (auto& c : cg) c.banned |= c.s->u[t] != v, any |= !c.banned;
    if (any) continue;
    signed char& f = fix[size_t(g) * T + t];
    const signed char old = f;
    f = (signed char)v;
    extra_.set(I, rows_, center);
    if (price_unit(g, center, dp_[0], fresh_[g], 4, nullptr) < kInf) add_column(g, fresh_[g]);
    else m = kInf;
    f = old;
    if (m >= kInf) break;
  }
  if (m < kInf) {
    std::vector<double> lo, hi;
    box(lo, hi);
    MasterLP lp = lp_;
    lp.solve(lp_view(), lo.data(), hi.data(), 1e-9 * std::fabs(bound), max_pivots, 0, bound);
    m = lp.ray.empty() ? lp.objective : bound;
  }
  for (size_t i = 0; i < ban.size(); ++i) for (size_t k = 0; k < ban[i].size(); ++k) cols[units[i]][k].banned = ban[i][k];
  return m;
}

double Engine::mean_u(int g, int t) const {
  double s = 0;
  for (auto& c : cols[g]) if (c.theta > 0 && c.s->u[t]) s += c.theta;
  return s;
}

}  // namespace uc
