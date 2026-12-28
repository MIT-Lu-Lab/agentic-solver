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

#include "local_search.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace uc {

MeritOrder::MeritOrder(const Instance& I) {
  const int T = I.T, N = int(I.units.size());
  std::vector<char> same(size_t(T), 1);
  same[0] = 0;
  int segments = 0;
  for (const Unit& w : I.units) {
    first.push_back(segments), segments += w.K;
    for (int t = 1; t < T; ++t) {
      const auto here = size_t(t) * w.K, before = here - w.K;
      for (size_t k = 0; same[t] && k < size_t(w.K); ++k) same[t] = w.seg_cost[here + k] == w.seg_cost[before + k];
    }
  }
  std::vector<Step> step(segments);
  std::vector<std::pair<double, int>> key(segments);
  for (int t = 0; t < T; ++t) {
    if (!same[t]) {
      size_t i = 0;
      for (int g = 0; g < N; ++g)
        for (int k = 0; k < I.units[g].K; ++k, ++i) step[i] = {I.units[g].seg_cost[size_t(t) * I.units[g].K + k], g, k}, key[i] = {step[i].price, int(i)};
      std::sort(key.begin(), key.end());
      Group m;
      m.rank.resize(segments), m.step.reserve(segments);
      for (auto& [price, seg] : key) m.rank[seg] = int(m.step.size()), m.step.push_back(step[seg]);
      groups.push_back(std::move(m));
    }
    group.push_back(int(groups.size()) - 1);
  }
}

LocalSearch::LocalSearch(const Instance& I_, std::shared_ptr<const MeritOrder> merit, unsigned seed)
    : I(I_), T(I_.T), N(int(I_.units.size())), rng_(seed), merit_(std::move(merit)) {
  big_ = 0;
  for (double c : I.curtail_cost) big_ = std::max(big_, 2 * c);
  up_.resize(T), dn_.resize(T), next_.assign(T, 0), last_.assign(T, -1), room_.resize(size_t(N) * T);
  res_.assign(T, 0), dirty_.assign(T, 1), curtail_.assign(T, 0), surplus_.assign(T, 0), short_.assign(T, 0);
  ucost_.assign(N, 0);
  for (const Unit& w : I.units) for (int t = 0; t < T; ++t) max_p_ = std::max(max_p_, w.must_run ? w.cap[t] : w.pmin[t] + w.cap[t]);
  pc_.resize(T), offcost_.resize(T), fixbuf_.resize(T), touched_.assign(T, 1);
}

double LocalSearch::unit_cost(int g) { return schedule_cost(I.units[g], T, u_.data() + at(g, 0), x_.data() + at(g, 0)); }

double LocalSearch::look(int g, int t) {
  const size_t i = at(g, t);
  if (!u_[i]) { q_[i] = 0, room_[i] = {0, 0}; return 0; }
  const Unit& w = I.units[g];
  const double x = x_[i];
  double h = w.cap[t], l = 0;
  const bool prev = t ? u_[i - 1] : w.init_on();
  if (!prev) h = std::min(h, w.start_q[t]);
  else {
    const double xp = t ? x_[i - 1] : w.x0;
    h = std::min(h, xp + w.ru[t]), l = std::max(l, xp - w.rd[t]);
  }
  double qh = h;
  if (t + 1 < T) {
    if (u_[i + 1]) qh = std::min(qh, x_[i + 1] + w.rd[t + 1]), h = qh, l = std::max(l, x_[i + 1] - w.ru[t + 1]);
    else qh = std::min(qh, w.stop_q[t]), h = std::min(qh, w.stop_x[t]);
  }
  room_[i] = {std::max(h - x, 0.0), std::max(x - l, 0.0)};
  q_[i] = w.reserve ? std::max(qh, x) : x;
  return q_[i] - x;
}

void LocalSearch::place(int g, int t, int* next, int* last) const {
  const size_t i = at(g, t);
  if (!u_[i]) return;
  const Unit& w = I.units[g];
  const double x = x_[i];
  const int* rank = merit_->at(t).rank.data() + merit_->first[g];
  double level = 0;
  for (int k = 0; k < w.K; ++k) {
    const double from = level;
    level += w.seg_mw[size_t(t) * w.K + k];
    if (x > from) last[t] = std::max(last[t], rank[k]);
    if (x < level) { next[t] = std::min(next[t], rank[k]); break; }
  }
}

// Offer lists, reserve and the limits of q follow from the current dispatch.
void LocalSearch::refresh() {
  due_.clear();
  for (int t = 0; t < T; ++t) if (dirty_[t]) due_.push_back(t), res_[t] = 0, next_[t] = steps(t), last_[t] = -1;
  for (int g = 0; g < N; ++g) for (int t : due_) res_[t] += look(g, t), place(g, t, next_.data(), last_.data());
  for (int t : due_) offers(t);
}

void LocalSearch::offers(int t) {
  auto &up = up_[t], &dn = dn_[t];
  up.clear(), dn.clear();
  short_[t] = std::max(0.0, I.reserve[t] - res_[t]);
  if (surplus_[t] > 0) up.push_back({-big_, surplus_[t], -1});  // absorbing a surplus comes first
  double mu = 0;
  const double limit = 1.05 * max_p_ + 1;
  const std::vector<Step>& step = merit_->at(t).step;
  for (int j = next_[t]; j < int(step.size()); ++j) {
    const Step& s = step[j];
    const size_t i = at(s.unit, t);
    if (room_[i].up <= 1e-9) continue;
    const auto [from, to] = span(s, t);
    const double m = std::min(x_[i] + room_[i].up, to) - std::max(x_[i], from);
    if (m <= 1e-9) continue;
    up.push_back({s.price, m, s.unit});
    if ((mu += m) > limit + I.units[s.unit].cap[t]) break;
  }
  up.push_back({I.curtail_cost[t], 1e9, -1});
  if (curtail_[t] > 0) dn.push_back({I.curtail_cost[t], curtail_[t], -1});
  mu = 0;
  for (int j = last_[t]; j >= 0; --j) {
    const Step& s = step[j];
    const size_t i = at(s.unit, t);
    if (room_[i].down <= 1e-9) continue;
    const auto [from, to] = span(s, t);
    const double m = std::min(x_[i], to) - std::max(x_[i] - room_[i].down, from);
    if (m <= 1e-9) continue;
    dn.push_back({s.price, m, s.unit});
    if ((mu += m) > limit + I.units[s.unit].cap[t]) break;
  }
  dn.push_back({-big_, 1e9, -1});
  dirty_[t] = 0;
  touched_[t] = 1;
}

void LocalSearch::save() {
  if (best_.u.empty()) best_ = {u_, x_, curtail_, surplus_, ucost_, obj_};
  for (int t = 0; t < T; ++t) {
    if (!touched_[t]) continue;
    for (int g = 0; g < N; ++g) best_.u[at(g, t)] = u_[at(g, t)], best_.x[at(g, t)] = x_[at(g, t)];
    best_.curtail[t] = curtail_[t], best_.surplus[t] = surplus_[t];
    touched_[t] = 0;
  }
  best_.ucost = ucost_, best_.obj = obj_;
}

void LocalSearch::restore() {
  for (int t = 0; t < T; ++t) {
    if (!touched_[t]) continue;
    for (int g = 0; g < N; ++g) u_[at(g, t)] = best_.u[at(g, t)], x_[at(g, t)] = best_.x[at(g, t)];
    curtail_[t] = best_.curtail[t], surplus_[t] = best_.surplus[t];
  }
  ucost_ = best_.ucost;
  for (int t = 0; t < T; ++t) if (touched_[t]) dirty_[t] = 1;
  refresh();
  std::fill(touched_.begin(), touched_.end(), 0);
  recompute_objective();
}

void LocalSearch::recompute_objective() {
  obj_ = pen_ = 0;
  for (int g = 0; g < N; ++g) obj_ += ucost_[g];
  for (int t = 0; t < T; ++t) {
    pen_ += big_ * (short_[t] + surplus_[t]);
    obj_ += I.curtail_cost[t] * curtail_[t];
  }
  obj_ += pen_;
}

// The rest of the system produces d MW more (d < 0: less) in period t. Windows are re-evaluated
// against the live dispatch, so the result respects all ramp limits.
void LocalSearch::rebalance(int t, double d) {
  auto window = [&](int g, bool up) {
    const Unit& w = I.units[g];
    const size_t i = at(g, t);
    const bool prev = t ? u_[i - 1] : w.init_on();
    if (up) {
      double h = std::min(w.cap[t], prev ? (t ? x_[i - 1] : w.x0) + w.ru[t] : w.start_q[t]);
      if (t + 1 < T) h = std::min(h, u_[i + 1] ? x_[i + 1] + w.rd[t + 1] : std::min(w.stop_x[t], w.stop_q[t]));
      return h - x_[i];
    }
    double l = prev ? std::max(0.0, (t ? x_[i - 1] : w.x0) - w.rd[t]) : 0;
    if (t + 1 < T && u_[i + 1]) l = std::max(l, x_[i + 1] - w.ru[t + 1]);
    return x_[i] - l;
  };
  const bool up = d > 0;
  double need = std::fabs(d);
  const std::vector<Step>& step = merit_->at(t).step;
  if (up && surplus_[t] > 0) { const double m = std::min(need, surplus_[t]); surplus_[t] -= m, need -= m; }
  if (!up && curtail_[t] > 0) { const double m = std::min(need, curtail_[t]); curtail_[t] -= m, need -= m; }
  for (int j = up ? next_[t] : last_[t]; j >= 0 && j < int(step.size()) && need > 1e-10; j += up ? 1 : -1) {
    const Step& s = step[j];
    const int g = s.unit;
    const size_t i = at(g, t);
    if (!u_[i]) continue;
    const auto [from, to] = span(s, t);
    double room = up ? (x_[i] < to && x_[i] >= from - 1e-9 ? to - x_[i] : 0) : (x_[i] > from && x_[i] <= to + 1e-9 ? x_[i] - from : 0);
    if (room <= 1e-10) continue;
    room = std::min({room, window(g, up), need});
    if (room <= 1e-10) continue;
    undo_.push_back({int(i), x_[i]});
    x_[i] += up ? room : -room;
    ucost_[g] += (up ? room : -room) * s.price;
    need -= room;
  }
  if (need > 1e-10) (up ? curtail_[t] : surplus_[t]) += need;
}

void LocalSearch::load(const unsigned char* u, const double* x, Crew* crew) {
  u_.resize(size_t(N) * T), x_.resize(u_.size()), q_.resize(u_.size());
  // Goes through all units; the sums over f(g, sum) and the ends of the merit order come out as in refresh().
  std::vector<std::vector<int>> ends(crew ? size_t(crew->size()) : 1);
  auto each = [&](auto&& f) {
    for (auto& e : ends) {
      e.resize(size_t(2 * T) + 16);
      for (int t = 0; t < T; ++t) e[size_t(t)] = steps(t), e[size_t(T + t)] = -1;
    }
    auto sum = sum_up(crew, N, 32, T, [&](int g, double* part, int member) {
      f(g, part);
      int* e = ends[size_t(member)].data();
      for (int t = 0; t < T; ++t) place(g, t, e, e + T);
    });
    next_.assign(ends[0].begin(), ends[0].begin() + T), last_.assign(ends[0].begin() + T, ends[0].begin() + 2 * T);
    for (auto& e : ends) for (int t = 0; t < T; ++t) next_[t] = std::min(next_[t], e[size_t(t)]), last_[t] = std::max(last_[t], e[size_t(T + t)]);
    return sum;
  };
  const std::vector<double> power = each([&](int g, double* sum) {
    std::copy_n(u + at(g, 0), T, u_.begin() + long(at(g, 0))), std::copy_n(x + at(g, 0), T, x_.begin() + long(at(g, 0)));
    ucost_[g] = unit_cost(g);
    for (int t = 0; t < T; ++t) if (u_[at(g, t)]) sum[t] += I.units[g].pmin[t] + x_[at(g, t)];
  });
  undo_.clear();
  for (int t = 0; t < T; ++t) curtail_[t] = surplus_[t] = 0;
  for (int t = 0; t < T; ++t) rebalance(t, I.demand[t] - power[t]);
  res_ = each([&](int g, double* sum) { for (int t = 0; t < T; ++t) sum[t] += look(g, t); });
  share(crew, T, 1, [&](int t, int) { offers(t); });
  std::vector<char> moved(N, 0);
  for (auto& [i, before] : undo_) moved[i / T] = 1;
  for (int g = 0; g < N; ++g) if (moved[g]) ucost_[g] = unit_cost(g);  // without the rounding errors of many small steps
  undo_.clear();
  recompute_objective();
}

bool LocalSearch::improve(int g, double tol, const signed char* fixed, bool force) {
  ++evaluations;
  const Unit& w = I.units[g];
  // Period costs of g including the response of the other units, relative to them staying put.
  size_t need = 0;
  for (int t = 0; t < T; ++t) need += 2 * (up_[t].size() + dn_[t].size()) + w.K + 6;  // response, then merged with own segments
  if (wb_.size() < need) wb_.resize(need), sb_.resize(need);
  double base = 0;  // cost off in all periods
  size_t pos = 0;
  for (int t = 0; t < T; ++t) {
    const size_t i = at(g, t);
    const double pcur = u_[i] ? w.pmin[t] + x_[i] : 0;
    const double others = res_[t] - (u_[i] ? q_[i] - x_[i] : 0);
    const double qneed = I.reserve[t] > 0 ? I.reserve[t] - others + pcur : 0;  // on: q + pmin must reach this
    // Response of the others to producing z MW more than now, z in [pcur-pmin-cap, pcur].
    double off = 0, z = pcur;
    for (auto& o : up_[t]) {
      if (z <= 0) break;
      if (o.unit == g) continue;
      const double m = std::min(z, o.mw);
      off += m * o.price, z -= m;
    }
    if (qneed > 0) off += big_ * qneed;
    base += off;
    // Breakpoints of the response as x grows from 0: z = pcur - pmin - x decreases.
    double zz = pcur - w.pmin[t];
    double c = w.c0[t] - off, left = w.cap[t];
    double *W = wb_.data() + pos, *S = sb_.data() + pos;
    int n = 0;
    auto emit = [&](double mw, double price) {  // the others save `price` per MW over the next mw of x
      mw = std::min(mw, left);
      if (mw > 1e-12) W[n] = mw, S[n++] = -price, left -= mw;
    };
    if (zz > 0) {
      double acc = 0;
      int j = 0;
      static thread_local std::vector<std::pair<double, double>> used;
      used.clear();
      for (; j < int(up_[t].size()) && acc < zz; ++j) {
        const Offer& o = up_[t][j];
        if (o.unit == g) continue;
        const double m = std::min(zz - acc, o.mw);
        c += m * o.price, acc += m;
        used.push_back({m, o.price});
      }
      for (auto r = used.rbegin(); r != used.rend() && left > 0; ++r) emit(r->first, r->second);
      for (auto& o : dn_[t]) { if (left <= 1e-12) break; if (o.unit != g) emit(o.mw, o.price); }
    } else {
      double skip = -zz;  // already below: the others must back down
      for (auto& o : dn_[t]) {
        if (left <= 1e-12) break;
        if (o.unit == g) continue;
        double m = o.mw;
        if (skip > 0) { const double s = std::min(skip, m); c -= s * o.price, skip -= s, m -= s; }
        if (m > 0 && skip <= 0) emit(m, o.price);
      }
    }
    // Merge with the unit's own cost segments (both have nondecreasing slopes).
    double *W2 = W + n, *S2 = S + n;
    int a = 0, b = 0, m = 0;
    double ra = n ? W[0] : 0, rb = w.K ? w.seg_mw[size_t(t) * w.K] : 0;
    while (a < n && b < w.K) {
      const double e = std::min(ra, rb);
      if (e > 1e-12) W2[m] = e, S2[m++] = S[a] + w.seg_cost[size_t(t) * w.K + b];
      ra -= e, rb -= e;
      if (ra <= 1e-12 && ++a < n) ra = W[a];
      if (rb <= 1e-12 && ++b < w.K) rb = w.seg_mw[size_t(t) * w.K + b];
    }
    PeriodCost& p = pc_[t];
    p.n = m, p.w = W2, p.s = S2;
    p.mu = p.mub = p.qcap = 0;
    const double qn = qneed - w.pmin[t];
    if (qn > 0) {
      if (w.reserve) c += big_ * qn, p.mu = big_, p.qcap = std::min(qn, w.cap[t]);
      else c += big_ * qn;  // conservative: no credit for a unit without reserve
    }
    p.c = c;
    pos += n + m;
  }
  // Value of the current schedule under the same model.
  if (dp_.solve(w, T, fixed, pc_.data(), cand_) >= kInf) return false;
  saved_u_.assign(u_.begin() + long(at(g, 0)), u_.begin() + long(at(g, 0)) + T);
  if (!force) {
    double now = 0;
    int off_since = w.init_on() ? 0 : w.init_status;
    bool prev = w.init_on();
    for (int t = 0; t < T; ++t) {
      const size_t i = at(g, t);
      if (u_[i]) {
        if (!prev) now += w.startup_cost(t - off_since);
        now += pc_[t].c - pc_[t].mu * std::min(pc_[t].qcap, q_[i]);
        double r = x_[i];
        for (int k = 0; k < pc_[t].n && r > 0; ++k) { const double m = std::min(r, pc_[t].w[k]); now += m * pc_[t].s[k], r -= m; }
      } else if (prev) off_since = t;
      prev = u_[i];
    }
    if (cand_.value > now - tol) return false;
  }
  // Apply, then keep the move only if the true objective improved.
  const double before = obj_;
  undo_.clear();
  const std::vector<double> old_x(x_.begin() + long(at(g, 0)), x_.begin() + long(at(g, 0)) + T);
  static thread_local std::vector<double> oc, os, ou;
  oc = curtail_, os = surplus_, ou = ucost_;
  std::vector<double> dp(T);
  for (int t = 0; t < T; ++t) {
    const size_t i = at(g, t);
    dp[t] = (u_[i] ? w.pmin[t] + x_[i] : 0) - (cand_.u[t] ? w.pmin[t] + cand_.x[t] : 0);
    u_[i] = cand_.u[t], x_[i] = cand_.u[t] ? cand_.x[t] : 0;
  }
  for (int t = 0; t < T; ++t) place(g, t, next_.data(), last_.data());           // its new outputs may lie in cheaper or dearer steps than the known ones
  // While the others move, g itself may take part too (its schedule is feasible for its own limits).
  ucost_[g] = unit_cost(g);
  for (int t = 0; t < T; ++t)
    if (std::fabs(dp[t]) > 1e-10 || saved_u_[t] != cand_.u[t]) {
      rebalance(t, dp[t]);
      dirty_[t] = 1;
      if (t) dirty_[t - 1] = 1;
      if (t + 1 < T) dirty_[t + 1] = 1;
    }
  refresh();
  recompute_objective();
  if (!force && obj_ > before - 0.5 * tol) {
    for (auto r = undo_.rbegin(); r != undo_.rend(); ++r) x_[r->first] = r->second;
    std::copy(old_x.begin(), old_x.end(), x_.begin() + long(at(g, 0)));
    for (int t = 0; t < T; ++t) {
      const size_t i = at(g, t);
      if (std::fabs(dp[t]) > 1e-10 || saved_u_[t] != u_[i]) {
        dirty_[t] = 1;
        if (t) dirty_[t - 1] = 1;
        if (t + 1 < T) dirty_[t + 1] = 1;
      }
      u_[i] = saved_u_[t];
    }
    curtail_ = oc, surplus_ = os, ucost_ = ou;
    refresh();
    recompute_objective();
    return false;
  }
  return true;
}

void LocalSearch::descend(const std::vector<int>& cand, double tol, int max_sweeps) {
  std::vector<int> ord = cand;
  std::vector<char> quiet(N, 0);
  int since = 0;
  for (int sw = 0; sw < max_sweeps; ++sw) {
    std::shuffle(ord.begin(), ord.end(), rng_);
    for (int g : ord) {
      if ((halt && *halt) || reached()) return;
      if (improve(g, tol, I.units[g].fixed.data(), false)) since = 0;
      else if (++since >= int(ord.size())) return;
    }
  }
}

void LocalSearch::explore(const Pool& pool, double tol, const Incumbent& shared, const std::function<bool()>& stop,
                          const std::function<void()>& improved) {
  if (pool.items.empty()) return;
  auto restart = [&] {
    std::vector<unsigned char> u;
    std::vector<double> x;
    { std::lock_guard<std::mutex> l(shared.mu); u = shared.u, x = shared.x; }
    load(u.data(), x.data());
  };
  if (u_.empty()) restart();
  best_ = {};
  save();
  const int n = int(pool.items.size());
  auto pick = [&](int k) { return int(std::uniform_int_distribution<int>(0, k - 1)(rng_)); };
  while (!stop()) {
    if (const double o = shared.obj; o < best_.obj - 1e-9 * std::fabs(o)) {
      restart();
      best_ = {};
      save();
    }
    ++rounds;
    const int kicks = 1 + (pick(3) == 0);
    bool changed = false;
    for (int k = 0; k < kicks; ++k) {
      const Pool::Item& it = pool.items[std::min(pick(n), pick(n))];  // prefers low reduced costs
      if (std::equal(it.u.begin(), it.u.end(), u_.begin() + long(at(it.g, 0)))) continue;
      for (int t = 0; t < T; ++t) fixbuf_[t] = (signed char)it.u[t];
      changed |= improve(it.g, 0, fixbuf_.data(), true);
    }
    if (!changed) continue;
    descend(pool.units, tol, 6);
    if (obj_ < best_.obj - 1e-9 * std::fabs(best_.obj)) {
      save();
      if (pen_ < 1e-6 && obj_ < shared.obj * (1 - 1e-9)) improved();
    } else restore();
  }
  restore();
}

}  // namespace uc
