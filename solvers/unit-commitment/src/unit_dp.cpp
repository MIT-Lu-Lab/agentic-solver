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

#include "unit_dp.hpp"

#include "engine.hpp"

#include <algorithm>
#include <cmath>

namespace uc {
namespace {
constexpr double kEps = 1e-9;
constexpr double kFeas = 1e-7;
}  // namespace

int UnitDP::acquire(size_t cap) {
  if (free_.empty()) {
    pool_.emplace_back();
    free_.push_back(int(pool_.size()) - 1);
  }
  int i = free_.back();
  free_.pop_back();
  if (pool_[i].x.size() < cap) pool_[i].x.resize(cap), pool_[i].s.resize(cap);
  return i;
}

double UnitDP::eval_min(const PeriodCost& p, double cap, double* x) {
  double v = p.c - (p.mu > 0 ? p.mu * std::min(p.qcap, cap) : 0), pos = 0;
  for (int k = 0; k < p.n && p.s[k] < 0; ++k) v += p.s[k] * p.w[k], pos += p.w[k];
  *x = std::min(pos, cap);
  return v;
}

// f(x) at t-1  ->  out(x) at t, including the period cost of t and the reward on q[t].
bool UnitDP::advance(Fn& f, Fn& out, double ru, double rd, double cap, const PeriodCost& pc, double* argmin, bool* flat,
                     double* base) {
  ++steps;
  if (pc.mu > 0) {
    const double kink = pc.qcap - ru;
    f.v0 -= pc.mu * std::min(pc.qcap, f.x[0] + ru);
    if (kink > f.x[0] + kEps) {
      int i = 0;
      while (i < f.n && f.x[i + 1] <= kink + kEps) f.s[i++] -= pc.mu;
      if (i < f.n && f.x[i] < kink - kEps) {  // split segment i at the kink
        for (int j = f.n; j > i; --j) f.x[j + 1] = f.x[j], f.s[j] = f.s[j - 1];
        f.x[i + 1] = kink;
        f.s[i] -= pc.mu;
        ++f.n;
      }
    }
  }
  int m = 0;
  double vmin = f.v0;
  while (m < f.n && f.s[m] < 0) vmin += f.s[m] * (f.x[m + 1] - f.x[m]), ++m;
  const double xm = f.x[m];
  *argmin = xm;
  double lo = std::max(0.0, f.x[0] - rd), hi = std::min(cap, f.x[f.n] + ru);
  if (lo > hi) {
    if (lo > hi + kFeas) return false;
    lo = hi = std::clamp(lo, 0.0, cap);
  }
  *flat = xm - rd <= 0 && xm + ru >= cap;
  *base = vmin;
  if (*flat) {
    out.v0 = vmin + pc.c;
    out.x[0] = 0;
    double pos = 0;
    int n = 0;
    for (int k = 0; k < pc.n; ++k) {
      if (pc.w[k] <= kEps) continue;
      pos = std::min(pos + pc.w[k], cap);
      out.s[n] = pc.s[k];
      out.x[++n] = pos;
    }
    out.n = n;
    return true;
  }
  // Walk the segments of the windowed function: left part, flat part, right part.
  const int nseg = f.n + 1;
  auto seg_end = [&](int j) { return j < m ? f.x[j + 1] - rd : j == m ? xm + ru : f.x[j] + ru; };
  auto seg_slope = [&](int j) { return j < m ? f.s[j] : j == m ? 0.0 : f.s[j - 1]; };
  double pos = f.x[0] - rd, val = f.v0;
  int j = 0;
  while (j < nseg - 1 && seg_end(j) <= lo) val += seg_slope(j) * (seg_end(j) - pos), pos = seg_end(j), ++j;
  if (lo > pos) val += seg_slope(j) * (lo - pos);
  int k = 0;
  double cend = pc.n ? pc.w[0] : cap, cpos = 0;
  val += pc.c;
  while (k < pc.n && cend <= lo) val += pc.s[k] * pc.w[k], cpos = cend, ++k, cend += k < pc.n ? pc.w[k] : 0;
  if (k < pc.n && lo > cpos) val += pc.s[k] * (lo - cpos);
  out.v0 = val;
  out.x[0] = lo;
  int n = 0;
  double at = lo;
  while (at < hi - kEps) {
    double ge = j < nseg ? seg_end(j) : hi, ce = k < pc.n ? cend : hi;
    double e = std::min({ge, ce, hi});
    if (e > at + kEps) {
      double s = (j < nseg ? seg_slope(j) : 0) + (k < pc.n ? pc.s[k] : (pc.n ? pc.s[pc.n - 1] : 0));
      if (n && s == out.s[n - 1]) out.x[n] = e;
      else out.s[n] = s, out.x[++n] = e;
      at = e;
    }
    bool moved = false;
    if (j < nseg && ge <= at + kEps) ++j, moved = true;
    if (k < pc.n && ce <= at + kEps) ++k, cend += k < pc.n ? pc.w[k] : 0, moved = true;
    if (!moved && e >= hi - kEps) break;
    if (!moved && j >= nseg && k >= pc.n) break;
  }
  out.n = n;
  return true;
}

// Cost of continuing from t-1: adds the pending reward mub*min(qcap, x[t] + rd) on q[t-1].
PeriodCost UnitDP::with_pending(const PeriodCost& p, double mub, double qcap, double rd, std::vector<double>& w,
                                std::vector<double>& s) {
  if (mub <= 0) return p;
  PeriodCost r = p;
  const double kink = qcap - rd;
  r.c -= mub * std::min(qcap, rd);
  if (kink <= kEps) return r;
  if (int(w.size()) < p.n + 2) w.resize(size_t(p.n) + 2), s.resize(size_t(p.n) + 2);
  int n = 0;
  double pos = 0;
  for (int k = 0; k < p.n; ++k) {
    const double e = pos + p.w[k];
    if (pos < kink && kink < e) {
      w[n] = kink - pos, s[n++] = p.s[k] - mub;
      w[n] = e - kink, s[n++] = p.s[k];
    } else w[n] = p.w[k], s[n++] = p.s[k] - (pos < kink ? mub : 0);
    pos = e;
  }
  r.n = n, r.w = w.data(), r.s = s.data();
  return r;
}

void UnitDP::save(Saved& h, int start, const Fn& f) {
  h.start = start, h.n = f.n, h.v0 = f.v0;
  h.x.assign(f.x.begin(), f.x.begin() + f.n + 1);
  h.s.assign(f.s.begin(), f.s.begin() + f.n);
}

// Prices "stop after t" exactly for the last `depth` periods, restarting from the stored states.
void UnitDP::stop_specially(const Unit& g, const signed char* fixed, int t, int depth, double stop_lim, const PeriodCost* pc) {
  const double* env = env_.data() + size_t(t) * kDepth;
  const double lim = std::max(0.0, stop_lim);
  auto run = [&](const Saved& h, int from) {  // from: first period still to be priced
    tmp2_.n = h.n, tmp2_.v0 = h.v0;
    std::copy(h.x.begin(), h.x.end(), tmp2_.x.begin());
    std::copy(h.s.begin(), h.s.end(), tmp2_.s.begin());
    double am[kDepth];
    for (int r = from; r <= t; ++r) {
      if (fixed[r] == 0) return;
      PeriodCost c = pc[r];
      const int k = t - r;
      // Pending reward on q[r-1]; none if r-1 was the first period on, which collects its reward itself.
      if (r > 0 && (h.start < r - 1 || shared_[r - 1]))
        c = with_pending(c, pc[r - 1].mub, r > from ? std::min(pc[r - 1].qcap, env[k + 1]) : pc[r - 1].qcap, g.rd[r], cw2_, cs2_);
      if (k == 0) c.mu = pc[r].mu + pc[r].mub;  // q is limited by the constant stop_q
      c.qcap = std::min(pc[r].qcap, env[k]);
      double base;
      bool flat;
      if (!advance(tmp2_, tmp_, g.ru[r], g.rd[r], g.cap[r], c, &am[k], &flat, &base)) return;
      std::swap(tmp2_.x, tmp_.x), std::swap(tmp2_.s, tmp_.s);
      std::swap(tmp2_.n, tmp_.n), std::swap(tmp2_.v0, tmp_.v0);
    }
    double x = 0, v = min_upto(tmp2_, lim, &x);
    if (v >= W_[t + 1]) return;
    W_[t + 1] = v, wfrom_[t + 1] = h.start, wx_[t + 1] = x, wspecial_[t + 1] = t - from + 1;
    std::copy_n(am, t - from + 1, sargm_.begin() + long(t) * kDepth);
  };
  const int from = t - depth + 1;
  auto old_enough = [&](int start) { return start < 0 ? t + 1 >= g.first_off : t - start + 1 >= g.min_up; };
  // The usual prices grant more reserve and so are lower bounds. A function that is no longer there was above one that is.
  const double pending = pc[t].mub * std::min(pc[t].qcap, std::max(0.0, env[0]));
  double least = kInf, x = 0;
  for (auto& a : act_) least = std::min(least, a.vmin - pending);
  auto hopeless = [&](int start) {
    if (least >= W_[t + 1]) return true;
    for (auto& a : act_) if (a.start == start) return min_upto(pool_[a.slot], lim, &x) - pending >= W_[t + 1];
    return false;
  };
  // Beginning with the most promising one, few others remain.
  const Saved* first = nullptr;
  double promise = kInf;
  for (auto& h : hist_[from]) {
    if (!old_enough(h.start)) continue;
    for (auto& a : act_)
      if (a.start == h.start) if (const double v = min_upto(pool_[a.slot], lim, &x); v < promise) promise = v, first = &h;
  }
  if (first && !hopeless(first->start)) run(*first, from);
  for (auto& h : hist_[from])
    if (&h != first && old_enough(h.start) && !hopeless(h.start)) run(h, from);
  for (int a = from; a <= t - g.min_up + 1; ++a) {  // units started within the window
    if (born_[a].n < 0) continue;
    if (a < t) { if (!hopeless(a)) run(born_[a], a + 1); }
    else {
      const double q = std::min({pc[t].qcap, std::max(0.0, g.start_q[t]), env[0]});
      tmp2_.n = born_[t].n, tmp2_.v0 = born_[t].v0;
      std::copy(born_[t].x.begin(), born_[t].x.end(), tmp2_.x.begin());
      std::copy(born_[t].s.begin(), born_[t].s.end(), tmp2_.s.begin());
      double x = 0, v = min_upto(tmp2_, std::min(lim, q), &x);
      if (v >= kInf) continue;
      const double m = pc[t].mu + pc[t].mub;
      v += (shared_[t] ? pc[t].mu : m) * std::min(pc[t].qcap, std::max(0.0, g.start_q[t])) - m * q;
      if (v < W_[t + 1]) W_[t + 1] = v, wfrom_[t + 1] = t, wx_[t + 1] = x, wspecial_[t + 1] = 1;
    }
  }
}

double UnitDP::min_upto(const Fn& f, double lim, double* x) {
  if (f.x[0] > lim + kFeas) return kInf;
  double v = f.v0;
  int i = 0;
  while (i < f.n && f.s[i] < 0) {
    if (f.x[i + 1] > lim) {
      *x = std::max(lim, f.x[i]);
      return v + f.s[i] * (*x - f.x[i]);
    }
    v += f.s[i] * (f.x[i + 1] - f.x[i]);
    ++i;
  }
  *x = f.x[i];
  return v;
}

bool UnitDP::dominates(const Fn& a, const Fn& b) {  // a <= b on dom(b)
  if (a.x[0] > b.x[0] + kEps || a.x[a.n] < b.x[b.n] - kEps) return false;
  double pos = b.x[0], va = a.v0, vb = b.v0;
  int i = 0, j = 0;
  while (i < a.n && a.x[i + 1] <= pos) va += a.s[i] * (a.x[i + 1] - a.x[i]), ++i;
  if (i < a.n) va += a.s[i] * (pos - a.x[i]);
  const double tol = 1e-9 * (1 + std::fabs(vb));
  if (va > vb + tol) return false;
  while (j < b.n) {
    double e = b.x[j + 1];
    if (i < a.n) e = std::min(e, a.x[i + 1]);
    va += (i < a.n ? a.s[i] : 0) * (e - pos);
    vb += b.s[j] * (e - pos);
    if (va > vb + tol) return false;
    pos = e;
    if (i < a.n && a.x[i + 1] <= pos) ++i;
    if (b.x[j + 1] <= pos) ++j;
  }
  return true;
}

double UnitDP::best_start(const Unit& g, int t, int last_forced, int* pred) {
  // Cheapest way to be off just before t and start at t. W_[s] is the cost with first off period s.
  double best = kInf;
  *pred = -2;
  if (!g.init_on() && last_forced < 0 && t >= g.first_on) {
    best = g.startup_cost(t - g.init_status);
    *pred = -1;
  }
  // Stops so long ago that the start costs the same for all of them.
  if (cold_from_ <= last_forced) cold_ = kInf, cold_to_ = std::max(cold_to_, last_forced);
  const int full = std::max(g.su_delay.back(), g.min_down);
  while (cold_to_ < t - full) if (++cold_to_; W_[cold_to_] < cold_) cold_ = W_[cold_to_], cold_from_ = cold_to_;
  if (const double v = cold_ + g.su_cost.back(); v < best) best = v, *pred = cold_from_;
  for (int s = t - g.min_down; s > std::max(last_forced, t - full); --s) {
    if (s < 0) break;
    const double v = W_[s] + g.su_after[t - s];
    if (v < best) best = v, *pred = s;
  }
  return at_start_.empty() || best >= kInf ? best : best + at_start_[t];
}

double UnitDP::solve(const Unit& g, int T, const signed char* fixed, const PeriodCost* pc, Schedule& out) {
  if (g.scalar) return solve_scalar(g, T, fixed, pc, out);
  if (int(shared_.size()) != T) shared_.assign(T, 0);
  size_t npt = 8;
  for (int t = 0; t < T; ++t) npt += size_t(pc[t].n) + 2;
  W_.assign(T + 1, kInf);
  wfrom_.assign(T + 1, -2);
  wx_.assign(T + 1, 0);
  wspecial_.assign(T + 1, 0);
  startv_.assign(T, kInf);
  cold_ = kInf, cold_from_ = cold_to_ = -1;
  spred_.assign(T + 1, -2);
  argm_.resize(size_t(T + 1) * (T + 1));
  act_.clear();
  free_.resize(pool_.size());
  for (size_t i = 0; i < pool_.size(); ++i) free_[i] = int(i);
  if (tmp_.x.size() < npt) tmp_.x.resize(npt), tmp_.s.resize(npt);
  if (tmp2_.x.size() < npt) tmp2_.x.resize(npt), tmp2_.s.resize(npt);

  if (g.init_on()) {
    int sl = acquire(npt);
    pool_[sl].n = 0, pool_[sl].v0 = 0, pool_[sl].x[0] = g.x0;
    act_.push_back({-1, sl, false, 0, 0});
    if (g.first_off == 0 && g.can_stop_at_0 && fixed[0] != 1) W_[0] = 0, wfrom_[0] = -1, wx_[0] = g.x0;
  }
  bool any_mu = false;
  for (int t = 0; t < T; ++t) any_mu |= pc[t].mu + pc[t].mub > 0 && (g.stop_q[t] < g.cap[t] || g.stop_x[t] < g.cap[t]);
  if (any_mu) {
    if (int(hist_.size()) < T + 1) hist_.resize(T + 1), born_.resize(T + 1);
    for (int t = 0; t < T; ++t) born_[t].n = -1;
    hist_[0].resize(0);
    if (g.init_on()) hist_[0].resize(1), save(hist_[0][0], -1, pool_[act_[0].slot]);
    env_.resize(size_t(T) * kDepth);
    sargm_.resize(size_t(T) * kDepth);
  } else env_.resize(size_t(T) * kDepth);
  int last_forced = -1;  // latest period < t with forced commitment
  for (int t = 0; t < T; ++t) {
    if (any_mu) hist_[t + 1].resize(0);
    const PeriodCost cont = t > 0 ? with_pending(pc[t], pc[t - 1].mub, pc[t - 1].qcap, g.rd[t], cw_, cs_) : pc[t];
    if (fixed[t] == 0) {
      for (auto& a : act_) free_.push_back(a.slot);
      act_.clear();
      continue;
    }
    auto can_stop = [&](const Active& a) { return a.start < 0 ? t + 1 >= g.first_off : t - a.start + 1 >= g.min_up; };
    // Stopping after t: x[t] <= stop_lim, and k periods earlier q <= env(k) because output still has to
    // ramp down. Where env cuts into the reserve reward, the last periods are priced separately below.
    const double stop_lim = t + 1 < T && fixed[t + 1] != 1 ? std::min(g.stop_x[t], g.stop_q[t]) : -kInf;
    const double mu_all = pc[t].mu + pc[t].mub;
    auto offer_stop = [&](double v, int start, double x, int special) {
      if (v < W_[t + 1]) W_[t + 1] = v, wfrom_[t + 1] = start, wx_[t + 1] = x, wspecial_[t + 1] = special;
    };
    int depth = 0;  // number of trailing periods priced separately
    if (stop_lim >= -kFeas) {
      env_[t * kDepth] = g.stop_q[t];
      if (mu_all > 0 && g.stop_q[t] < pc[t].qcap) depth = 1;
      double e = std::max(0.0, stop_lim);
      for (int k = 1; k < kDepth && t - k >= 0; ++k) {
        e += g.rd[t - k + 1];
        env_[t * kDepth + k] = e;
        if (e >= g.cap[t - k]) break;
        if (pc[t - k].mu + pc[t - k].mub > 0) depth = k + 1;
      }
    }
    // The first period on collects its whole reward itself, nothing is pending from it.
    auto settled = [&](const Active& a) { return t > 0 && a.start == t - 1 && !shared_[t - 1]; };
    size_t keep = 0;
    for (size_t i = 0; i < act_.size(); ++i) {
      Active a = act_[i];
      Fn& f = pool_[a.slot];
      const PeriodCost& cost = settled(a) ? pc[t] : cont;
      if (!advance(f, tmp_, g.ru[t], g.rd[t], g.cap[t], cost, &argm_[size_t(a.start + 1) * (T + 1) + t], &a.flat, &a.base)) {
        free_.push_back(a.slot);
        continue;
      }
      std::swap(f.x, tmp_.x), std::swap(f.s, tmp_.s);
      f.n = tmp_.n, f.v0 = tmp_.v0;
      if (tmp_.x.size() < npt) tmp_.x.resize(npt), tmp_.s.resize(npt);
      double dummy;
      a.vmin = min_upto(f, kInf, &dummy);
      act_[keep++] = a;
    }
    act_.resize(keep);
    double sv = best_start(g, t, last_forced, &spred_[t]);
    startv_[t] = sv;
    if (sv < kInf) {
      int sl = acquire(npt);
      Fn& f = pool_[sl];
      double lim = std::max(0.0, g.start_q[t]), pos = 0;
      f.v0 = sv + pc[t].c;
      f.x[0] = 0;
      int n = 0;
      for (int k = 0; k < pc[t].n && pos < lim - kEps; ++k) {
        if (pc[t].w[k] <= kEps) continue;
        pos = std::min(pos + pc[t].w[k], lim);
        f.s[n] = pc[t].s[k];
        f.x[++n] = pos;
      }
      f.n = n;
      double x = 0;
      if (mu_all > 0) f.v0 -= (shared_[t] ? pc[t].mu : mu_all) * std::min(pc[t].qcap, lim);
      act_.push_back({t, sl, false, 0, min_upto(f, kInf, &x)});
      if (any_mu) save(born_[t], t, f);
    }
    // Prune functions dominated by the cheapest one that is already free to stop, or by one that started earlier, as that
    // one will be free earlier. (A function started at t has already collected the reward others still have pending.)
    if (act_.size() > 1) {
      int b = -1, c = -1;                            // c: the cheapest of the earlier ones that stay
      for (int i = 0; i < int(act_.size()); ++i)
        if (can_stop(act_[i]) && (act_[i].start < t || pc[t].mub <= 0 || shared_[t]) && (b < 0 || act_[i].vmin < act_[b].vmin)) b = i;
      auto below = [&](const Active& p, const Active& q) {
        return q.vmin >= p.vmin && (p.flat && q.flat && settled(p) == settled(q) ? q.base >= p.base : dominates(pool_[p.slot], pool_[q.slot]));
      };
      const Active ab = act_[std::max(b, 0)];
      keep = 0;
      for (int i = 0; i < int(act_.size()); ++i) {
        const Active a = act_[i];
        if (i != b && ((b >= 0 && below(ab, a)) || (c >= 0 && below(act_[c], a)))) { free_.push_back(a.slot); continue; }
        if (c < 0 || a.vmin < act_[c].vmin) c = int(keep);
        act_[keep++] = a;
      }
      act_.resize(keep);
    }
    if (stop_lim >= -kFeas && depth == 0)
      for (auto& a : act_) {
        const double reward = (a.start < t || shared_[t]) && pc[t].mub > 0 ? pc[t].mub * pc[t].qcap : 0;
        if (!can_stop(a) || a.vmin - reward >= W_[t + 1]) continue;
        double x = 0, v = min_upto(pool_[a.slot], std::max(0.0, stop_lim), &x);
        if (v < kInf) offer_stop(v - reward, a.start, x, 0);
      }
    if (depth > 0) stop_specially(g, fixed, t, depth, stop_lim, pc);
    if (!at_stop_.empty() && W_[t + 1] < kInf) W_[t + 1] += at_stop_[t + 1];
    // Keep the state after t: later stops may restart from here.
    if (any_mu) {
      auto& h = hist_[t + 1];
      h.resize(act_.size());
      for (size_t i = 0; i < act_.size(); ++i) save(h[i], act_[i].start, pool_[act_[i].slot]);
    }
    if (fixed[t] == 1) last_forced = t;
  }

  double best = kInf, xe = 0;
  int from = -2, off = -2;  // ends on with start `from`, or off since `off`
  int sp = 0;               // trailing periods of the current run that were priced separately
  for (auto& a : act_) {
    double x = 0, v = min_upto(pool_[a.slot], kInf, &x);
    if (v < best) best = v, from = a.start, xe = x, off = -2;
  }
  if (!g.init_on() && last_forced < 0 && 0 < best) best = 0, off = -1;
  for (int s = last_forced + 1; s < T; ++s)
    if (W_[s] < best) best = W_[s], off = s;
  out.value = best;
  out.u.assign(T, 0);
  out.x.assign(T, 0);
  out.q.assign(T, 0);
  env_used_.assign(T, kInf);
  if (best >= kInf) return best;
  int end = T;
  if (off >= -1) {
    if (off < 0) return best;
    end = off, from = wfrom_[off], xe = wx_[off], sp = wspecial_[off];
  }
  while (true) {
    int a = std::max(from, 0);
    double x = xe;
    for (int t = end - 1; t >= a; --t) {
      out.u[t] = 1;
      out.x[t] = x;
      const int k = end - 1 - t;
      if (k < sp) env_used_[t] = env_[size_t(end - 1) * kDepth + k];
      const double pref = k < sp ? sargm_[size_t(end - 1) * kDepth + k] : argm_[size_t(from + 1) * (T + 1) + t];
      if (t > a) x = std::clamp(pref, x - g.ru[t], x + g.rd[t]);
    }
    if (from < 0) break;
    int s = spred_[from];
    if (s < 0) break;
    end = s, from = wfrom_[s], xe = wx_[s], sp = wspecial_[s];
    if (end == 0) break;
  }
  set_max_q(g, T, out);
  return best;
}

double UnitDP::solve_scalar(const Unit& g, int T, const signed char* fixed, const PeriodCost* pc, Schedule& out) {
  // No ramp, startup or shutdown limit can bind, so periods are independent given the commitment.
  W_.assign(T + 1, kInf);
  wfrom_.assign(T + 1, -2);
  spred_.assign(T + 1, -2);
  argm_.resize(size_t(T) + 1);
  wx_.assign(T + 1, 0);  // prefix sums of the period minima
  for (int t = 0; t < T; ++t) wx_[t + 1] = wx_[t] + eval_min(pc[t], g.cap[t], &argm_[t]);
  startv_.assign(T, kInf);  // value of starting at t minus prefix sum
  cold_ = kInf, cold_from_ = cold_to_ = -1;
  double elig = kInf;       // best start (offset by prefix sums) whose minimum up-time has elapsed
  int elig_from = -2, last_forced = -1, on_from = -1;
  double init = g.init_on() ? 0 : kInf;
  if (g.init_on() && g.first_off == 0 && fixed[0] != 1) W_[0] = 0, wfrom_[0] = -1;
  for (int t = 0; t < T; ++t) {
    if (fixed[t] == 0) {
      elig = init = kInf;
      on_from = t + 1;  // starts before t+1 are dead
      continue;
    }
    double sv = best_start(g, t, last_forced, &spred_[t]);
    if (sv < kInf) startv_[t] = sv - wx_[t];
    int a = t - g.min_up + 1;
    if (a >= 0 && a >= on_from && startv_[a] < elig) elig = startv_[a], elig_from = a;
    if (init < kInf && t + 1 >= g.first_off && init < elig) elig = init, elig_from = -1;
    if (t + 1 < T && fixed[t + 1] != 1 && elig < kInf) W_[t + 1] = elig + wx_[t + 1], wfrom_[t + 1] = elig_from;
    if (fixed[t] == 1) last_forced = t;
  }
  double best = kInf;
  int from = -2, off = -2;
  if (init < kInf) best = init + wx_[T], from = -1;
  for (int a = std::max(on_from, 0); a < T; ++a)
    if (startv_[a] < kInf && startv_[a] + wx_[T] < best) best = startv_[a] + wx_[T], from = a;
  if (!g.init_on() && last_forced < 0 && 0 < best) best = 0, off = -1;
  for (int s = last_forced + 1; s < T; ++s)
    if (W_[s] < best) best = W_[s], off = s;
  out.value = best;
  out.u.assign(T, 0);
  out.x.assign(T, 0);
  out.q.assign(T, 0);
  if (best >= kInf) return best;
  int end = T;
  if (off >= -1) {
    if (off < 0) return best;
    end = off, from = wfrom_[off];
  }
  while (true) {
    for (int t = std::max(from, 0); t < end; ++t) {
      out.u[t] = 1;
      out.x[t] = argm_[t];
      out.q[t] = g.reserve ? g.cap[t] : argm_[t];
    }
    if (from < 0) break;
    int s = spred_[from];
    if (s <= 0) break;
    end = s, from = wfrom_[s];
  }
  return best;
}

double UnitDP::solve_priced(const Unit& g, int T, const signed char* fixed, const double* lam, const double* mu, double* theta,
                            Schedule& out, int rounds, double tol, double* actual) {
  pc_.resize(T);
  sbuf_.resize(size_t(T) * g.K + 1);
  for (int t = 0; t < T; ++t) {
    double m = g.reserve ? std::max(mu[t], 0.0) : 0;
    PeriodCost& p = pc_[t];
    p.c = g.c0[t] - lam[t] * g.pmin[t];
    p.n = g.K;
    p.w = g.seg_mw.data() + size_t(t) * g.K;
    double* s = sbuf_.data() + size_t(t) * g.K;
    const double* c = g.seg_cost.data() + size_t(t) * g.K;
    for (int k = 0; k < g.K; ++k) s[k] = c[k] - lam[t] + m;
    p.s = s;
    p.mu = m, p.mub = 0;
    p.qcap = g.cap[t];
  }
  return solve_prepared(g, T, fixed, mu, theta, out, rounds, tol, actual);
}

void RowPrices::set(const Instance& I, const std::vector<std::shared_ptr<const Row>>& r_, const std::vector<double>& all, Crew* crew) {
  const int T = I.T, N = int(I.units.size());
  rows = &r_, pi = all.data() + 2 * T, none = r_.empty();
  if (none) return;
  late.resize(T);
  for (auto& l : late) l.clear();
  bool edges = false;
  for (size_t i = 0; i < r_.size(); ++i) {
    if (pi[i] == 0) continue;
    const Row& r = *r_[i];
    if (!r.m.empty() || !r.seg.empty()) late[r.t].push_back(int(i));
    edges |= !r.start.empty();
  }
  on.resize(size_t(T) * N), mw.resize(on.size());
  start.resize(edges ? size_t(T + 1) * N : 0), stop.resize(start.size());
  // For the units from a up to b.
  auto fill = [&](int a, int b) {
    auto clear = [&](std::vector<double>& v) { for (size_t t = 0; t < v.size(); t += size_t(N)) std::fill(v.begin() + long(t) + a, v.begin() + long(t) + b, 0.0); };
    clear(on), clear(mw), clear(start), clear(stop);
    for (size_t i = 0; i < r_.size(); ++i) {
      const double p = pi[i];
      if (p == 0) continue;
      const Row& r = *r_[i];
      double *x = on.data() + size_t(r.t) * N, *y = mw.data() + size_t(r.t) * N;
#pragma omp simd
      for (int g = a; g < b; ++g) x[g] += p * r.alpha[g];
      if (r.m.empty() && r.seg.empty()) {
#pragma omp simd
        for (int g = a; g < b; ++g) y[g] += p * r.beta[g];
      }
      if (r.start.empty()) continue;
      for (int g = a; g < b; ++g) {
        const Unit& u = I.units[g];
        for (int j = 1; j <= u.edge_up && r.t - j + 1 >= 0; ++j) start[size_t(r.t - j + 1) * N + g] -= p * r.start[size_t(g) * kEdge + j - 1];
        for (int j = 1; j <= u.edge_down && r.t + j < T; ++j) stop[size_t(r.t + j) * N + g] -= p * r.stop[size_t(g) * kEdge + j - 1];
      }
    }
  };
  if (!crew) return fill(0, N);
  constexpr int kBlock = 32;
  crew->run((N + kBlock - 1) / kBlock, 1, [&](int k, int) { fill(k * kBlock, std::min(N, (k + 1) * kBlock)); });
}

double UnitDP::solve_rows(const Unit& g, int gid, int T, const signed char* fixed, const double* lam, const double* mu,
                          const RowPrices& extra, double* theta, Schedule& out, int rounds, double tol, double* actual) {
  out.seg.clear();
  if (extra.none) return solve_priced(g, T, fixed, lam, mu, theta, out, rounds, tol, actual);
  pc_.resize(T);
  const size_t N = extra.on.size() / size_t(T);
  if (g.edge_up + g.edge_down > 0 && !extra.start.empty()) {
    at_start_.resize(T + 1), at_stop_.resize(T + 1);
    for (int t = 0; t <= T; ++t) at_start_[t] = extra.start[t * N + gid], at_stop_[t] = extra.stop[t * N + gid];
  }
  sbuf_.resize(size_t(T) * g.K + 1);
  wbuf_.resize(size_t(T) * g.K + 1);
  kbuf_.resize(size_t(T) * g.K + 1);
  bool in_order = true;
  for (int t = 0; t < T; ++t) {
    const double m = g.reserve ? std::max(mu[t], 0.0) : 0, price = lam[t] + extra.mw[t * N + gid] - m;
    PeriodCost& p = pc_[t];
    p.c = g.c0[t] - lam[t] * g.pmin[t] - extra.on[t * N + gid];
    p.n = g.K;
    double *s = sbuf_.data() + size_t(t) * g.K, *w = wbuf_.data() + size_t(t) * g.K;
    int* id = kbuf_.data() + size_t(t) * g.K;
    const double *c = g.seg_cost.data() + size_t(t) * g.K, *mw = g.seg_mw.data() + size_t(t) * g.K;
    for (int k = 0; k < g.K; ++k) s[k] = c[k] - price, w[k] = mw[k], id[k] = k;
    // A cut may reward late segments only. The model does not force segments to be filled in order,
    // so the unit fills them by modified cost.
    if (!extra.late[t].empty()) {
      for (int i : extra.late[t]) {
        const Row& r = *(*extra.rows)[i];
        if (r.seg.empty()) for (int k = r.m[gid]; k < g.K; ++k) s[k] -= extra.pi[i] * r.beta[gid];
        else for (int k = 0; k < g.K; ++k) s[k] -= extra.pi[i] * r.seg[size_t(gid) * r.width + k];
      }
      for (int k = 1; k < g.K; ++k)
        for (int j = k; j > 0 && s[j] < s[j - 1]; --j)
          std::swap(s[j], s[j - 1]), std::swap(w[j], w[j - 1]), std::swap(id[j], id[j - 1]), in_order = false;
    }
    p.s = s, p.w = w;
    p.mu = m, p.mub = 0;
    p.qcap = g.cap[t];
  }
  const double v = solve_prepared(g, T, fixed, mu, theta, out, rounds, tol, actual);
  at_start_.clear(), at_stop_.clear();
  if (!in_order && v < kInf) {
    out.seg.assign(size_t(T) * g.K, 0);
    for (int t = 0; t < T; ++t) {
      double r = out.u[t] ? out.x[t] : 0;
      for (int k = 0; k < g.K && r > 0; ++k) {
        const size_t i = size_t(t) * g.K;
        const double m = std::min(r, wbuf_[i + k]);
        out.seg[i + kbuf_[i + k]] = m, r -= m;
      }
    }
  }
  return v;
}

double UnitDP::true_value(const Unit& g, int T, const double* mu, const Schedule& z) const {
  double v = 0;
  int off_since = g.init_on() ? 0 : g.init_status;
  bool prev = g.init_on();
  for (int t = 0; t < T; ++t) {
    if (z.u[t]) {
      if (!prev) v += g.startup_cost(t - off_since) + (at_start_.empty() ? 0 : at_start_[t]);
      v += pc_[t].c - std::max(mu[t], 0.0) * z.q[t];  // slopes already contain +mu
      double r = z.x[t];
      for (int k = 0; k < pc_[t].n && r > 0; ++k) {
        const double w = std::min(r, pc_[t].w[k]);
        v += w * pc_[t].s[k], r -= w;
      }
    } else if (prev) {
      off_since = t;
      if (!at_stop_.empty()) v += at_stop_[t];
    }
    prev = z.u[t];
  }
  return v;
}

// The reward of the schedule in trial_ was overestimated by the value returned; grad_ is the (super)gradient of the
// bound with respect to theta, *nrm its squared length.
double UnitDP::split_gradient(const Unit& g, int T, const double* mu, double* nrm) {
  double slack = 0;
  *nrm = 0;
  for (int t = 0; t + 1 < T; ++t) {
    grad_[t] = 0;
    if (!trial_.u[t] || mu[t] <= 0) continue;
    const bool prev = t ? trial_.u[t - 1] : g.init_on();
    const double cap = std::min(g.cap[t], env_used_[t]), qmax = trial_.u[t + 1] ? trial_.x[t + 1] + g.rd[t + 1] : g.stop_q[t];
    const double a = std::min(cap, !prev ? g.start_q[t] : (t ? trial_.x[t - 1] : g.x0) + g.ru[t]);
    const double b = std::min(cap, qmax);
    if ((!prev && !shared_[t]) || (!trial_.u[t + 1] && env_used_[t] < kInf)) {  // charged a alone
      slack += mu[t] * (a - std::min(a, b));
      continue;
    }
    slack += pc_[t].mu * a + pc_[t].mub * b - mu[t] * std::min(a, b);
    grad_[t] = mu[t] * (b - a);
    *nrm += grad_[t] * grad_[t];
  }
  return slack;
}

double UnitDP::split_exactly(const Unit& g, int T, const signed char* fixed, const double* mu, double* theta, Schedule& out, double tol,
                             double best, double& actual) {
  Splits& S = splits_;
  S.row.clear(), S.cols.assign(1, {}), S.A.assign(1, {}), S.lp.clear();
  for (int t = 0; t + 1 < T; ++t) if (mu[t] > 0) S.row.push_back(t);
  const int n = int(S.row.size());
  S.lo.assign(n, 0.0), S.hi.assign(n, 1.0), S.rhs.assign(n, 0.0);
  MasterLP::View V;
  V.n = n, V.cols = &S.cols, V.A = &S.A, V.aux = &S.aux, V.rhs = S.rhs.data();
  std::vector<double> at(theta, theta + T), kept = at, mean(T);
  double top = kInf;                         // of the linear program
  doubt_ = -1;
  for (int it = 0; it < 500; ++it) {
    for (int t = 0; t < T; ++t) {
      const double m = std::max(mu[t], 0.0), th = t + 1 < T ? at[t] : 1.0;
      pc_[t].mu = m * th, pc_[t].mub = m * (1 - th);
    }
    const double v = solve(g, T, fixed, pc_.data(), trial_);
    double nrm;
    const double slack = split_gradient(g, T, mu, &nrm);
    if (v > best) best = v, kept = at;
    Column c;
    c.s = std::make_shared<Schedule>(trial_), c.cost = v;
    for (int t : S.row) c.cost -= grad_[t] * at[t], S.A[0].push_back(-grad_[t]);
    S.cols[0].push_back(std::move(c));
    if (v + slack < actual) actual = v + slack, std::swap(out, trial_);
    if (actual - best <= tol || n == 0) break;
    if (!S.lp.solve(V, S.lo.data(), S.hi.data(), 0.01 * tol, 5000)) break;
    S.lp.store(V);
    top = S.lp.objective;
    // The mean of the schedules in use is feasible if they agree on the commitment.
    std::fill(mean.begin(), mean.end(), 0.0);
    blend_.u.assign(T, 0), blend_.x.assign(T, 0), blend_.q.assign(T, 0);
    for (auto& k : S.cols[0]) if (k.theta > 0) for (int t = 0; t < T; ++t) mean[t] += k.theta * k.s->u[t], blend_.x[t] += k.theta * k.s->x[t];
    doubt_ = -1;
    double most = 1e-6;
    for (int t = 0; t < T; ++t) {
      blend_.u[t] = mean[t] > 0.5;
      if (const double f = std::min(mean[t], 1 - mean[t]); f > most) most = f, doubt_ = t;
    }
    if (doubt_ < 0) {
      set_max_q(g, T, blend_);
      if (const double b = true_value(g, T, mu, blend_); b < actual) actual = b, out = blend_;
    }
    if (actual - best <= tol || top - best <= 0.1 * tol) break;
    // Between the best point and that of the linear program, which jumps around at first.
    for (int i = 0; i < n; ++i) at[S.row[i]] = it % 4 == 3 ? S.lp.pi[i] : 0.5 * (kept[S.row[i]] + std::clamp(S.lp.pi[i], 0.0, 1.0));
  }
  std::copy(kept.begin(), kept.end(), theta);
  return best;
}

double UnitDP::solve_prepared(const Unit& g, int T, const signed char* fixed, const double* mu, double* theta, Schedule& out,
                              int rounds, double tol, double* actual) {
  bool split = false;
  if (!g.scalar && g.reserve)
    for (int t = 0; t < T; ++t) split |= mu[t] > 0;
  shared_.assign(T, 0);
  if (split && best_split_) for (int t = 0; t + 1 < T; ++t) shared_[t] = mu[t] > 0 && g.start_q[t] > g.rd[t + 1];
  if (!split) {
    double v = solve(g, T, fixed, pc_.data(), out);
    if (actual) *actual = v;
    return v;
  }
  double best = -kInf, best_true = kInf;  // bound, and exact value of the schedule kept in `out`
  grad_.assign(T, 0), gout_.assign(T, 0);
  tlo_.assign(T, 0.0), thi_.assign(T, 1.0);
  for (int r = 0;; ++r) {
    for (int t = 0; t < T; ++t) {
      double m = std::max(mu[t], 0.0), th = t + 1 < T ? theta[t] : 1.0;
      pc_[t].mu = m * th, pc_[t].mub = m * (1 - th);
    }
    const double v = solve(g, T, fixed, pc_.data(), trial_);
    if (v >= kInf) {
      if (actual) *actual = v;
      std::swap(out, trial_);
      return v;
    }
    double nrm;
    const double slack = split_gradient(g, T, mu, &nrm);
    best = std::max(best, v);
    // For a fixed commitment the problem is convex: blending two trajectories whose gradients have
    // opposite signs recovers the optimum that neither of them attains.
    if (r > 0 && slack > tol && trial_.u == out.u) {
      int m = -1;
      for (int t = 0; t + 1 < T; ++t)
        if (grad_[t] * gout_[t] < 0 && (m < 0 || std::fabs(grad_[t]) > std::fabs(grad_[m]))) m = t;
      if (m >= 0) {
        const double w = gout_[m] / (gout_[m] - grad_[m]);  // weight of the new trajectory
        blend_.u = out.u, blend_.x.resize(T), blend_.q.resize(T);
        for (int t = 0; t < T; ++t) blend_.x[t] = w * trial_.x[t] + (1 - w) * out.x[t];
        set_max_q(g, T, blend_);
        if (double bv = true_value(g, T, mu, blend_); bv < best_true) {
          best_true = bv;
          std::swap(out, blend_);
          for (int t = 0; t < T; ++t) gout_[t] = w * grad_[t] + (1 - w) * gout_[t];
        }
      }
    }
    if (v + slack < best_true) best_true = v + slack, std::swap(out, trial_), gout_ = grad_;
    if (best_true - best <= tol || r >= rounds || nrm <= 0) break;
    const double step = (best_true - v) / nrm;
    for (int t = 0; t + 1 < T; ++t) {
      if (grad_[t] == 0) continue;
      double &lo = tlo_[t], &hi = thi_[t];
      if (grad_[t] > 0) lo = std::max(lo, theta[t]);
      else hi = std::min(hi, theta[t]);
      if (hi < lo) lo = 0, hi = 1;  // coordinates interact; restart the bracket
      const double p = theta[t] + step * grad_[t], mid = 0.5 * (lo + hi);
      const bool bracketed = lo > 0 && hi < 1;
      theta[t] = bracketed ? mid : grad_[t] > 0 ? std::min(p, hi < 1 ? mid : hi) : std::max(p, lo > 0 ? mid : lo);
    }
  }
  if (best_split_ && best_true - best > tol) best = split_exactly(g, T, fixed, mu, theta, out, tol, best, best_true);
  out.value = best;
  if (actual) *actual = best_true;
  return best;
}

double UnitDP::solve_exact(const Unit& g, int gid, int T, const signed char* fixed, const double* lam, const double* mu,
                           const RowPrices& extra, double* theta, Schedule& out, double tol, double* value) {
  double actual;
  double root = solve_rows(g, gid, T, fixed, lam, mu, extra, theta, out, 8, tol, &actual);
  if (value) *value = actual;
  if (root >= kInf || actual - root <= tol) return root;
  struct Node { std::vector<signed char> fix; std::vector<double> theta; int branch; double bound; };
  auto cmp = [](const Node& a, const Node& b) { return a.bound > b.bound; };
  std::vector<Node> heap;
  Schedule s;
  best_split_ = true;
  auto push = [&](std::vector<signed char> fix, const double* th) {
    Node n{std::move(fix), std::vector<double>(th, th + T), -1, 0};
    double act;
    doubt_ = -1;
    n.bound = solve_rows(g, gid, T, n.fix.data(), lam, mu, extra, n.theta.data(), s, 4, tol, &act);
    if (act < actual) actual = act, out = s;
    if (n.bound >= actual - tol) return;
    n.branch = doubt_;
    heap.push_back(std::move(n));
    std::push_heap(heap.begin(), heap.end(), cmp);
  };
  push(std::vector<signed char>(fixed, fixed + T), theta);
  double lb = root;
  for (int it = 0; it < 100 && !heap.empty(); ++it) {
    std::pop_heap(heap.begin(), heap.end(), cmp);
    Node n = std::move(heap.back());
    heap.pop_back();
    if (n.bound >= actual - tol) { heap.clear(); break; }
    if (n.branch < 0) { heap.push_back(std::move(n)); break; }
    for (int v = 0; v < 2; ++v) {
      n.fix[n.branch] = (signed char)v;
      push(n.fix, n.theta.data());
    }
  }
  best_split_ = false;
  double open = actual - tol;
  for (auto& n : heap) open = std::min(open, n.bound);
  lb = std::max(lb, open);
  out.value = lb;
  if (value) *value = actual;
  return lb;
}

double schedule_cost(const Unit& g, int T, const unsigned char* u, const double* x, const double* seg) {
  double c = 0;
  int off_since = g.init_on() ? 0 : g.init_status;  // first off period (may be negative)
  bool prev = g.init_on();
  for (int t = 0; t < T; ++t) {
    if (u[t]) {
      if (!prev) c += g.startup_cost(t - off_since);
      c += g.c0[t];
      double r = x[t];
      for (int k = 0; k < g.K && r > 0; ++k) {
        const size_t i = size_t(t) * g.K + k;
        const double w = seg ? seg[i] : std::min(r, g.seg_mw[i]);
        c += w * g.seg_cost[i];
        r -= seg ? 0 : w;
      }
    } else if (prev) off_since = t;
    prev = u[t];
  }
  return c;
}

void set_max_q(const Unit& g, int T, Schedule& s) {
  for (int t = 0; t < T; ++t) {
    if (!s.u[t]) { s.q[t] = 0; continue; }
    if (!g.reserve) { s.q[t] = s.x[t]; continue; }
    double q = g.cap[t];
    bool prev = t ? s.u[t - 1] : g.init_on();
    q = std::min(q, !prev ? g.start_q[t] : (t ? s.x[t - 1] : g.x0) + g.ru[t]);
    if (t + 1 < T) q = std::min(q, s.u[t + 1] ? s.x[t + 1] + g.rd[t + 1] : g.stop_q[t]);
    s.q[t] = std::max(q, s.x[t]);
  }
}

}  // namespace uc
