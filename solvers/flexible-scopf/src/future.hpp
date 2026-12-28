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

// What the base case leaves for the time after an outage. Units and loads can only move so far from the base case, so
// the output p of a unit in the base case is worth V(p) = the most it can earn after an outage from p, at the prices
// after an outage. V is concave and piecewise linear and joins the blocks of the unit in the base case.
#pragma once
#include "solve.hpp"

namespace flex {
// f: slopes of what is earned after an outage, falling, as blocks from 0; [lo, hi]: range after an outage;
// blk: blocks of the base case, prices that fall (value); w: hours after an outage per hour of the base case
inline vector<Block> with_future(const vector<Block>& blk, const vector<Block>& f, double lo, double hi, double up,
                                 double down, double w) {
  // the output that earns most
  double best = lo, at = 0;
  for (size_t k = 0; k < f.size() && at < hi; ++k) {
    at = k + 1 == f.size() ? hi : std::min(hi, at + f[k].w);
    if (f[k].c > 0) best = std::max(best, at);
  }
  auto slope = [&](double p) {  // V' at p
    double q = p + up;
    if (q >= best) {
      q = p - down;
      if (q <= best) return 0.0;
    }
    double e = 0;
    for (size_t k = 0; k < f.size(); ++k) {
      e += f[k].w;
      if (q < e || k + 1 == f.size()) return f[k].c;
    }
    return 0.0;
  };
  vector<double> cut = {0, best - up, best + down};
  double total = 0, e = 0;
  for (auto& b : blk) cut.push_back(total += b.w);
  for (auto& b : f) {
    e += b.w;
    cut.push_back(e - up);
    cut.push_back(e + down);
  }
  total = std::max(total, hi);
  std::sort(cut.begin(), cut.end());
  vector<Block> r;
  size_t k = 0;
  double end = blk.empty() ? 0 : blk[0].w, x = 0;
  cut.push_back(total);
  for (double c : cut) {
    c = std::min(c, total);
    if (c - x < 1e-9) continue;
    const double m = 0.5 * (x + c);
    while (k + 1 < blk.size() && m > end) end += blk[++k].w;
    r.push_back({c - x, (blk.empty() ? 0 : blk[k].c) + w * slope(m)});
    x = c;
  }
  // rounding may leave tiny steps up
  for (size_t j = 1; j < r.size(); ++j) r[j].c = std::min(r[j].c, r[j - 1].c);
  return r;
}
// Puts the value after an outage into the blocks of the base case s; a: prices and on: units after an outage
inline void add_future(const Net& N, Spec& s, const State& a, const vector<char>& on) {
  const double w = N.dt[1] / N.dt[0];
  s.gb.resize(N.gen.size());
  s.lb.resize(N.load.size());
  auto turn = [](vector<Block> b) {
    for (auto& x : b) x.c = -x.c;
    return b;
  };
  for (size_t j = 0; j < N.gen.size(); ++j) {
    const Gen& g = N.gen[j];
    s.gb[j] = g.blk;
    if (!s.on[j] || !on[j]) continue;
    vector<Block> f = turn(g.blk);
    for (auto& x : f) x.c += a.lp[g.bus];
    s.gb[j] = turn(with_future(turn(g.blk), f, g.pl, g.ph, g.ru[1], g.rd[1], w));
  }
  for (size_t j = 0; j < N.load.size(); ++j) {
    const Load& l = N.load[j];
    s.lb[j] = l.blk;
    if (l.p0 <= 1e-9) continue;
    vector<Block> f = l.blk;
    for (auto& x : f) x.c -= a.lp[l.bus] + a.lq[l.bus] * l.q0 / l.p0;
    s.lb[j] = with_future(l.blk, f, l.p0 * l.tmin, l.p0 * l.tmax, l.ru[1], l.rd[1], w);
  }
}
// Part of the objective of s, per hour, that add_future has put there
template <class S>  // a State or a Sol
double future_part(const Net& N, const Spec& s, const S& x) {
  if (s.gb.empty()) return 0;
  double r = 0;
  for (size_t j = 0; j < N.gen.size(); ++j)
    if (s.on[j]) r += cost_up(N.gen[j].blk, x.p[j]) - cost_up(s.gb[j], x.p[j]);
  for (size_t j = 0; j < N.load.size(); ++j) {
    const Load& l = N.load[j];
    if (l.p0 > 1e-9) r += Ipm::benefit(s.lb[j], l.p0 * x.t[j]) - Ipm::benefit(l.blk, l.p0 * x.t[j]);
  }
  return r;
}
}  // namespace flex
