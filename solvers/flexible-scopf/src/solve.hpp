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

// From a relaxation to a solution: round the controls in batches, solve again with them fixed, score.
#pragma once
#include <array>

#include "limits.hpp"

namespace flex {
constexpr double WARM = 1e-1;  // barrier parameter after a change of units
struct Trial {
  int status = 9;
  double value = -1e300;  // dollars per hour, without the costs of units that are on, start or stop
  int iters = 0, tries = 0;
  State x;
};
// Solves from x; if that fails, again with larger barriers and all branches watched, at last without the old prices
inline Trial solve_from(Ipm& P, const Spec& s, const State& x, double mu, double watch = 0.6, int tries = 4) {
  Trial r;
  double m = mu;
  for (int k = 0; k < tries; ++k) {
    if (Clock::now() > P.o.until || (P.o.stop && *P.o.stop)) break;
    P.o.watch = k ? 0 : watch;
    if (k + 1 == tries && tries > 1) {
      State cold = x;
      for (auto* v : {&cold.lp, &cold.lq, &cold.ly}) v->clear();
      P.load(s, cold, 100);
    } else {
      P.load(s, x, m);
      m = m < 0.1 ? 0.1 : 10 * m;
    }
    r.status = P.solve();
    r.iters += P.iters;
    ++r.tries;
    if (r.status == 0) break;
  }
  if (r.status != 9) r.x = P.state();
  if (r.status == 0) r.value = -(P.obj + P.objc) / P.fs;
  return r;
}
inline void fix_shunts(const Net& N, const vector<double>& b, Spec& s, Sol& y) {  // to the values next to b; fixed ones stay
  if (y.sh.size() != N.sh.size()) y.sh.assign(N.sh.size(), 0);
  vector<char> fixed(N.bus.size());
  for (size_t i = 0; i < N.bus.size(); ++i) fixed[i] = s.bhi[i] - s.blo[i] < 1e-9;
  s.blo.assign(N.bus.size(), 0.0);
  s.bhi = s.blo;
  vector<double> left = b;
  for (size_t h = 0; h < N.sh.size(); ++h) {
    const int i = N.sh[h].bus;
    if (!fixed[i]) y.sh[h] = N.sh[h].nearest(left[i]);
    const double v = N.sh[h].comb[y.sh[h]].first;
    left[i] -= v;
    s.blo[i] += v;
    s.bhi[i] = s.blo[i];
  }
}
// Keeps the controls of y
inline void fix_controls(const Net& N, const Sol& y, Spec& s) {
  for (size_t j = 0; j < N.br.size(); ++j)
    if (N.br[j].type) s.ulo[j] = s.uhi[j] = N.br[j].at(y.st[j]);
  s.blo.assign(N.bus.size(), 0.0);
  for (size_t h = 0; h < N.sh.size(); ++h) s.blo[N.sh[h].bus] += N.sh[h].comb[y.sh[h]].first;
  s.bhi = s.blo;
}
// Keeps the ratios and phase shifts of y and rounds only the shunts
inline Trial round_shunts(const Net& N, Ipm& P, Spec& s, const State& from, Sol& y) {
  Spec g = s;
  for (size_t j = 0; j < N.br.size(); ++j)
    if (N.br[j].type) g.ulo[j] = g.uhi[j] = N.br[j].at(y.st[j]);
  Trial t = solve_from(P, g, from, 1, 0);
  if (t.status) return t;
  fix_shunts(N, t.x.b, s, y);
  fix_controls(N, y, s);
  return solve_from(P, s, t.x, 1e-1);
}
// Rounds the controls of the relaxation x of s, those with the smallest change first. A strong quadratic term pulls
// them to their steps while everything else adapts; the last solve has them fixed. With keep > 0 a quadratic term of
// this weight first draws the controls to the steps in y, so that only those move that gain by it.
inline Trial round_controls(const Net& N, Ipm& P, Spec& s, const Trial& x, Sol& y, double keep, double share, int verbose = 0) {
  const double rho0 = keep > 0 ? keep : P.o.rho;
  Trial cur = x;
  if (keep > 0) {
    Spec g = s;
    g.uw.assign(N.br.size(), keep);
    g.ut.assign(N.br.size(), 0.0);
    for (size_t j = 0; j < N.br.size(); ++j) g.ut[j] = N.br[j].at(y.st[j]);
    cur = solve_from(P, g, x.x, 1e-1);
    if (cur.status) return cur;
  }
  vector<int> open;
  for (size_t j = 0; j < N.br.size(); ++j)
    if (N.br[j].type && N.br[j].nst && s.sw[j] && s.uhi[j] - s.ulo[j] > 1e-9) open.push_back((int)j);
  Spec g = s, f = s;
  g.uw.assign(N.br.size(), rho0);
  g.ut = cur.x.u;
  if (keep > 0)
    for (size_t j = 0; j < N.br.size(); ++j) g.ut[j] = N.br[j].at(y.st[j]);
  fix_shunts(N, cur.x.b, f, y);
  g.bt = f.blo;
  g.bw = 1e4;
  auto near = [&](int j, double u) {
    const Branch& b = N.br[j];
    return std::min(std::max((int)std::lround((u - b.mid) / b.step), -b.nst), b.nst);
  };
  // transformers side by side move together: different ratios would drive power around the pair
  std::map<std::array<int, 3>, vector<int>> side;
  for (int j : open) side[{N.br[j].f, N.br[j].t, N.br[j].type}].push_back(j);
  vector<const vector<int>*> group;
  for (auto& e : side) group.push_back(&e.second);
  // the steps for a group and the largest change they make
  auto choose = [&](const vector<int>& G, vector<int>& st) {
    double mean = 0, best = 1e300, d = 0;
    for (int j : G) mean += cur.x.u[j] / G.size();
    const Branch& a = N.br[G[0]];
    vector<int> t(G.size());
    for (int k = -a.nst; k <= a.nst; ++k) {
      double lo = 1e9, hi = -1e9, m = 0;
      for (size_t i = 0; i < G.size(); ++i) {
        t[i] = near(G[i], a.at(k));
        const double u = N.br[G[i]].at(t[i]);
        lo = std::min(lo, u);
        hi = std::max(hi, u);
        m += u / G.size();
      }
      const double c = std::fabs(m - mean) + 5 * (hi - lo);
      if (c < best) {
        best = c;
        st = t;
      }
    }
    for (size_t i = 0; i < G.size(); ++i) d = std::max(d, std::fabs(N.br[G[i]].at(st[i]) - cur.x.u[G[i]]));
    return d;
  };
  for (int r = 0; !group.empty(); ++r) {
    vector<std::pair<double, int>> d;
    vector<vector<int>> st(group.size());
    for (size_t k = 0; k < group.size(); ++k) d.push_back({choose(*group[k], st[k]), (int)k});
    std::sort(d.begin(), d.end());
    const size_t take = std::max<size_t>(1 + N.br.size() / 5000, (size_t)std::ceil(share * d.size()));
    vector<const vector<int>*> left;
    for (size_t k = 0; k < d.size(); ++k) {
      const vector<int>& G = *group[d[k].second];
      const bool fix = k < take || d[k].first < 0.004;
      if (!fix) left.push_back(&G);
      for (size_t i = 0; i < G.size(); ++i) {
        const int j = G[i];
        if (fix) y.st[j] = st[d[k].second][i];
        if (fix) {
          g.ut[j] = N.br[j].at(y.st[j]);
          g.uw[j] = 1e4;
        } else if (keep <= 0)
          g.ut[j] = cur.x.u[j];
      }
    }
    Trial t = solve_from(P, g, cur.x, r ? 1e-2 : 1e-1);
    if (verbose)
      std::printf("   round %d: %zu of %zu groups left, status %d, %.6e\n", r, left.size(), group.size(), t.status, t.value);
    group = left;
    if (t.status) break;
    cur = std::move(t);
  }
  for (auto* G : group) {
    vector<int> st;
    choose(*G, st);
    for (size_t i = 0; i < G->size(); ++i) y.st[(*G)[i]] = st[i];
  }
  fix_controls(N, y, s);
  Trial t = solve_from(P, s, cur.x, 1e-2);
  if (verbose) std::printf("   fixed: status %d, %.6e, relaxed %.6e\n", t.status, t.value, x.value);
  return t;
}
// A solution inside all its limits from a state with fixed controls
inline Sol finish(const Net& N, const Spec& s, const State& x, Sol y) {
  auto mid = [](double a, double l, double h) { return std::min(std::max(a, l), h); };
  y.v = x.v;
  y.th = x.th;
  for (size_t i = 0; i < N.bus.size(); ++i) y.v[i] = mid(y.v[i], N.bus[i].lo[s.c], N.bus[i].hi[s.c]);
  y.sw = s.sw;
  y.on = s.on;
  y.p.assign(N.gen.size(), 0.0);
  y.q = y.p;
  for (size_t j = 0; j < N.gen.size(); ++j)
    if (s.on[j]) {
      y.p[j] = mid(x.p[j], s.plo[j], s.phi[j]);
      y.q[j] = mid(x.q[j], N.gen[j].ql, N.gen[j].qh);
    }
  y.t.resize(N.load.size());
  for (size_t j = 0; j < N.load.size(); ++j) y.t[j] = mid(x.t[j], s.tlo[j], s.thi[j]);
  return y;
}
}  // namespace flex
