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

// The base case together with the average state after an outage: units on and off in both, ramps in between.
// Every trial solves the base case, with the value of its outputs after an outage, and then the state after an outage.
#pragma once
#include "commit.hpp"
#include "future.hpp"
#include "steps.hpp"

namespace flex {
struct Runs {  // what is in service in one state
  vector<char> on, sw;  // units, branches
};
struct Pair {
  Spec s0, s1;
  Trial a, b;       // base case, after an outage
  Sol y0;           // outputs of the base case
  double z0 = 0, z1 = 0, total = -1e300;
  Runs r0() const { return {s0.on, s0.sw}; }
  Runs r1() const { return {s1.on, s1.sw}; }
};
struct Joint {
  const Net& N;
  vector<std::unique_ptr<Ipm>>& P;
  const Sol& prior;
  bool lines;  // branches may be switched
  int verbose = 1;
  Clock::time_point t0 = Clock::now(), until = Clock::time_point::max();
  Effort effort;
  State cold;  // where the grid is now
  Pair best;

  Joint(const Net& n, vector<std::unique_ptr<Ipm>>& p, const Sol& x0, bool l) : N(n), P(p), prior(x0), lines(l) {}
  double fixed(const Runs& r, int c, const Runs* before) const {
    double f = 0;
    for (size_t j = 0; j < N.gen.size(); ++j) {
      const Gen& g = N.gen[j];
      const bool w = before ? before->on[j] : g.on0;
      if (r.on[j]) f += g.con * N.dt[c];
      if (r.on[j] && !w) f += g.csu;
      if (!r.on[j] && w) f += g.csd;
    }
    for (size_t j = 0; j < N.br.size(); ++j)
      if (r.sw[j] != (before ? before->sw[j] : (char)N.br[j].on0)) f += N.br[j].csw;
    return f;
  }
  // x0, x1: prices and starting points
  Pair eval(Ipm& p, const Runs& a, const Runs& b, const State& x0, const State& x1, const Spec& like, int tries = 4, double shift = 1) const {
    Pair r;
    r.s0 = like;
    r.s0.on = a.on;
    r.s0.sw = a.sw;
    for (size_t j = 0; j < N.gen.size(); ++j) {
      r.s0.plo[j] = r.s0.phi[j] = 0;
      if (a.on[j]) gen_range(N.gen[j], 0, N.gen[j].on0, N.gen[j].p0, r.s0.plo[j], r.s0.phi[j]);
    }
    if (!x1.lp.empty()) add_future(N, r.s0, x1, b.on);
    r.a = solve_from(p, r.s0, x0, shift * effort.mu, 0, tries);
    if (r.a.status) return r;
    after(p, r, b, x1.v.empty() ? r.a.x : x1, tries, shift);
    return r;
  }
  Pair race_eval(const Runs& a, const Runs& b, const State& x0, const State& x1, const Spec& like) {
    // a branch that closes between two buses with very different angles makes a warm start fail: half of the starts are cold
    vector<Pair> r(std::size(STARTS));
    const int half = (int)r.size() / 2;
    const int k = race(P, (int)r.size(), [&](int k, int w) {
      if (k < half) {
        r[k] = eval(*P[w], a, b, x0, x1, like, 1, STARTS[k]);
      } else {
        r[k] = eval(*P[w], a, b, cold, State(), like, 1, STARTS[k - half] / effort.mu);
        if (r[k].b.status == 0 && !x1.lp.empty()) r[k] = eval(*P[w], a, b, r[k].a.x, r[k].b.x, like, 2);
      }
      return r[k].b.status == 0;
    });
    return k < 0 ? eval(*P[0], a, b, x0, x1, like) : std::move(r[k]);
  }
  void after(Ipm& p, Pair& r, const Runs& b, const State& x1, int tries, double shift) const {
    r.y0 = finish(N, r.s0, r.a.x, prior);
    r.s1 = free_spec(N, -1, &r.y0);
    r.s1.on = b.on;
    r.s1.sw = b.sw;
    for (size_t j = 0; j < N.gen.size(); ++j) {
      r.s1.plo[j] = r.s1.phi[j] = 0;
      if (b.on[j]) gen_range(N.gen[j], 1, r.y0.on[j], r.y0.p[j], r.s1.plo[j], r.s1.phi[j]);
    }
    r.b = solve_from(p, r.s1, x1, shift * effort.mu, 0, tries);
    if (r.b.status) return;
    const Runs r0 = r.r0();
    r.z0 = (r.a.value - future_part(N, r.s0, r.a.x)) * N.dt[0] - fixed(r0, 0, nullptr);
    r.z1 = r.b.value * N.dt[1] - fixed(b, 1, &r0);
    r.total = r.z0 + r.z1;
  }
  // what unit j earns per hour at most in state c, at the prices of x, outputs from lo to hi
  double earn(const Gen& g, const State& x, double lo, double hi, double& p) const {
    const double lp = x.lp[g.bus], lq = x.lq[g.bus];
    double at = 0;
    p = lo;
    for (size_t k = 0; k < g.blk.size(); ++k) {
      const double e = k + 1 == g.blk.size() ? 1e9 : at + g.blk[k].w;
      if (g.blk[k].c < lp) p = std::max(p, std::min(hi, e));
      at = e;
    }
    return lp * p - cost_up(g.blk, p) + std::max(lq * g.ql, lq * g.qh) - g.con;
  }
  // what a unit is worth when it runs (a) in the base case and (b) after an outage
  double value(int j, bool a, bool b) const {
    const Gen& g = N.gen[j];
    if (a != g.on0 && !(a ? g.su[0] : g.sd[0])) return -1e300;
    if (b != a && (a != g.on0 || !(b ? g.su[1] : g.sd[1]))) return -1e300;
    double r = 0, lo, hi, p = 0;
    if (a) {
      if (!gen_range(g, 0, g.on0, g.p0, lo, hi)) return -1e300;
      r += N.dt[0] * earn(g, best.a.x, lo, hi, p);
    }
    if (b) {
      if (!gen_range(g, 1, a, p, lo, hi)) return -1e300;
      double p1;
      r += N.dt[1] * earn(g, best.b.x, lo, hi, p1);
    }
    if (a != g.on0) r -= a ? g.csu : g.csd;
    if (b != a) r -= b ? g.csu : g.csd;
    return r;
  }
  struct Move {
    double gain;
    int j;  // unit, or branch after the units
    char a, b;
  };
  void apply(Runs& a, Runs& b, const vector<Move>& m) const {
    const int ng = (int)N.gen.size();
    vector<int> open;
    for (auto& x : m)
      if (x.j < ng) {
        a.on[x.j] = x.a;
        b.on[x.j] = x.b;
      } else {
        a.sw[x.j - ng] = x.a;
        b.sw[x.j - ng] = x.b;
        if (!x.a || !x.b) open.push_back(x.j - ng);
      }
    if (open.empty()) return;
    keep_connected(N, a.sw, open);
    keep_connected(N, b.sw, open);
  }
  std::map<int, Move> seen;  // changes that paid alone at some point
  // Changes units (kind 1), branches (2) or both (3) as long as that pays
  void run(int kind, int rounds = 1000) {
    const int threads = (int)P.size(), ng = (int)N.gen.size();
    const size_t all = ng + N.br.size();
    vector<double> skip(4 * all, 0.0);  // gains that a trial of this change alone has refuted
    vector<Move> good;                  // changes that paid when tried alone
    int idle = 0, miss = 0;             // rounds in a row in which no batch by prediction was the best
    for (int round = 0; round < rounds && Clock::now() < until; ++round) {
      vector<Move> cd[2];
      const double least = 1e-7 * std::fabs(best.total) + 1e-3;
      auto pick = [&](int j, bool a0, bool b0, auto&& worth, vector<Move>& to) {
        const double now = worth(a0, b0);
        Move m{least, -1, 0, 0};
        for (int k = 0; k < 4; ++k) {
          const bool a = k & 1, b = k & 2;
          if (a == a0 && b == b0) continue;
          const double g = worth(a, b) - now;
          if (g > m.gain && g > 1.2 * skip[4 * j + k]) m = {g, j, a, b};
        }
        if (m.j >= 0) to.push_back(m);
      };
      if (kind & 1)
        for (int j = 0; j < ng; ++j) pick(j, best.s0.on[j], best.s1.on[j], [&](bool a, bool b) { return value(j, a, b); }, cd[0]);
      if (kind & 2)
        for (int j = 0; j < (int)N.br.size(); ++j) {
          const Branch& r = N.br[j];
          if (!r.sw || r.f == r.t) continue;
          const double e0 = N.dt[0] * line_earn(N, j, best.a.x, 0), e1 = N.dt[1] * line_earn(N, j, best.b.x, 1);
          pick(ng + j, best.s0.sw[j], best.s1.sw[j],
               [&](bool a, bool b) { return (a ? e0 : 0) + (b ? e1 : 0) - r.csw * ((a != r.on0) + (b != a)); }, cd[1]);
        }
      const int n = (int)(cd[0].size() + cd[1].size());
      if (!n) break;
      vector<vector<Move>> jobs;
      for (double f : {1., 0.75, 0.5, 0.25})
        if (const size_t m = std::ceil(f * good.size()); m > 1 && (jobs.empty() || m < jobs.back().size())) jobs.push_back({good.begin(), good.begin() + m});
      const size_t known = jobs.size();
      const int guess = miss < 2 || miss % 8 == 7 ? threads / 2 : threads / 12;  // batches that rely on predictions
      const int both = !cd[0].empty() && !cd[1].empty() ? 2 : 1;
      size_t singles[2] = {0, 0};
      for (auto& c : cd) {
        std::sort(c.begin(), c.end(), [](const Move& x, const Move& y) { return x.gain > y.gain; });
        // sizes from all of them down to a few, evenly spaced on a logarithmic scale
        const int k = std::max(1, guess / both);
        for (int i = k, last = 0; i > 0; --i)
          if (const int m = (int)std::lround(std::pow((double)c.size(), (double)i / k)); m > 1 && m != last) jobs.push_back({c.begin(), c.begin() + (last = m)});
      }
      const size_t batches = jobs.size();
      for (bool more = true; more && (int)jobs.size() < std::max(threads, (int)batches + 1);) {
        more = false;
        for (int k = 0; k < 2; ++k)
          if (singles[k] < cd[k].size() && (int)jobs.size() < std::max(threads, (int)batches + 1)) {
            jobs.push_back({cd[k][singles[k]++]});
            more = true;
          }
      }
      vector<Pair> r(jobs.size());
      trials(P, (int)jobs.size(), [&](int q, int w) {
        Runs a = best.r0(), b = best.r1();
        apply(a, b, jobs[q]);
        r[q] = eval(*P[w], a, b, best.a.x, best.b.x, best.s0, 1);
      }, effort.cap);
      int w = -1, ok = 0;
      vector<int> it;
      for (auto& x : r)
        if (x.a.status == 0 && x.b.status == 0) it.push_back(std::max(x.a.iters, x.b.iters));
      ok = (int)it.size();
      const bool enough = effort.learn(it, jobs.size());
      const double now = best.total;
      for (size_t q = 0; q < jobs.size(); ++q)
        if (r[q].total > (w < 0 ? now + 1e-8 * std::fabs(now) : r[w].total)) w = (int)q;
      miss = w >= (int)known && w < (int)batches ? 0 : miss + 1;
      good.clear();
      for (size_t q = batches; q < jobs.size(); ++q) {
        const Move& m = jobs[q][0];
        if (enough && r[q].total <= now && (r[q].b.status == 0 || w < 0)) skip[4 * m.j + m.a + 2 * m.b] = m.gain;
        if (r[q].total > now + least) seen[m.j] = {r[q].total - now, m.j, m.a, m.b};
        if (r[q].total > now + least && (int)q != w) good.push_back({r[q].total - now, m.j, m.a, m.b});
      }
      std::sort(good.begin(), good.end(), [](const Move& x, const Move& y) { return x.gain > y.gain; });
      if (verbose)
        std::printf("  %6.1f s  %4zu units, %5zu branches, largest gains %.0f %.0f: %s %zu%s, %.2f + %.2f = %.2f (%d of %zu trials, %zu good)\n", since(t0),
                    cd[0].size(), cd[1].size(), cd[0].empty() ? 0. : cd[0][0].gain, cd[1].empty() ? 0. : cd[1][0].gain,
                    w < 0 ? "none of" : "change", w < 0 ? jobs.size() : jobs[w].size(), w >= 0 && jobs[w][0].j >= ng ? " branches" : "",
                    w < 0 ? best.z0 : r[w].z0, w < 0 ? best.z1 : r[w].z1, w < 0 ? best.total : r[w].total, ok, jobs.size(), good.size());
      if (w >= 0) {
        idle = (r[w].total - now) > 1e-6 * std::fabs(now) ? 0 : idle + 1;
        best = std::move(r[w]);
        if (idle > 5) break;
      } else if (enough && singles[0] == cd[0].size() && singles[1] == cd[1].size())
        break;
      else if (++idle > 5)
        break;
    }
  }
  // Where many branches were switched, the result depends on the path: take back some of the changes at random, search
  // again from there, and keep what is better
  void kicks() {
    std::mt19937 rng(1);
    int idle = 0;
    for (int n = 0; Clock::now() < until && idle < 6; ++n) {
      const Runs a0 = best.r0(), b0 = best.r1();
      vector<int> changed;
      for (int j = 0; j < (int)N.br.size(); ++j)
        if (a0.sw[j] != (char)N.br[j].on0 || b0.sw[j] != (char)N.br[j].on0) changed.push_back(j);
      if (changed.size() < 5) return;
      const double share[] = {0.3, 0.15, 0.6};
      Runs a = a0, b = b0;
      size_t back = 0;
      for (int j : changed)
        if (std::uniform_real_distribution<>(0, 1)(rng) < share[n % 3]) {
          a.sw[j] = b.sw[j] = N.br[j].on0;
          ++back;
        }
      Pair keep = best;
      best = race_eval(a, b, keep.a.x, keep.b.x, keep.s0);
      const int v = verbose;
      verbose = 0;
      if (best.b.status == 0) run(3);
      verbose = v;
      const bool better = best.total > keep.total;
      if (verbose)
        std::printf("  %6.1f s  %zu of %zu branches back, search again: %.2f, %s %.2f\n", since(t0), back, changed.size(), best.total,
                    better ? "better than" : "keep", keep.total);
      std::fflush(stdout);
      idle = best.total > keep.total + 1e-6 * std::fabs(keep.total) ? 0 : idle + 1;
      if (!better) best = std::move(keep);
    }
  }
  // Prices only tell the first order. With the time that is left: every single change, the best predictions first, pairs
  // of the best, and changes that paid earlier in place of those that were made.
  void explore(bool lines) {
    const int threads = (int)P.size(), ng = (int)N.gen.size();
    for (int pass = 0; pass < 20 && Clock::now() < until; ++pass) {
      vector<vector<Move>> L;
      const Runs a0 = best.r0(), b0 = best.r1();
      for (int j = 0; j < (int)N.br.size(); ++j)
        if (lines && (a0.sw[j] != (char)N.br[j].on0 || b0.sw[j] != (char)N.br[j].on0))
          for (auto& e : seen)
            if (e.first != ng + j && L.size() < 400) L.push_back({{0, ng + j, (char)N.br[j].on0, (char)N.br[j].on0}, e.second});
      vector<Move> one;
      auto all = [&](int j, bool a1, bool b1, auto&& worth) {
        const double now = worth(a1, b1);
        for (int k = 0; k < 4; ++k) {
          const bool a = k & 1, b = k & 2;
          if (a == a1 && b == b1) continue;
          const double g = worth(a, b) - now;
          if (g > -0.01 * std::fabs(best.total)) one.push_back({g, j, a, b});
        }
      };
      for (int j = 0; j < ng; ++j) all(j, a0.on[j], b0.on[j], [&](bool a, bool b) { return value(j, a, b); });
      if (lines)
        for (int j = 0; j < (int)N.br.size(); ++j) {
          const Branch& r = N.br[j];
          if (!r.sw || r.f == r.t) continue;
          const double e0 = N.dt[0] * line_earn(N, j, best.a.x, 0), e1 = N.dt[1] * line_earn(N, j, best.b.x, 1);
          all(ng + j, a0.sw[j], b0.sw[j], [&](bool a, bool b) { return (a ? e0 : 0) + (b ? e1 : 0) - r.csw * ((a != r.on0) + (b != a)); });
        }
      std::sort(one.begin(), one.end(), [](const Move& x, const Move& y) { return x.gain > y.gain; });
      // two changes can pay although neither does alone: pairs of the best predictions, in turn with the single ones
      vector<Move> top;
      int count[2] = {0, 0};
      for (auto& m : one)
        if (count[m.j >= ng]++ < 16) top.push_back(m);
      vector<vector<Move>> two;
      for (size_t a = 1; a < top.size(); ++a)
        for (size_t b = 0; b < a; ++b)
          if (top[a].j != top[b].j) two.push_back({top[b], top[a]});
      for (size_t k = 0; k < std::max(one.size(), two.size()); ++k) {
        if (k < one.size()) L.push_back({one[k]});
        if (k < two.size()) L.push_back(two[k]);
      }
      vector<Move> good;
      const double begin = best.total;
      size_t next = 0;
      int taken = 0;
      while ((next < L.size() || good.size() > 1) && Clock::now() < until) {
        vector<vector<Move>> jobs;
        for (double f : {1., 0.5})
          if (const size_t m = std::ceil(f * good.size()); m > 1 && (jobs.empty() || m < jobs.back().size())) jobs.push_back({good.begin(), good.begin() + m});
        const size_t batches = jobs.size();
        while (next < L.size() && (int)jobs.size() < std::max(threads, (int)batches + 1)) jobs.push_back(L[next++]);
        vector<Pair> r(jobs.size());
        trials(P, (int)jobs.size(), [&](int q, int w) {
          Runs a = best.r0(), b = best.r1();
          apply(a, b, jobs[q]);
          r[q] = eval(*P[w], a, b, best.a.x, best.b.x, best.s0, 1);
        }, effort.cap);
        int w = -1;
        const double now = best.total, least = 1e-7 * std::fabs(now) + 1e-3;
        for (size_t q = 0; q < jobs.size(); ++q)
          if (r[q].total > (w < 0 ? now + least : r[w].total)) w = (int)q;
        good.clear();
        for (size_t q = batches; q < jobs.size(); ++q)
          if (r[q].total > now + least && jobs[q].size() == 1) {
            Move m = jobs[q][0];
            m.gain = r[q].total - now;
            seen[m.j] = m;
            if ((int)q != w) good.push_back(m);
          }
        std::sort(good.begin(), good.end(), [](const Move& x, const Move& y) { return x.gain > y.gain; });
        if (w >= 0) {
          best = std::move(r[w]);
          ++taken;
        }
      }
      if (verbose)
        std::printf("  %6.1f s  %zu of %zu changes tried, %d taken: %.2f + %.2f = %.2f\n", since(t0), next, L.size(), taken, best.z0, best.z1, best.total);
      std::fflush(stdout);
      if (best.total - begin <= 1e-6 * std::fabs(begin)) break;
      run(lines ? 3 : 1);
    }
  }
};
// Outage k from the average state avg: its units and controls stay, everything else moves; start: its interior point
inline Trial solve_outage(const Net& N, Ipm& P, int k, const Sol& base, const Sol& avg, const State& start, Sol& y,
                          Score& e, const vector<double>& refuted, bool lines, double mu = 1e-4) {
  Spec q = free_spec(N, k, &base);
  const int lost = N.ctg[k].gen;
  const Choice ch(N, &base);
  for (size_t j = 0; j < N.gen.size(); ++j)
    if ((int)j != lost) ch.set(q, (int)j, avg.on[j]);
  q.sw = avg.sw;
  if (N.ctg[k].br >= 0) {
    q.sw[N.ctg[k].br] = 0;
    vector<int> open;  // what this outage cuts off needs one of the open branches again
    for (size_t j = 0; j < N.br.size(); ++j)
      if (!q.sw[j] && N.br[j].on0 && (int)j != N.ctg[k].br) open.push_back((int)j);
    if (!open.empty()) keep_connected(N, q.sw, open, N.ctg[k].br);
  }
  fix_controls(N, avg, q);
  Trial t = solve_from(P, q, start, mu);
  if (t.x.v.empty()) return t;
  y = finish(N, q, t.x, avg);
  e = score(N, y, k, &base);
  // An outage can cut off a unit, or make another one worth starting, or a branch worth opening or closing: change what
  // its prices ask for, all or the first
  const int ng = (int)N.gen.size();
  int most = 1 << 30;
  State x = t.x;
  for (int round = 0; round < 6 && most > 0 && Clock::now() < P.o.until; ++round) {
    vector<std::pair<double, int>> cd;
    const double least = 1e-5 * std::fabs(e.z) + 1;
    for (int j = 0; j < ng; ++j) {
      if (j == lost) continue;
      // what the average state asked for as well was tried there
      const double more = ch.gain(j, q.on[j], x) - 1.5 * std::max(ch.gain(j, avg.on[j], start), refuted[j]);
      if (more > least) cd.push_back({-more, j});
    }
    if (lines)
      for (int j = 0; j < (int)N.br.size(); ++j) {
        const Branch& r = N.br[j];
        if (!r.sw || r.f == r.t || j == N.ctg[k].br) continue;
        auto gain = [&](bool on, const State& at) {
          return (on ? -1 : 1) * N.dt[1] * line_earn(N, j, at, 1) + (on == (bool)base.sw[j] ? -1 : 1) * r.csw;
        };
        const double more = gain(q.sw[j], x) - 1.5 * std::max(0., gain(avg.sw[j], start));
        if (more > least) cd.push_back({-more, ng + j});
      }
    if (cd.empty()) break;
    std::sort(cd.begin(), cd.end());
    if ((int)cd.size() > most) cd.resize(most);
    Spec g = q;
    vector<int> open;
    for (auto& a : cd)
      if (a.second < ng)
        ch.set(g, a.second, !q.on[a.second]);
      else {
        g.sw[a.second - ng] = !q.sw[a.second - ng];
        if (q.sw[a.second - ng]) open.push_back(a.second - ng);
      }
    if (!open.empty()) keep_connected(N, g.sw, open, N.ctg[k].br);
    const int keep = P.o.max_iter;
    P.o.max_iter = 100;
    Trial r = solve_from(P, g, x, WARM, 0, 2);
    P.o.max_iter = keep;
    t.iters += r.iters;
    t.tries += r.tries;
    const int n = (int)cd.size();
    if (r.x.v.empty()) break;
    Sol z = finish(N, g, r.x, avg);
    const Score f = score(N, z, k, &base);
    if (f.viol < 1e-6 && (e.viol > 1e-6 || f.z > e.z)) {
      t.status = r.status;
      q = std::move(g);
      x = r.x;
      y = std::move(z);
      e = f;
    } else
      most = n > 3 ? n / 4 : n > 1 ? 1 : 0;
  }
  return t;
}
}  // namespace flex
