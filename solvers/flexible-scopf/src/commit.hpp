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

// Which units run, in the base case or in the average state after an outage. The prices of a solution tell what a unit
// earns at most; units that lose money are candidates to stop, units that would earn are candidates to start. Batches
// are tried in parallel, and a change stays only if the objective improves.
#pragma once
#include <functional>
#include <memory>
#include <thread>
#include <atomic>

#include "future.hpp"

namespace flex {
// Runs f(job, worker) for every job
inline void parallel(int threads, int jobs, const std::function<void(int, int)>& f) {
  std::atomic<int> next{0};
  auto work = [&](int w) {
    for (int j; (j = next++) < jobs;) f(j, w);
  };
  vector<std::thread> T;
  for (int w = 1; w < std::min(threads, jobs); ++w) T.emplace_back(work, w);
  work(0);
  for (auto& t : T) t.join();
}
// What a trial may cost. Some grids need far more iterations than others: learned from the last round.
struct Effort {
  double mu = WARM;
  int cap = 100;
  // iterations of the trials that converged; false: too few did, and the next round tries harder
  bool learn(vector<int> it, size_t jobs) {
    if (4 * it.size() < jobs && (cap < 300 || mu < 1)) {
      cap = std::min(300, 2 * cap);
      mu = std::min(1., 10 * mu);
      return false;
    }
    if (it.empty()) return true;
    std::nth_element(it.begin(), it.begin() + it.size() / 2, it.end());
    cap = std::min(300, std::max(100, 2 * it[it.size() / 2]));
    return true;
  }
};
// Trials at the same time: looser, once each, and when most are done the slow ones are dropped
inline void trials(vector<std::unique_ptr<Ipm>>& P, int jobs, const std::function<void(int, int)>& f, int cap = 100) {
  const IpmOpt keep = P[0]->o;
  std::atomic<bool> stop{false};
  std::atomic<int> done{0};
  std::atomic<double> half{1e300};
  const auto t0 = Clock::now();
  for (auto& p : P) {
    p->o.stop = &stop;
    p->o.gap = 1e-5;
    p->o.max_iter = cap;
  }
  std::atomic<bool> over{false};
  std::thread watch([&] {
    while (!over && !stop) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      if (since(t0) > half) stop = true;
    }
  });
  parallel((int)P.size(), jobs, [&](int a, int w) {
    f(a, w);
    if (++done == (2 * jobs + 2) / 3) half = 1.3 * since(t0) + 0.05;
  });
  over = true;
  watch.join();
  for (auto& p : P) {
    const auto until = p->o.until;
    p->o = keep;
    p->o.until = until;
  }
}
// The same solve from several starts at the same time; f(k, worker) tells whether start k worked. Returns the first one
// that did and drops the others, or -1.
inline int race(vector<std::unique_ptr<Ipm>>& P, int starts, const std::function<bool(int, int)>& f) {
  std::atomic<bool> stop{false};
  std::atomic<int> first{-1};
  for (auto& p : P) p->o.stop = &stop;
  parallel((int)P.size(), std::min(starts, (int)P.size()), [&](int k, int w) {
    int none = -1;
    if (f(k, w) && first.compare_exchange_strong(none, k)) stop = true;
  });
  for (auto& p : P) p->o.stop = nullptr;
  return first;
}
constexpr double STARTS[] = {1, 10, 0.1, 100, 3, 0.3, 30, 0.03};  // barrier parameters, relative to the usual one
inline Trial race_from(vector<std::unique_ptr<Ipm>>& P, const Spec& s, const State& x, double mu) {
  vector<Trial> r(std::size(STARTS));
  const int k = race(P, (int)r.size(), [&](int k, int w) {
    r[k] = solve_from(*P[w], s, x, mu * STARTS[k], 0, 1);
    return r[k].status == 0;
  });
  return k < 0 ? solve_from(*P[0], s, x, mu, 0) : std::move(r[k]);
}
// Rounds in several ways at the same time and takes the best by its exact score. y brings the steps to start from.
struct Rounded {
  Trial t;
  Spec s;
  Sol y;
  Score e;
  double value = -1e300;  // the score, with the value after an outage if s has it
  int way = -1;
};
inline Rounded round_all(const Net& N, vector<std::unique_ptr<Ipm>>& P, const Spec& s, const Trial& x, const Sol& y,
                         const State& from, const Sol* base, int verbose = 0) {
  constexpr int W = 6;
  const double keep[W] = {-1, 0, 1e1, 1e2, 1, 1e1}, share[W] = {0, 1, 1, 1, 1, 0.4};
  vector<Rounded> r(W);
  bool any = false;
  for (auto& b : N.br) any |= b.nst > 0;
  parallel((int)P.size(), any ? W : 1, [&](int k, int w) {
    Rounded& a = r[k];
    const auto t0 = Clock::now();
    a.s = s;
    a.y = y;
    a.way = k;
    a.t = keep[k] < 0 ? round_shunts(N, *P[w], a.s, from, a.y) : round_controls(N, *P[w], a.s, x, a.y, keep[k], share[k]);
    if (a.t.status == 9 || a.t.x.v.empty()) return;
    a.y = finish(N, a.s, a.t.x, a.y);
    a.e = score(N, a.y, -1, base);
    a.value = a.e.z + future_part(N, s, a.y) * N.dt[0];
    if (verbose) std::printf("   way %d: status %d, score %.2f, %.1f s\n", k, a.t.status, a.e.z, since(t0));
  });
  int b = -1;
  for (int k = 0; k < W; ++k)
    if (!r[k].y.v.empty() && r[k].e.viol < 1e-6 && (b < 0 || r[k].value > r[b].value)) b = k;
  if (b < 0) return Rounded();
  return std::move(r[b]);
}
// What starting or stopping a unit is worth in one state of the grid
struct Choice {
  const Net& N;
  const Sol* base;  // null: this is the base case
  int c;
  double h;  // hours that a decision counts: the base case and all outages, or the outages
  Choice(const Net& n, const Sol* b) : N(n), base(b), c(b != nullptr), h(b ? n.dt[1] : n.dt[0] + n.dt[1]) {}
  bool was(int j) const { return base ? base->on[j] : N.gen[j].on0; }
  double before(int j) const { return base ? base->p[j] : N.gen[j].p0; }
  bool may_change(int j, bool on) const {  // from the state on
    const Gen& g = N.gen[j];
    if (on != was(j)) return true;                    // back to where it was
    if (base && base->on[j] != g.on0) return false;  // started or stopped in the base case already
    return on ? g.sd[c] : g.su[c];
  }
  // most that unit j can earn per decision at the prices of x, its fixed costs included
  double profit(int j, const State& x, double* pbest = nullptr) const {
    const Gen& g = N.gen[j];
    double lo, hi;
    if (!gen_range(g, c, was(j), before(j), lo, hi)) return -1e300;
    const double lp = x.lp[g.bus], lq = x.lq[g.bus];
    double at = 0, p = lo;
    for (size_t k = 0; k < g.blk.size(); ++k) {
      const double e = k + 1 == g.blk.size() ? 1e9 : at + g.blk[k].w;
      if (g.blk[k].c < lp) p = std::max(p, std::min(hi, e));
      at = e;
    }
    if (pbest) *pbest = p;
    const double e = lp * p - cost_up(g.blk, p) + std::max(lq * g.ql, lq * g.qh) - g.con;
    return e * h - (was(j) ? 0 : g.csu) + (was(j) ? g.csd : 0);
  }
  // what a change of unit j from the state on would gain at the prices of x
  double gain(int j, bool on, const State& x) const {
    if (!may_change(j, on)) return -1e300;
    const double p = profit(j, x);
    return on ? -p : p;
  }
  void set(Spec& q, int j, bool on) const {
    q.on[j] = on;
    q.plo[j] = q.phi[j] = 0;
    if (on) gen_range(N.gen[j], c, was(j), before(j), q.plo[j], q.phi[j]);
  }
};
struct Commit : Choice {
  vector<std::unique_ptr<Ipm>>& P;
  int threads, verbose = 1;
  Clock::time_point t0 = Clock::now(), until = Clock::time_point::max();
  Spec s;
  Trial best;
  double total = 0;  // objective of best with all costs
  int solves = 0;
  double slow = 0;  // stops when a round gains less than this share
  Effort effort;
  vector<double> skip;  // gains that a trial of this unit alone has refuted

  Commit(const Net& n, vector<std::unique_ptr<Ipm>>& p, const Sol* b = nullptr)
      : Choice(n, b), P(p), threads((int)p.size()) {}
  double fixed(const vector<char>& on) const {
    double f = 0;
    for (size_t j = 0; j < N.gen.size(); ++j) {
      const Gen& g = N.gen[j];
      if (on[j]) f += g.con * h;
      if (on[j] && !was(j)) f += g.csu;
      if (!on[j] && was(j)) f += g.csd;
    }
    return f;
  }
  void run(const Spec& start, const Trial& first) {
    s = start;
    best = first;
    total = best.status ? -1e300 : best.value * h - fixed(s.on);  // without a solution its prices still help
    skip.assign(N.gen.size(), 0.0);
    effort.cap = std::min(300, std::max(100, first.iters));
    for (int round = 0; round < 60; ++round) {
      if (Clock::now() > until) break;
      vector<std::pair<double, int>> cd;
      const double least = (best.status ? 0 : 1e-7 * std::fabs(total)) + 1e-3;
      for (size_t j = 0; j < N.gen.size(); ++j) {
        const bool on = s.on[j];
        if (!may_change((int)j, on)) continue;
        const double e = profit((int)j, best.x), gain = on ? -e : e;
        if (gain > least && gain > 1.2 * skip[j]) cd.push_back({-gain, (int)j});
      }
      if (cd.empty()) break;
      std::sort(cd.begin(), cd.end());
      const int n = (int)cd.size();
      // the first n, n/2, n/4 ... candidates, then single ones
      vector<vector<int>> jobs;
      for (int m = n; m > 1 && (int)jobs.size() < std::max(threads - 2, threads * 3 / 4); m = std::max(1, (int)(m * (threads > 16 ? 0.8 : 0.6)))) {
        vector<int> v;
        for (int k = 0; k < m; ++k) v.push_back(cd[k].second);
        jobs.push_back(v);
      }
      const size_t batches = jobs.size();
      for (int k = 0; k < n && (int)jobs.size() < threads; ++k) jobs.push_back({cd[k].second});
      vector<Trial> r(jobs.size());
      vector<double> val(jobs.size());
      vector<Spec> q(jobs.size(), s);
      trials(P, (int)jobs.size(), [&](int a, int w) {
        for (int j : jobs[a]) set(q[a], j, !s.on[j]);
        r[a] = solve_from(*P[w], q[a], best.x, effort.mu, 0, 1);
        val[a] = r[a].status ? -1e300 : r[a].value * h - fixed(q[a].on);
      }, effort.cap);
      solves += (int)jobs.size();
      int w = -1, ok = 0;
      vector<int> it;
      for (size_t a = 0; a < jobs.size(); ++a) {
        if (val[a] > (w < 0 ? total : val[w])) w = (int)a;
        if (r[a].status == 0) it.push_back(r[a].iters);
      }
      ok = (int)it.size();
      const bool enough = effort.learn(it, jobs.size());
      if (enough) for (size_t a = batches; a < jobs.size(); ++a)
        if (val[a] <= total && (r[a].status == 0 || w < 0)) skip[jobs[a][0]] = -cd[a - batches].first;
      // a small batch that fails: its units cannot all be worth it
      if (w < 0 && enough)
        for (size_t a = 0; a < batches; ++a)
          if (jobs[a].size() <= 3)
            for (int j : jobs[a]) skip[j] = std::max(skip[j], 0.5 * profit(j, best.x) * (s.on[j] ? -1 : 1));
      if (verbose)
        std::printf("  %6.1f s  %4d candidates, largest gain %.0f: %s %zu units, objective %.2f (%d of %zu trials)\n", since(t0), n, -cd[0].first,
                    w < 0 ? "none of" : "change", w < 0 ? jobs.size() : jobs[w].size(), w < 0 ? total : val[w], ok, jobs.size());
      std::fflush(stdout);
      if (w >= 0) {
        const double more = val[w] - total;
        s = q[w];
        best = std::move(r[w]);
        total = val[w];
        if (more < slow * std::fabs(total)) break;
      }
    }
  }
};
}  // namespace flex
