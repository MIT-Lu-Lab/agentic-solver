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

// Better steps of transformers and shunts than rounding gives: the prices of a solution tell what one step up or down is
// worth at most, trials in parallel tell what it is worth, and everything that paid alone is tried together.
#pragma once
#include <random>
#include <set>

#include "commit.hpp"
#include "lines.hpp"

namespace flex {
// One step up or down of a transformer or shunt, or of all transformers between the same two buses
struct Controls {
  const Net& N;
  vector<vector<int>> side;  // transformers between the same two buses
  struct Move {
    double gain;
    int j, d;  // branch, shunt after the branches, or group after the shunts; steps up or down
    int id() const { return 2 * j + (d > 0); }
  };
  explicit Controls(const Net& n) : N(n) {
    std::map<std::array<int, 3>, vector<int>> m;
    for (int j = 0; j < (int)N.br.size(); ++j)
      if (N.br[j].type && N.br[j].nst) m[{N.br[j].f, N.br[j].t, N.br[j].type}].push_back(j);
    for (auto& e : m)
      if (e.second.size() > 1) side.push_back(e.second);
  }
  size_t ids() const { return 2 * (N.br.size() + N.sh.size() + side.size()); }
  // dollars per hour per unit of the ratio or phase of branch j
  double slope(int j, int st, const State& x) const {
    const Branch& b = N.br[j];
    const double e = 1e-5;
    auto at = [&](double u) {
      double f[4];
      branch_flow(b, u, x.v[b.f], x.v[b.t], x.th[b.f], x.th[b.t], f);
      double r = -(x.lp[b.f] * f[0] + x.lq[b.f] * f[1] + x.lp[b.t] * f[2] + x.lq[b.t] * f[3]);
      if (!x.ly.empty()) r -= x.ly[2 * j] * std::hypot(f[0], f[1]) + x.ly[2 * j + 1] * std::hypot(f[2], f[3]);
      return r;
    };
    const double u = b.at(st);
    return (at(u + e) - at(u - e)) / (2 * e);
  }
  // the steps that are worth more than least at the prices of x, the best first; skip: gains that a trial has refuted
  vector<Move> list(const vector<char>& sw, const Sol& y, const State& x, double least, const vector<double>& skip) const {
    vector<Move> cd;
    const int nb = (int)N.br.size(), nh = (int)N.sh.size();
    auto add = [&](int j, double up, double down) {  // gains of one step up and one step down
      const Move m{std::max(up, down), j, up > down ? 1 : -1};
      if (m.gain > least && m.gain > 1.2 * skip[m.id()]) cd.push_back(m);
    };
    vector<double> sl(nb, 0.0);
    for (int j = 0; j < nb; ++j)
      if (N.br[j].type && N.br[j].nst && sw[j]) {
        const int k = y.st[j], m = N.br[j].nst;
        sl[j] = slope(j, k, x) * N.br[j].step;
        add(j, k < m ? sl[j] : -1, k > -m ? -sl[j] : -1);
      }
    for (int h = 0; h < nh; ++h) {
      const auto& C = N.sh[h].comb;
      const int i = N.sh[h].bus, k = y.sh[h];
      const double p = x.lq[i] * x.v[i] * x.v[i];
      add(nb + h, k + 1 < (int)C.size() ? p * (C[k + 1].first - C[k].first) : -1, k > 0 ? -p * (C[k].first - C[k - 1].first) : -1);
    }
    for (size_t g = 0; g < side.size(); ++g) {
      double e = 0;
      for (int j : side[g]) e += sl[j];
      add(nb + nh + (int)g, e, -e);
    }
    std::sort(cd.begin(), cd.end(), [](const Move& a, const Move& b) { return a.gain > b.gain; });
    return cd;
  }
  bool apply(const vector<char>& sw, Sol& z, const Move& m) const {
    const int nb = (int)N.br.size(), nh = (int)N.sh.size();
    auto turn = [&](int j) {
      const int k = z.st[j] + m.d;
      if (std::abs(k) > N.br[j].nst) return false;
      z.st[j] = k;
      return true;
    };
    if (m.j < nb) return turn(m.j);
    if (m.j < nb + nh) {
      const int k = z.sh[m.j - nb] + m.d;
      if (k < 0 || k >= (int)N.sh[m.j - nb].comb.size()) return false;
      z.sh[m.j - nb] = k;
      return true;
    }
    bool any = false;
    for (int j : side[m.j - nb - nh])
      if (sw[j]) any |= turn(j);
    return any;
  }
};
struct Steps : Controls {
  vector<std::unique_ptr<Ipm>>& P;
  Clock::time_point t0 = Clock::now(), until = Clock::time_point::max();
  int verbose = 1;
  Spec s;     // controls fixed at the steps in y
  Sol y;
  Trial best;
  double mu = 1e-2;
  int solves = 0;

  Steps(const Net& n, vector<std::unique_ptr<Ipm>>& p) : Controls(n), P(p) {}
  // Goes on from a rounded solution; the result is at least as good by its exact score
  void improve(Rounded& r, const Sol* base) {
    s = r.s;
    y = r.y;
    best = r.t;
    run();
    regions();
    if (!solves) return;
    Rounded q;
    q.s = s;
    q.t = solve_from(*P[0], s, best.x, 1e-2);
    if (q.t.status) q.t = best;
    q.y = finish(N, s, q.t.x, y);
    q.e = score(N, q.y, -1, base);
    q.value = q.e.z + future_part(N, s, q.y) * N.dt[0];
    q.way = r.way;
    if (q.e.viol < 1e-6 && q.value > r.value) r = std::move(q);
  }
  // Region by region: some controls close to each other are free again and get rounded anew while all others keep their
  // steps. The relaxation shows first whether a region can gain anything. Gains in different regions are put together.
  void regions(int patience = 4) {
    const int threads = (int)P.size(), nb = (int)N.bus.size(), nh = (int)N.sh.size();
    vector<vector<int>> at(nb), next(nb);  // controls at a bus (shunts after the branches), neighbors
    vector<int> centers;
    for (int j = 0; j < (int)N.br.size(); ++j) {
      const Branch& b = N.br[j];
      if (!s.sw[j]) continue;
      next[b.f].push_back(b.t);
      next[b.t].push_back(b.f);
      if (b.type && b.nst) at[b.f].push_back(j), centers.push_back(b.f);
    }
    for (int h = 0; h < nh; ++h)
      if (N.sh[h].comb.size() > 1) at[N.sh[h].bus].push_back((int)N.br.size() + h), centers.push_back(N.sh[h].bus);
    if (centers.empty()) return;
    const Spec wide = free_spec(N, -1, nullptr);
    std::mt19937 rng(1);
    std::shuffle(centers.begin(), centers.end(), rng);
    struct Change {
      double gain;
      vector<std::pair<int, int>> to;  // control, step
    };
    vector<Change> good;
    size_t turn = 0;
    int size = 8, idle = 0;
    while (Clock::now() < until && idle < patience) {
      vector<int> parts;  // jobs that put the first so many changes together
      for (double f : {1., 0.6, 0.3})
        if (const int m = (int)std::ceil(f * good.size()); m > 1 && (parts.empty() || m < parts.back())) parts.push_back(m);
      const int batches = (int)parts.size(), n = std::max(threads, batches + 1);
      vector<Trial> r(n);
      vector<Sol> z(n, y);
      vector<Spec> q(n, s);
      vector<char> hope(n, 0);
      vector<int> center(n);
      for (int a = batches; a < n; ++a) center[a] = centers[turn++ % centers.size()];
      const double now = best.value, least = 1e-7 * std::fabs(now);
      trials(P, n, [&](int a, int w) {
        if (a < batches) {
          for (int k = parts[a]; k-- > 0;)  // the best last: they win where two change the same
            for (auto& c : good[k].to) (c.first < (int)N.br.size() ? z[a].st[c.first] : z[a].sh[c.first - N.br.size()]) = c.second;
          fix_controls(N, z[a], q[a]);
          r[a] = solve_from(*P[w], q[a], best.x, mu, 0, 2);
          return;
        }
        std::set<int> seen{center[a]};
        vector<int> todo{center[a]};
        const int most = size << (a % 4);
        int have = 0;
        Spec g = s;
        for (size_t k = 0; k < todo.size() && have < most; ++k) {
          const int i = todo[k];
          for (int c : at[i]) {
            ++have;
            if (c < (int)N.br.size()) {
              g.ulo[c] = wide.ulo[c];
              g.uhi[c] = wide.uhi[c];
            } else {
              g.blo[i] = wide.blo[i];
              g.bhi[i] = wide.bhi[i];
            }
          }
          for (int o : next[i])
            if (seen.insert(o).second) todo.push_back(o);
        }
        Trial x = solve_from(*P[w], g, best.x, mu, 0, 2);
        if (x.status || x.value < now + 2 * least) return;
        hope[a] = 1;
        r[a] = round_controls(N, *P[w], g, x, z[a], 0, 0.6);
        q[a] = std::move(g);
      });
      solves += n;
      int w = -1, tried = 0;
      auto val = [&](int a) { return r[a].status ? -1e300 : r[a].value; };
      for (int a = 0; a < n; ++a) {
        if (val(a) > (w < 0 ? now + least : val(w))) w = a;
        tried += hope[a];
      }
      good.clear();
      for (int a = batches; a < n; ++a)
        if (a != w && val(a) > now + least) {
          Change c{val(a) - now, {}};
          for (int j = 0; j < (int)N.br.size(); ++j)
            if (z[a].st[j] != y.st[j]) c.to.push_back({j, z[a].st[j]});
          for (int h = 0; h < nh; ++h)
            if (z[a].sh[h] != y.sh[h]) c.to.push_back({(int)N.br.size() + h, z[a].sh[h]});
          good.push_back(std::move(c));
        }
      std::sort(good.begin(), good.end(), [](const Change& a, const Change& b) { return a.gain > b.gain; });
      if (verbose)
        std::printf("  %6.1f s  regions of %d to %d controls: %s, %.2f (%d of %d can gain, %zu more did)\n", since(t0), size, 8 * size,
                    w < 0 ? "none" : w < batches ? "several together" : "one", w < 0 ? now : val(w), tried, n - batches, good.size());
      std::fflush(stdout);
      if (w < 0) {
        ++idle;
        continue;
      }
      idle = val(w) - now > 1e-6 * std::fabs(now) ? 0 : idle + 1;
      s = std::move(q[w]);
      y = std::move(z[w]);
      best = std::move(r[w]);
    }
  }
  void run(int rounds = 400) {
    const int threads = (int)P.size();
    vector<double> skip(ids(), 0.0);
    vector<Move> good;
    int idle = 0;
    for (int round = 0; round < rounds && Clock::now() < until; ++round) {
      const State& x = best.x;
      const double least = 1e-7 * std::fabs(best.value);
      const vector<Move> cd = list(s.sw, y, x, least, skip);
      if (cd.empty()) break;
      vector<vector<Move>> jobs;
      for (double f : {1., 0.7, 0.4, 0.2})
        if (const size_t m = std::ceil(f * good.size()); m > 1 && (jobs.empty() || m < jobs.back().size())) jobs.push_back({good.begin(), good.begin() + m});
      const size_t batches = jobs.size();
      size_t next = 0;
      while (next < cd.size() && (int)jobs.size() < std::max(threads, (int)batches + 1)) jobs.push_back({cd[next++]});
      vector<Trial> r(jobs.size());
      vector<Spec> q(jobs.size(), s);
      vector<Sol> z(jobs.size(), y);
      trials(P, (int)jobs.size(), [&](int a, int w) {
        for (auto& m : jobs[a]) apply(s.sw, z[a], m);
        fix_controls(N, z[a], q[a]);
        r[a] = solve_from(*P[w], q[a], x, mu, 0, 2);
      });
      solves += (int)jobs.size();
      int w = -1, ok = 0;
      const double now = best.value;
      auto val = [&](size_t a) { return r[a].status ? -1e300 : r[a].value; };
      for (size_t a = 0; a < jobs.size(); ++a) {
        if (val(a) > (w < 0 ? now + 1e-9 * std::fabs(now) : val(w))) w = (int)a;
        ok += r[a].status == 0;
      }
      good.clear();
      for (size_t a = batches; a < jobs.size(); ++a) {
        const Move& m = jobs[a][0];
        if (val(a) <= now + least) skip[m.id()] = m.gain;
        else if ((int)a != w)
          good.push_back({val(a) - now, m.j, m.d});
      }
      std::sort(good.begin(), good.end(), [](const Move& a, const Move& b) { return a.gain > b.gain; });
      if (verbose)
        std::printf("  %6.1f s  %4zu steps, largest gain %.0f: %s %zu, %.2f (%d of %zu trials, %zu good)\n", since(t0), cd.size(), cd[0].gain,
                    w < 0 ? "none of" : "take", w < 0 ? jobs.size() : jobs[w].size(), w < 0 ? now : val(w), ok, jobs.size(), good.size());
      if (w >= 0) {
        idle = val(w) - now > 1e-7 * std::fabs(now) ? 0 : idle + 1;
        s = std::move(q[w]);
        y = std::move(z[w]);
        best = std::move(r[w]);
      } else
        ++idle;
      if (idle > 8 || (w < 0 && next == cd.size())) break;
    }
  }
};
}  // namespace flex
