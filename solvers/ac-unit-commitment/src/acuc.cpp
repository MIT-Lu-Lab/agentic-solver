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

// Multi-period AC unit commitment with switchable shunts, reserves and N-1 security (GO Competition Challenge 3,
// arXiv 2411.12033), built on the interior-point method of opf.hpp.
//   acuc problem.json solution.json [--time=s] [--threads=n] [--rounds=n] [--gap=x] [--verbose=n] [--trace=t]
#include <omp.h>

#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>

#include "sched.hpp"

namespace uc {
struct Param {
  // command line
  double time = 600;  // wall-clock limit in seconds
  int threads = 0;    // 0: all cores
  int rounds = 1000;  // improvement rounds at most
  int verbose = 1;    // 0: result only, 1: one line per step, 2: details
  int trace = -1;     // period whose iterations are printed when verbose > 1
  double gap = 1e-6;  // relative accuracy of every period
  // grid of one period
  IpmOpt ipm;
  double mu = 1e-2;    // barrier parameter of a warm start
  double muhot = 100;  // barrier parameter of the second kind of cold start, the first one has 1
  int coldat = 15;     // more changes of status than this since the last solution: cold start
  int warmit = 80;     // iterations before a warm start is given up
  int hugeit = 130;    // the same for the relaxation of networks above 10,000 buses
  double smooth = 5;   // price range over which supply curves are averaged for the price responses
  // reserves
  double soft = 0.3;      // a surplus loses its value over this share of the requirement ...
  double softfall = 0.7;  // ... which shrinks by this factor per round
  double capshare = 0.3;  // the largest units pay for the reserves they call for if they owe at least this share
  int capsrest = 3;       // rounds without joint changes of the largest units after a successful one
  // outages, per period
  int groups = 8;       // outages modelled
  int maxrows = 120;    // overloads modelled
  double still = 5e-3;  // change of a flow (p.u.) that calls for new rows
  double quiet = 2e-8;  // relative gain below which a period keeps its rows
  // search
  int passes = 3;           // schedules made before the first complete solution
  int hugedev = 1200;       // devices looked at per round, networks above 10,000 buses
  int early = 2;            // round after which the search begins again with the outages found so far ...
  double earlymax = 10000;  // ... on networks up to this number of buses
  int patience = 8;         // rounds without success before a restart
  int kicks = 16;           // restarts without success before the end
  int sw = 12;              // line switches tried at a time
  double pairtime = 0.02;   // share of the time limit for one search for pairs
};

struct Driver {
  Problem P;
  std::unique_ptr<Security> sec;
  Param o;
  int T = 0, nd = 0, nb = 0, nl = 0;
  Clock::time_point t0 = Clock::now();
  Plan pl;
  vector<Spec> spec;
  vector<State> st;
  vector<std::unique_ptr<Opf>> opf;
  vector<char> on;
  Security::Factors fac;
  bool fixb = false;
  vector<double> bfix;
  vector<int> step;
  struct Cuts {
    vector<CtgRow> rows;
    vector<int> gk;
    vector<Curve> curve;
    vector<double> flow, dc, shift;
  };
  vector<Cuts> cuts;
  vector<double> ybus;  // ybus: outage cost of an injection [bus * T + t]
  vector<char> ramped;
  // price response between the buses with devices that may change
  vector<int> gbus, gix;
  vector<vector<float>> G;
  vector<char> cand;
  vector<std::array<double, 2>> wcost, ccost[2];
  vector<double> wlo, whi;  // windows that keep the ramp limits
  Solution best;
  Score bestz;
  double bz = -1e18;
  double clock() const { return since(t0); }
  // ---- the best solution goes to disk whenever it improves, so that stopping the program at any time leaves a result
  std::string file;
  std::future<void> writer;
  double written = -1e18;
  bool wrote = true;
  // The run ends at the time limit whatever the threads are doing: the best solution is on disk as soon as it is found.
  std::mutex guard;
  void finish() {
    std::lock_guard<std::mutex> l(guard);
    save_best(true);
    if (writer.valid()) writer.get();
    bestz.print();
    std::printf(wrote ? "FINAL z %.6f time %.3f\n" : "cannot write the solution\n", bz, clock());
    std::fflush(stdout);
    std::_Exit(wrote ? 0 : 1);
  }
  void watch() {
    std::thread([this] {
      for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (clock() > o.time && bz > -1e18) finish();
      }
    }).detach();
  }
  void save_best(bool last = false) {
    if (file.empty() || bz <= written) return;
    if (writer.valid()) {
      if (!last && writer.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
      writer.get();
      if (bz <= written) return;
    }
    written = bz;
    writer = std::async(std::launch::async, [this, S = best] {
      const std::string tmp = file + ".part";
      wrote = S.write(P, tmp.c_str()) && std::rename(tmp.c_str(), file.c_str()) == 0;
    });
    if (last) writer.get();
  }
  Clock::time_point stop = Clock::time_point::max();
  bool late() const { return Clock::now() > stop; }
  template <class... A>
  void log(const char* f, A... a) const {
    if (o.verbose) {
      std::printf("[%8.2f] ", clock());
      std::printf(f, a...);
      std::printf("\n");
      std::fflush(stdout);
    }
  }

  void init(const char* fn) {
    P.read(fn);
    T = P.T;
    nd = (int)P.dev.size();
    nb = (int)P.bus.size();
    nl = (int)P.br.size();
    sec = std::make_unique<Security>(P);
    on.resize(nl);
    for (int k = 0; k < nl; ++k) on[k] = (char)P.br[k].on0;
    pl.init(P);
    spec.resize(T);
    st.resize(T);
    opf.resize(T);
    cuts.resize(T);
    for (int t = 0; t < T; ++t) {
      first_state(P, st[t]);
      opf[t] = std::make_unique<Opf>(P);
      opf[t]->o = o.ipm;
      opf[t]->o.cap = 1000;
    }
    wcost.assign(T, {-1.0, -1.0});
    for (auto& c : ccost) c.assign(T, {-1.0, -1.0});
    solved.assign(T, 0);
    log("read %d buses, %d branches, %d devices, %d periods, %zu outages", nb, nl, nd, T, P.ctg.size());
  }
  // cost of the fixed part, so that the sums can be compared with the score
  double base_value(const Spec& s) const {
    double v = 0;
    for (int j = 0; j < nd; ++j) {
      const double p = s.mode[j] ? s.lo[j] : s.fix[j];
      if (p > 0) v += (P.dev[j].pr ? 1 : -1) * P.energy(j, s.t, p);
      if (s.mode[j] == 1) v += P.dev[j].con;
    }
    return v;
  }
  // ---- grids of the given periods, in parallel
  struct Swept {
    double obj = 0;
    int iters = 0, bad = 0, n = 0;
    double time = 0;
  };
  vector<vector<signed char>> ulast;  // status of the devices in the last solution of each period
  bool ownu = false;                  // relaxed units with a status of their own
  vector<char> chill;                 // periods whose last state is no good start: begin cold
  // rough: a shortage of reserves is not worked out in full, only its price is passed on; for a schedule that is going
  // to change anyway
  vector<char> poor;  // [t]: the last relaxation stopped far from a solution
  // Prices of the reserves from the relaxation; a period without a usable solution takes those of the nearest one that
  // has it.
  void prices() {
    worth.resize(T);
    for (int t = 0; t < T; ++t) {
      int b = -1;
      for (int s = 0; s < T; ++s)
        if (!poor[s] && (b < 0 || std::abs(s - t) < std::abs(b - t))) b = s;
      if (b >= 0)
        worth[t] = st[b].pi;
      else if (worth[t].empty())
        worth[t].assign(6 * P.pz.size(), 0.0);
    }
  }
  Swept sweep(const vector<int>& ts, bool relax, double mu0, double gap, int maxit = 150, bool rough = false) {
    chill.resize(T, 0);
    ulast.resize(T);
    poor.resize(T, 0);
    const bool huge = nb > 10000;
    const int warmit =
        huge ? std::max(o.warmit, 130) : o.warmit;  // huge networks: a cold start costs as much as a long warm one
    const auto a = Clock::now();
    vector<int> ord = ts;
    vector<double> ob(T, 0.0);
    vector<int> it(T, 0), bad(T, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < (int)ord.size(); ++q) {
      const int t = ord[q];
      Opf& f = *opf[t];
      Spec& s = spec[t];
      f.o.mu0 = mu0;
      f.o.gap = gap;
      f.o.max_iter = maxit;
      f.o.push = 1e-3;
      f.o.until = stop;
      f.o.verbose = t == o.trace ? o.verbose : 0;
      make_spec(P, pl, t, relax, s, nullptr, ownu);
      if (!relax && !wlo.empty())
        for (int j = 0; j < nd; ++j)
          if (ramped[j] && s.mode[j] && (wlo[P.at(j, t)] > s.lo[j] || whi[P.at(j, t)] < s.hi[j]))
            window(s, j, wlo[P.at(j, t)], whi[P.at(j, t)]);
      if (fixb)
        for (int i = 0; i < nb; ++i) s.blo[i] = s.bhi[i] = bfix[(size_t)i * T + t];
      s.rows = cuts[t].rows;
      s.gk = cuts[t].gk;
      s.curve = cuts[t].curve;
      s.flowcost = cuts[t].flow;
      s.dccost = cuts[t].dc;
      s.tacost = cuts[t].shift;
      if (ybus.empty())
        s.pc.clear();
      else {
        s.pc.resize(nd);
        for (int j = 0; j < nd; ++j) s.pc[j] = (P.dev[j].pr ? 1 : -1) * ybus[(size_t)P.dev[j].bus * T + t];
      }
      s.cmean = P.cs / std::max<size_t>(1, P.ctg.size());
      s.zone.resize(P.pz.size());
      for (size_t z = 0; z < P.pz.size(); ++z) s.zone[z] = zon[z * T + t];
      f.network(on);
      auto& cc = ccost[relax ? 1 : 0][t];
      int arm = -1;
      // cold starts from two barrier parameters: the small one is faster on most grids, on others it takes hundreds of
      // iterations. The one that was better in this period is used again
      auto fresh = [&](int k) {
        arm = k;
        State c;
        first_state(P, c);
        f.o.mu0 = k ? o.muhot : 1;
        f.cold(s, c);
        f.load(s, c);
        f.o.giveup = cc[k ^ 1] < 0 && o.muhot > 1 && !(relax && huge) ? 70 : 1 << 30;
        f.o.max_iter = cc[k ^ 1] < 0 || relax ? maxit : std::max(maxit, 250);
        const int q = f.solve();
        f.o.giveup = 1 << 30;
        f.o.max_iter = maxit;
        cc[k] = f.iters + (q && !f.usable() ? 1000 : 0);
        return q;
      };
      auto choice = [&] {
        return o.muhot <= 1             ? 0
               : cc[0] < 0 && cc[1] < 0 ? (huge ? 1 : 0)
               : cc[1] < 0              ? cc[0] > 75
               : cc[0] < 0              ? cc[1] < 200
                                        : cc[1] < cc[0];
      };
      int r = 0, lost = 0;
      bool capped = false;
      const auto ts0 = Clock::now();
      auto tell = [&](const char* w) {
        if (o.verbose > 1) {
          std::printf("   t %d %s: status %d, %d iterations (%d before), obj %.6e, short %.2e, border %d, %.1f s\n", t,
                      w, r, f.iters, f.npre, f.obj / f.fs, f.capped(), f.nB, since(ts0));
          std::fflush(stdout);
        }
      };
      int moved = 0;
      {
        auto& U = ulast[t];
        if (U.empty()) U.assign(nd, 2);
        for (int j = 0; j < nd; ++j) {
          const signed char v = pl.u[P.at(j, t)];
          moved += U[j] != 2 && U[j] != v;
          U[j] = v;
        }
      }
      if (st[t].ok && !relax && moved > o.coldat) {
        chill[t] = 1;
      }
      if (st[t].ok && chill[t]) {
        r = fresh(choice());
        tell("cold first");
        if (r && f.usable()) r = 0;
        // two kinds of warm starts, with and without a dispatch before the grid: what was faster in this period is used
        // again
      } else if (st[t].ok) {
        std::array<double, 2>& w = wcost[t];
        int k = w[0] < 0 ? nb > 10000 : w[1] < 0 ? w[0] > 30 : w[1] < w[0];
        const double m0 = f.o.mu0;
        for (int q = 0; q < 2; ++q, k ^= 1) {
          f.o.mu0 = m0;
          f.o.always = k;
          f.o.max_iter = relax ? maxit : std::min(maxit, warmit);
          f.load(s, st[t]);
          r = f.solve();
          f.o.max_iter = maxit;
          if (f.nB) w[k] = f.iters + 0.4 * f.npre + (r ? f.usable() ? 100 : 1e3 : 0);
          tell(k ? "warm+" : "warm");
          if (r && f.usable()) r = 0;
          if (r == 0 || relax || !f.nB || r == 1 || late()) break;
          lost += f.iters;
        }
        f.o.always = 0;
      } else {
        r = fresh(choice());
        if (r && f.usable()) r = 0;
      }
      for (int q = 0; q < 2 && r != 0 && !(relax && (huge || (r == 1 && f.pr_ < 1e-3))) && !late(); ++q) {
        const int k = arm < 0 ? choice() : arm ^ 1;
        if (q && arm >= 0 && cc[k] >= 0) break;
        const int i1 = f.iters;
        r = fresh(k);
        tell(k ? "cold, large mu" : "cold");
        if (r && f.usable()) r = 0;
        f.iters += i1;
      }
      int n = f.iters + lost;
      if (!(r != 0 && late() && !relax && st[t].ok))
        f.save(st[t]);  // if cut off by the deadline, what was there before is better
      chill[t] = 0;
      // shortage prices are capped at first; that changes nothing unless a shortage stays at the cap
      if (rough && r == 0 && f.capped() > 1e-7) {
        f.real_prices(st[t]);
        chill[t] = 1;
        capped = true;
      }
      while (!rough && r == 0 && f.o.cap < 1e9 && f.capped() > 1e-7 && !late()) {
        f.o.cap *= 10;
        f.o.mu0 = std::max(mu0, 0.1);
        if (huge)
          r = 6;
        else {
          f.o.max_iter = std::min(maxit, warmit);
          f.load(s, st[t]);
          r = f.solve();
          f.o.max_iter = maxit;
          tell("higher cap");
          n += f.iters;
        }
        if (r && (huge || !f.usable()) && !late()) {
          r = fresh(choice());
          tell("higher cap, cold");
          n += f.iters;
        }
        if (r && f.usable()) r = 0;
        f.save(st[t]);
      }
      poor[t] = r != 0 && !(f.pr_ < 1e-3 && std::isfinite(f.obj));
      bad[t] = r != 0;
      it[t] = n;
      solved[t] = r == 0 && !relax && !capped ? number(t) : 0;
      ob[t] = f.obj / f.fs + base_value(s);
    }
    Swept r;
    for (int t : ts) {
      r.obj -= P.dt[t] * ob[t];
      r.iters += it[t];
      r.bad += bad[t];
    }
    r.time = since(a);
    return r;
  }
  vector<int> all() const {
    vector<int> v(T);
    std::iota(v.begin(), v.end(), 0);
    return v;
  }
  void window(Spec& s, int j, double lo,
              double hi) const {  // narrow the range of p of one device; its cost pieces follow
    const double l0 = s.lo[j], h0 = s.hi[j];
    lo = std::min(std::max(lo, l0), h0);
    hi = std::max(std::min(hi, h0), lo);
    double x = l0;
    for (int k = s.bp[j]; k < s.bp[j + 1]; ++k) {
      const double e = x + s.blk[k].w, a = std::min(std::max(x, lo), hi), b = std::min(std::max(e, lo), hi);
      x = e;
      s.blk[k].w = std::max(b - a, 1e-12);
    }
    s.lo[j] = lo;
    s.hi[j] = hi;
  }
  // ---- prices as one device sees them
  vector<Market> mk;
  vector<vector<float>> com;
  vector<double> Xs;  // Xs: injections so far as they count at each bus [gbus * T + t]
  void build_market(int t) {
    Market& m = mk[t];
    m.up.clear();
    m.dn.clear();
    m.cap = P.cp;
    const Spec& s = spec[t];
    for (int j = 0; j < nd; ++j)
      if (s.mode[j] && s.hi[j] - s.lo[j] > 1e-7)
        bids(m, j, t, s.lo[j], s.hi[j], st[t].p[j],
             st[t].ld[P.dev[j].bus] - st[t].own[j] - (ybus.empty() ? 0 : ybus[(size_t)P.dev[j].bus * T + t]));
    m.finish();
  }
  void bids(Market& m, int j, int t, double lo, double hi, double p, double l) const {
    const size_t i = P.at(j, t);
    const bool pr = P.dev[j].pr;
    double x = 0;
    for (int k = P.bp[i]; k < P.bp[i + 1] && x < hi; ++k) {
      const double a = std::max(x, lo), b = std::min(x + P.blk[k].w, hi);
      x += P.blk[k].w;
      if (b <= a) continue;
      const double in = std::min(std::max(p - a, 0.0), b - a), out = b - a - in, d = P.blk[k].c - l;
      const double more = pr ? out : in, less = pr ? in : out;
      if (more > 1e-7) m.up.push_back({std::max(d, 0.0), more, j});
      if (less > 1e-7) m.dn.push_back({std::min(d, 0.0), less, j});
    }
  }
  // Supply curve of the others as seen by each device in question: bids count as far as their bus feels an injection at
  // the device
  vector<vector<Market>> own;
  vector<int> dix, ddev;  // own[t][dix[j]]
  void curve(int t, int j, const vector<float>& g, double c, Market& o_) const {
    o_.up.clear();
    o_.dn.clear();
    o_.seen = 0;
    o_.cap = P.cp;
    double big = 0;
    for (int q = 0; q < T; ++q) big = std::max(big, P.pmax[P.at(j, q)]);
    const double fine = 3 * big + 1;
    auto walk = [&](const vector<Market::Bid>& from, vector<Market::Bid>& to) {
      double cum = 0, q = 0, qd = 0;
      for (auto& b : from) {
        if (b.j == j) continue;
        const double w = std::min(1.0, g[P.dev[b.j].bus] / c);
        if (w < 0.02) continue;
        if (cum < fine) {
          to.push_back({b.d, b.q * w, b.j});
          cum += b.q * w;
          continue;
        }
        q += b.q * w;
        qd += b.q * w * b.d;
        if (q > 0.05 * cum) {
          to.push_back({qd / q, q, -1});
          cum += q;
          q = qd = 0;
        }
      }
      if (q > 0) to.push_back({qd / q, q, -1});
    };
    walk(mk[t].up, o_.up);
    walk(mk[t].dn, o_.dn);
    o_.index();
  }
  void responses() {
    mk.resize(T);
    com.resize(T);
    own.resize(T);
    {
      gix.assign(nb, -1);
      gbus.clear();
      G.resize(T);
      auto put = [&](int j) {
        const int i = P.dev[j].bus;
        if (gix[i] < 0) {
          gix[i] = (int)gbus.size();
          gbus.push_back(i);
        }
      };
      // a sample of the others shows what is common to all buses
      vector<int> all_;
      for (int j = 0; j < nd; ++j)
        if (cand[j]) {
          all_.push_back(j);
          if (look[j]) put(j);
        }
      for (size_t k = 0, n = std::min<size_t>(80, all_.size()); k < n; ++k) put(all_[k * all_.size() / n]);
    }
    dix.assign(nd, -1);
    ddev.clear();
    vector<vector<int>> at(gbus.size());
    for (int j = 0; j < nd; ++j)
      if (cand[j] && look[j]) {
        dix[j] = (int)ddev.size();
        ddev.push_back(j);
        at[gix[P.dev[j].bus]].push_back(j);
      }
    gone.assign(T, vector<char>(nd, 0));
    ngone.assign(T, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < T; ++t) {
      const size_t mm = gbus.size() + 6 * P.pz.size();
      G[t].resize(mm * mm);
      com[t].assign(gbus.size(), 0.f);
      own[t].resize(ddev.size());
      build_market(t);
      opf[t]->sensitivities(o.smooth);
      const double wd = 2 * o.smooth / opf[t]->fs;
      // com: fall of the price where the supply reacts to an injection; the rest of the response is due to the grid
      opf[t]->response(gbus, G[t].data(), [&](size_t a, const vector<float>& g) {
        double s1 = 0, s2 = 0;
        for (auto* v : {&mk[t].up, &mk[t].dn})
          for (auto& b : *v) {
            const double d = std::fabs(b.d);
            if (d > wd) break;
            const double e = g[P.dev[b.j].bus];
            if (e > 0) {
              const double w = b.q * (wd - d) * e;
              s1 += w;
              s2 += w * e;
            }
          }
        const double self = std::max(1e-6f, g[gbus[a]]), c = s1 > 0 ? std::min(self, std::max(s2 / s1, 1e-6)) : self;
        com[t][a] = (float)c;
        for (int j : at[a]) curve(t, j, g, c, own[t][dix[j]]);
      });
    }
  }
  // how much of an injection at a counts for the curves at b
  double part(int t, size_t a, size_t b) const {
    const size_t mm = gbus.size() + 6 * P.pz.size();
    return std::min(1.0, std::max(0.0, (double)G[t][a * mm + b] / com[t][b]));
  }
  vector<double> lam, pcur;  // predicted prices [gbus * T + t], predicted total outputs [j * T + t]
  // Flips at fixed prices: feedback of the prices can only lower a gain, so the rest needs no closer look.
  vector<char> look;
  vector<int> banned, rest;
  int round_ = 0;  // rest: rounds without a change after one that was wrong
  void screen(bool first, double eps) {
    floors();
    vector<double> score(nd, 0.0);
    look.assign(nd, 0);
    const bool some = first;
    valued = soft > 0 && !some && !need.empty();
#pragma omp parallel
    {
      Scheduler S(P);
      Prices w;
      vector<double> pc(T);
#pragma omp for schedule(dynamic, 8)
      for (int j = 0; j < nd; ++j) {
        if (!cand[j] || banned[j] > round_) continue;
        fill(j, w, true);
        for (int t = 0; t < T; ++t) pc[t] = st[t].p[j];
        signed char* u = &pl.u[P.at(j, 0)];
        const vector<double> l0 = w.lam;
        for (double q : {1.0, 0.98, 1.02, 0.0}) {
          if (q == 0 && !valued) break;
          for (int t = 0; t < T; ++t) w.lam[t] = l0[t] * (q == 0 ? 1 : q);
          if (q == 0) {
            w.worth.assign(T, {});
            w.wk = w.worth;
          }
          const Path a = S.plan(j, w);
          if (!a.ok) continue;
          if (some) {
            if (q == 1) {
              std::copy(a.u.begin(), a.u.end(), u);
              pl.bounds(P, j);
            }
            double m = 0;
            for (int t = 0; t < T; ++t) m = std::max(m, std::fabs(a.p[t] - pc[t]));
            if (m > 1e-5) score[j] = std::max(score[j], 1 + m);
          } else {
            const Path b = S.plan(j, w, u);
            double g = b.ok ? a.value - b.value : 1e9;
            if (b.ok && ramped[j] && q == 1) g = std::max(g, 50 * S.better(j, w, u, b.p.data(), pc.data()));
            if (g > eps) score[j] = std::max(score[j], q == 1 ? 1e9 + g : g);
          }
        }
      }
    }
    valued = false;
    const size_t cap = std::min<size_t>(nb > 10000 ? o.hugedev : 2500, (size_t)std::sqrt(1.5e9 / 4 / T));
    vector<int> v;
    for (int j = 0; j < nd; ++j)
      if (score[j] > 0) v.push_back(j);
    std::sort(v.begin(), v.end(), [&](int a, int b) { return score[a] > score[b]; });
    if (v.size() > cap) v.resize(cap);
    for (int j : v) look[j] = 1;
  }
  vector<vector<char>> gone;
  vector<int> ngone;  // devices switched off by period since the markets were made
  vector<std::pair<int, vector<signed char>>>
      forced;  // changes that are made first, whatever they cost, and kept for one round
  // Opportunity price of the reserves: what they cost at the margin when the status of the units is free. A solution
  // with fixed units mostly has a little too much and no price at all; then every unit that saves money goes, not the
  // one that saves most for the reserves it takes away.
  // lprow: rows that are valued with the price of the relaxation, plus a steep part for what the price in the state is
  // above it
  vector<vector<char>> lprow;
  double soft = 0;
  bool valued = false;
  // by period and row: that price; requirement; change of the surplus since the last solution; soft: share of the
  // requirement over which a surplus loses its value
  vector<vector<double>> worth, need, more;
  struct View {
    vector<double> lam, Xs;
    vector<vector<double>> more;
  };  // predicted prices after changes that are only being thought about
  void fill(int j, Prices& w, bool flat = false, bool only = false,
            const View* v_ = nullptr) {  // only: just the reserves, with their responses
    const vector<double>&lam = v_ ? v_->lam : this->lam, &Xs = v_ ? v_->Xs : this->Xs;
    const auto& more = v_ ? v_->more : this->more;
    const Dev& d = P.dev[j];
    const int g = gix.empty() ? -1 : gix[d.bus];
    w.rk.assign(T, {});
    w.rref = w.rk;
    w.big.assign(T, 1e30);
    w.low.assign(T, 0.0);
    if (!flat && !tops.empty())
      w.req.assign(T, {});
    else
      w.req.clear();
    w.bigc.assign(T, 0.0);
    w.lam.resize(T);
    w.kap.resize(T);
    w.pref.resize(T);
    w.qv.resize(T);
    w.mk.resize(T);
    w.X.resize(T);
    w.mu.assign(T, 0.0);
    w.pi.assign(T, {});
    w.raw = w.pi;
    w.top = w.pi;
    w.worth = w.pi;
    w.wk = w.pi;
    w.wtop = w.pi;
    const double s = d.pr ? 1 : -1;
    const size_t n = gbus.size(), mm = n + 6 * P.pz.size();
    for (int t = 0; t < T; ++t) {
      if (flat) {
        w.lam[t] = st[t].ld[d.bus] - (ybus.empty() ? 0 : ybus[(size_t)d.bus * T + t]);
        w.kap[t] = 1e-3;
        w.mk[t] = nullptr;
        w.X[t] = 0;
        w.pref[t] = st[t].p[j];
      } else {
        w.lam[t] = lam[(size_t)g * T + t];
        if (!calmed.empty() && calmed[t]) {
          const double q = std::fabs(usual[t]) + 100;
          w.lam[t] = std::min(std::max(w.lam[t], usual[t] - q), usual[t] + q);
        }
        w.kap[t] = std::max(1e-3, (double)G[t][(size_t)g * mm + g] - com[t][g]);
        if (!v_) own[t][dix[j]].sync(gone[t], ngone[t]);
        w.mk[t] = &own[t][dix[j]];
        w.X[t] = Xs[(size_t)g * T + t];
        w.pref[t] = pcur[P.at(j, t)];
      }
      const double lq = st[t].lq[d.bus];
      w.qv[t] = spec[t].act[j] ? s * lq * st[t].q[j]
                               : 0.5 * std::max(s * lq * P.qmax[P.at(j, t)], s * lq * P.qmin[P.at(j, t)]);
      if (w.qv[t] < 0) w.qv[t] = std::min(0.0, w.qv[t]);
      if (!st[t].mp.empty()) w.mu[t] = st[t].mp[j];
      for (int z : P.bus[d.bus].pz) {
        const Zone& Z = P.pz[z];
        double own_[6] = {};
        for (int k = 0; k < 6; ++k)
          if (const size_t a = n + 6 * z + k; st[t].pi[6 * z + k] > 0) {
            const double cm = Z.c[Opf::PROD[k]], r = flat && !only ? st[t].pi[6 * z + k] : lam[a * T + t];
            own_[k] = std::min(std::max(r, 0.0), cm);
            w.raw[t][k] += r;
            w.top[t][k] += cm;
            w.pi[t][k] += own_[k];
            if (!flat || only) w.rk[t][k] += std::max(0.f, G[t][a * mm + a]);
            if (soft > 0 && !only && !worth.empty() && !need.empty() && (flat ? valued : !more.empty()))
              if (const double v = worth[t][6 * z + k] - (flat || !lprow[t][6 * z + k] ? st[t].pi[6 * z + k] : 0.0),
                  L = soft * need[t][6 * z + k];
                  v > 1e-3 && L > 1e-6) {
                w.worth[t][k] += v * (1 - (st[t].sur[6 * z + k] + (flat ? 0.0 : more[t][6 * z + k])) / L);
                w.wk[t][k] += v / L;
                w.wtop[t][k] += v;
              }
          }
        const double c = Z.s[2] * own_[1] + (Z.s[2] + Z.s[3]) * own_[2];
        if (!w.req.empty() && st[t].M[z] > 0) {
          w.req[t][0] = std::max(w.req[t][0], Z.s[2]);
          w.req[t][1] = std::max(w.req[t][1], Z.s[2] + Z.s[3]);
        }
        if ((c > 0 || !w.req.empty()) && st[t].M[z] > 0) {
          const double l = fl1.empty()                  ? 0.0
                           : fj[(size_t)z * T + t] == j ? fl2[(size_t)z * T + t]
                                                        : fl1[(size_t)z * T + t];
          w.low[t] = std::max(w.low[t], l);
          w.big[t] = std::min(w.big[t], std::max(l, flat || tops.empty() ? st[t].M[z] : tops[(size_t)z * T + t]));
          w.bigc[t] += c;
        }
      }
      if (!flat || only)
        for (int k = 0; k < 6; ++k) w.rref[t][k] = rcur[P.at(j, t) * 6 + k];
    }
  }
  // Smallest outputs of the producers that are on: the largest output of a zone cannot fall below the first of them. By
  // zone and period: the largest, whose it is, the second.
  vector<double> fl1, fl2;
  vector<int> fj;
  void floors(int only = -1) {
    const int nz = (int)P.pz.size();
    if (only < 0) {
      fl1.assign((size_t)nz * T, 0.0);
      fl2 = fl1;
      fj.assign((size_t)nz * T, -1);
    }
    for (int z = 0; z < nz; ++z) {
      if (only >= 0) {
        bool in = false;
        for (int q : P.bus[P.dev[only].bus].pz) in |= q == z;
        if (!in) continue;
      }
      double *a = &fl1[(size_t)z * T], *b = &fl2[(size_t)z * T];
      int* w = &fj[(size_t)z * T];
      std::fill(a, a + T, 0.0);
      std::fill(b, b + T, 0.0);
      std::fill(w, w + T, -1);
      for (int j : P.pz[z].dev)
        if (P.dev[j].pr)
          for (int t = 0; t < T; ++t) {
            const size_t i = P.at(j, t);
            const double p = pl.u[i] ? pl.plo[i] : pl.traj[i];
            if (p > a[t]) {
              b[t] = a[t];
              a[t] = p;
              w[t] = j;
            } else if (p > b[t])
              b[t] = p;
          }
    }
  }
  vector<double> tops;  // largest output of a zone after joint changes since the last solution [zone * T + t]
  vector<char> calmed;
  vector<double>
      usual;           // a price far from the usual one comes from a violated limit; one change is trusted to settle it
  vector<float> rcur;  // supply of each device to the reserve rows [6 (j * T + t) + k]
  void shift(int j, const double* pnew, const signed char* un, const Prices& w, const Scheduler& S,
             View* v_ = nullptr) {
    vector<double>&lam = v_ ? v_->lam : this->lam, &Xs = v_ ? v_->Xs : this->Xs;
    auto& more = v_ ? v_->more : this->more;
    const int g = gix[P.dev[j].bus];
    const size_t n = gbus.size(), mm = n + 6 * P.pz.size();
    const double s = P.dev[j].pr ? 1 : -1;
    if (P.dev[j].pr && !tops.empty())
      for (int t = 0; t < T; ++t)
        for (int z : P.bus[P.dev[j].bus].pz)
          if (st[t].M[z] > 0 && pnew[t] > tops[(size_t)z * T + t] + 1e-9) raise(z, t, pnew[t], v_);
    for (int t = 0; t < T; ++t) {
      const size_t i = P.at(j, t);
      double R[6];
      S.reserves_at(j, t, pnew[t], un[t], w, R);
      for (int z : P.bus[P.dev[j].bus].pz)
        for (int k = 0; k < 6; ++k)
          if (st[t].pi[6 * z + k] > 0) {
            const double e = R[k] - rcur[6 * i + k];
            if (std::fabs(e) > 1e-9) {
              if (!more.empty()) more[t][6 * z + k] += e;
              const float* r = &G[t][(n + 6 * z + k) * mm];
              for (size_t a = 0; a < mm; ++a) lam[a * T + t] -= e * r[a];
            }
          }
      if (!v_)
        for (int k = 0; k < 6; ++k) rcur[6 * i + k] = (float)R[k];
      const double d = s * (pnew[t] - pcur[i]);
      if (std::fabs(d) < 1e-9) continue;
      const float* r = &G[t][(size_t)g * mm];
      for (size_t a = 0; a < n; ++a) {
        const double c = part(t, g, a);
        lam[a * T + t] -= d * (r[a] - c * com[t][a]);
        Xs[a * T + t] += d * c;
      }
      for (size_t a = n; a < mm; ++a) lam[a * T + t] -= d * r[a];
      if (!v_) pcur[i] = pnew[t];
    }
  }
  // The largest output of a zone changes: so do the reserves that it calls for, and with them the prices.
  void raise(int z, int t, double to, View* v_ = nullptr) {
    vector<double>& lam = v_ ? v_->lam : this->lam;
    auto& more = v_ ? v_->more : this->more;
    const size_t n = gbus.size(), mm = n + 6 * P.pz.size();
    const double by = to - tops[(size_t)z * T + t];
    if (!v_) tops[(size_t)z * T + t] = to;
    for (int k = 1; k < 3; ++k)
      if (st[t].pi[6 * z + k] > 0) {
        const double e = -by * (P.pz[z].s[2] + (k > 1 ? P.pz[z].s[3] : 0.0));
        if (!more.empty()) more[t][6 * z + k] += e;
        const float* r = &G[t][(n + 6 * z + k) * mm];
        for (size_t a = 0; a < mm; ++a) lam[a * T + t] -= e * r[a];
      }
  }
  // A reserve row with a surplus has no price and no slope, but only until the surplus is used up: then the price
  // climbs to that of a shortage.
  void slack_rows() {
    if (soft > 0) {
      more.assign(T, vector<double>(6 * P.pz.size(), 0.0));
      need = more;
      for (int t = 0; t < T; ++t)
        for (int j = 0; j < nd; ++j)
          for (int z : P.bus[P.dev[j].bus].pz)
            for (int k = 0; k < 6; ++k) need[t][6 * z + k] += rcur[P.at(j, t) * 6 + k];
      for (int t = 0; t < T; ++t)
        for (size_t a = 0; a < need[t].size(); ++a) need[t][a] = std::max(0.0, need[t][a] - st[t].sur[a]);
      lprow.assign(T, vector<char>(6 * P.pz.size(), 0));
    } else
      more.clear();
    const size_t n = gbus.size(), mm = n + 6 * P.pz.size();
    for (int t = 0; t < T; ++t) {
      vector<double> all_(6 * P.pz.size(), 0.0);
      for (int j = 0; j < nd; ++j)
        for (int z : P.bus[P.dev[j].bus].pz)
          for (int k = 0; k < 6; ++k) all_[6 * z + k] += rcur[P.at(j, t) * 6 + k];
      for (size_t z = 0; z < P.pz.size(); ++z)
        for (int k = 0; k < 6; ++k) {
          const double pi = st[t].pi[6 * z + k], top = P.pz[z].c[Opf::PROD[k]], sur = st[t].sur[6 * z + k];
          const size_t a = n + 6 * z + k;
          const double val = soft > 0 && pi > 0 ? worth[t][6 * z + k] : 0;
          const bool lp = val > 0 && val < 0.5 * top && pi < 0.5 * top && pi <= 1e9 * val;
          if (lp) lprow[t][6 * z + k] = 1;
          if (!(pi > 0) || top <= 0 || (!lp && (pi > 1e-3 * top || sur < 1e-5))) continue;
          const double K = top / std::max(0.03 * all_[6 * z + k], 1e-3);
          for (size_t b = 0; b < mm; ++b) G[t][a * mm + b] = G[t][b * mm + a] = 0;
          G[t][a * mm + a] = (float)K;
          lam[a * T + t] = pi - (lp ? val : 0) - K * sur;
        }
    }
  }
  void predict_from_states() {
    tops.assign(P.pz.size() * T, 0.0);
    for (size_t z = 0; z < P.pz.size(); ++z)
      for (int t = 0; t < T; ++t) tops[z * T + t] = st[t].M[z];
    lam.assign((gbus.size() + 6 * P.pz.size()) * T, 0.0);
    rcur.assign((size_t)nd * T * 6, 0.f);
    for (size_t a = 0; a < 6 * P.pz.size(); ++a)
      for (int t = 0; t < T; ++t) lam[(gbus.size() + a) * T + t] = st[t].pi[a];
    for (int j = 0; j < nd; ++j)
      for (int t = 0; t < T; ++t) {
        float* R = &rcur[P.at(j, t) * 6];
        const auto& r = st[t].r;
        R[0] = (float)r[RGU][j];
        R[1] = (float)(r[RGU][j] + r[SCR][j]);
        R[2] = (float)(R[1] + r[NSC][j]);
        R[3] = (float)(r[RRU][j] + r[RUF][j]);
        R[4] = (float)r[RGD][j];
        R[5] = (float)(r[RRD][j] + r[RDF][j]);
      }
    pcur.assign((size_t)nd * T, 0.0);
    Xs.assign(gbus.size() * T, 0.0);
    for (size_t g = 0; g < gbus.size(); ++g)
      for (int t = 0; t < T; ++t)
        lam[g * T + t] = st[t].ld[gbus[g]] - (ybus.empty() ? 0 : ybus[(size_t)gbus[g] * T + t]);
    for (int j = 0; j < nd; ++j)
      for (int t = 0; t < T; ++t) pcur[P.at(j, t)] = st[t].p[j];
    slack_rows();
    offer_free();
  }
  // The optimizer leaves capacity that nobody needs in the middle of its range: here all of it is offered, so that the
  // surplus is the true one.
  void offer_free() {
    Scheduler S(P);
    Prices w;
    vector<signed char> un(T);
    vector<char> any(P.pz.size(), 0);
    for (size_t z = 0; z < P.pz.size(); ++z)
      for (int t = 0; t < T; ++t)
        for (int k = 0; k < 6; ++k) any[z] |= st[t].pi[6 * z + k] > 0;
    for (int j = 0; j < nd; ++j) {
      bool a = false;
      for (int z : P.bus[P.dev[j].bus].pz) a |= any[z];
      if (!a) continue;
      fill(j, w, true, true);
      for (int t = 0; t < T; ++t) un[t] = pl.u[P.at(j, t)];
      shift(j, &pcur[P.at(j, 0)], un.data(), w, S);
    }
  }
  // Go through the devices, best improvement first; a change is taken if it gains more than eps with prices that follow
  // all changes before it.
  struct Moved {
    int flips = 0, paths = 0;
    double gain = 0;
    vector<int> who;
  };
  // The reserves of a zone have to cover its largest output. Where several units keep it up, switching off one of them
  // saves nothing: here all units above a level leave together, in all periods or in those where they agree, if what
  // that saves is more than what they lose.
  Moved pre;
  int capsleep = 0;
  double top_price(int z, int t) const {
    const Zone& Z = P.pz[z];
    const double* pi = &st[t].pi[6 * z];
    return st[t].M[z] > 0 ? Z.s[2] * std::min(std::max(pi[1], 0.0), Z.c[Opf::PROD[1]]) +
                                (Z.s[2] + Z.s[3]) * std::min(std::max(pi[2], 0.0), Z.c[Opf::PROD[2]])
                          : 0.0;
  }
  int caps(double eps, Moved& m) {
    const auto ta = Clock::now();
    const int nz = (int)P.pz.size();
    int made = 0, moved = 0;
    double sum = 0;
    floors();
    struct Group {
      double L = 0, gain = -1;
      vector<int> who;
      vector<Path> path;
      vector<double> floor;
      vector<char> in;
    };
    for (int z = 0; z < nz; ++z)
      for (int turn = 0; turn < 8 && !late(); ++turn) {
        const double* top = &fl1[(size_t)z * T];
        vector<double> c(T), M(T);
        bool any = false;
        for (int t = 0; t < T; ++t) {
          c[t] = top_price(z, t);
          M[t] = std::max(top[t], tops[(size_t)z * T + t]);
          any |= c[t] > 1;
        }
        if (!any) break;
        vector<int> prod;
        for (int j : P.pz[z].dev)
          if (P.dev[j].pr) prod.push_back(j);
        auto low = [&](int j, int t) {
          const size_t i = P.at(j, t);
          return pl.u[i] ? pl.plo[i] : pl.traj[i];
        };
        vector<double> lev;
        for (int j : prod)
          for (int t = 0; t < T; ++t)
            if (c[t] > 1) {
              const double p = low(j, t);
              if (p > 1e-6) lev.push_back(p);
            }
        std::sort(lev.rbegin(), lev.rend());
        lev.erase(std::unique(lev.begin(), lev.end(), [](double a, double b) { return a - b < 1e-5; }), lev.end());
        if (lev.empty()) break;
        lev.erase(lev.begin());
        if (lev.size() > 10) lev.resize(10);
        lev.push_back(0.0);
        vector<Group> g(2 * lev.size());
#pragma omp parallel
        {
          Scheduler S(P);
          Prices w;
          View v;
          vector<signed char> ban(T);
#pragma omp for schedule(dynamic, 1)
          for (int q = 0; q < (int)g.size(); ++q) {
            Group& x = g[q];
            const double L = lev[q / 2];
            x.L = L;
            x.in.assign(T, 0);
            vector<int> who;
            vector<int> cnt(T, 0);
            bool ok = true;
            for (int t = 0; t < T; ++t) x.in[t] = c[t] > 1 && M[t] > L + 1e-5;
            for (int j : prod) {
              bool b = false;
              for (int t = 0; t < T; ++t)
                if (x.in[t] && low(j, t) > L + 1e-5) {
                  if (P.ulo[P.at(j, t)] || !pl.u[P.at(j, t)]) {
                    x.in[t] = 0;
                    continue;
                  }
                  b = true;
                  ++cnt[t];
                }
              if (b) {
                who.push_back(j);
                if (!cand[j] || dix[j] < 0) ok = false;
              }
            }
            if (!ok || who.empty() || who.size() > 14) continue;
            std::sort(who.begin(), who.end(), [&](int a, int b) { return P.pmin[P.at(a, 0)] > P.pmin[P.at(b, 0)]; });
            // where flexible units pay most of the price they would stay up there
            auto rate = [&](int t) {
              double s = 0;
              for (int j : who)
                if (low(j, t) > L + 1e-5) s += st[t].mp.empty() ? 0.0 : st[t].mp[j];
              return s < o.capshare * c[t] ? 0.0 : std::min(c[t], s);
            };
            // each unit is offered its share of what is saved; the periods in which all of them accept are kept
            if (q & 1) {
              vector<char> all_ = x.in;
              v.lam = lam;
              v.Xs = Xs;
              v.more = more;
              for (int j : who) {
                fill(j, w, false, false, &v);
                for (int t = 0; t < T; ++t) {
                  if (!x.in[t]) continue;
                  w.bigc[t] = 0;
                  w.low[t] = 0;
                  w.mu[t] = low(j, t) > L + 1e-5
                                ? rate(t) * (M[t] - L) / (std::max(1, cnt[t]) * std::max(low(j, t), 1e-3))
                                : 0.0;
                }
                const Path a = S.plan(j, w);
                if (!a.ok) {
                  ok = false;
                  break;
                }
                for (int t = 0; t < T; ++t)
                  if (low(j, t) > L + 1e-5 && a.u[t]) all_[t] = 0;
                shift(j, a.p.data(), a.u.data(), w, S, &v);
              }
              if (!ok || std::count(all_.begin(), all_.end(), 1) == 0) continue;
              x.in = all_;
            }
            double total = 0;
            v.lam = lam;
            v.Xs = Xs;
            v.more = more;
            vector<double> f(T, 0.0);
            for (int j : who) {
              fill(j, w, false, false, &v);
              bool b = false;
              for (int t = 0; t < T; ++t) {
                if (x.in[t]) w.mu[t] = w.bigc[t] = 0;
                ban[t] = x.in[t] && std::max(low(j, t), P.pmin[P.at(j, t)]) > L + 1e-5 && !P.ulo[P.at(j, t)];
                b |= x.in[t] && low(j, t) > L + 1e-5;
              }
              if (!b) continue;
              const Path now = S.plan(j, w, &pl.u[P.at(j, 0)]);
              S.ban = ban.data();
              Path a = S.plan(j, w);
              S.ban = nullptr;
              if (!now.ok || !a.ok) {
                ok = false;
                break;
              }
              for (int t = 0; t < T; ++t)
                if (x.in[t] && a.p[t] > L + 1e-5 && !a.u[t]) f[t] = std::max(f[t], a.p[t]);
              total -= now.value - a.value;
              shift(j, a.p.data(), a.u.data(), w, S, &v);
              x.who.push_back(j);
              x.path.push_back(std::move(a));
            }
            if (!ok || x.who.empty()) {
              x.who.clear();
              continue;
            }
            for (int j : prod)
              if (std::find(x.who.begin(), x.who.end(), j) == x.who.end())
                for (int t = 0; t < T; ++t)
                  if (x.in[t]) f[t] = std::max(f[t], low(j, t));
            for (size_t k = 0; k < x.who.size(); ++k) {
              const int j = x.who[k];
              for (int t = 0; t < T; ++t)
                if (x.in[t] && x.path[k].u[t]) f[t] = std::max(f[t], P.pmin[P.at(j, t)]);
            }
            for (int t = 0; t < T; ++t)
              if (x.in[t]) total += P.dt[t] * rate(t) * std::max(0.0, M[t] - f[t]);
            x.floor = f;
            x.gain = total;
          }
        }
        int b = -1;
        for (int q = 0; q < (int)g.size(); ++q)
          if (!g[q].who.empty() && g[q].gain > eps && (b < 0 || g[q].gain > g[b].gain)) b = q;
        if (b < 0) break;
        Group& x = g[b];
        Scheduler S(P);
        Prices w;
        ++made;
        sum += x.gain;
        for (int t = 0; t < T; ++t)
          if (x.in[t] && x.floor[t] < tops[(size_t)z * T + t]) raise(z, t, std::max(x.floor[t], 1e-3));
        for (size_t k = 0; k < x.who.size(); ++k) {
          const int j = x.who[k];
          signed char* u = &pl.u[P.at(j, 0)];
          const Path& a = x.path[k];
          fill(j, w);
          for (int t = 0; t < T; ++t)
            if (u[t] && !a.u[t] && !gone[t][j]) {
              gone[t][j] = 1;
              ++ngone[t];
            }
          shift(j, a.p.data(), a.u.data(), w, S);
          std::copy(a.u.begin(), a.u.end(), u);
          pl.bounds(P, j);
          ++m.flips;
          m.who.push_back(j);
          ++moved;
        }
        floors();
      }
    m.gain += sum;
    if (made) log("largest units: %d joint changes of %d units, predicted %.0f, %.2f s", made, moved, sum, since(ta));
    return made;
  }
  Moved improve(double eps, int passes, bool first, double keepfrac = 1) {
    Moved m = pre;
    pre = Moved();
    floors();
    for (auto& f : forced) {
      const int j = f.first;
      Scheduler S(P);
      Prices w;
      fill(j, w);
      const Path a = S.plan(j, w, f.second.data());
      if (!a.ok) continue;
      signed char* u = &pl.u[P.at(j, 0)];
      for (int t = 0; t < T; ++t)
        if (u[t] && !a.u[t] && !gone[t][j]) {
          gone[t][j] = 1;
          ++ngone[t];
        }
      std::copy(a.u.begin(), a.u.end(), u);
      shift(j, a.p.data(), u, w, S);
      pl.bounds(P, j);
      look[j] = 0;
      ++m.flips;
      m.who.push_back(j);
      floors(j);
    }
    vector<int> list;
    for (int j = 0; j < nd; ++j)
      if (cand[j] && look[j]) list.push_back(j);
    vector<double> gain(nd, 0.0);
    vector<char> path(nd, 0);
    const double epsp = 0.02 * eps;
    calmed.assign(T, 0);
    usual.resize(T);
    for (int t = 0; t < T; ++t) {
      vector<double> v(st[t].ld);
      std::nth_element(v.begin(), v.begin() + nb / 2, v.end());
      usual[t] = v[nb / 2];
    }
    for (int pass = 0; pass < passes; ++pass) {
#pragma omp parallel
      {
        Scheduler S(P);
        Prices w;
#pragma omp for schedule(dynamic, 8)
        for (int q = 0; q < (int)list.size(); ++q) {
          const int j = list[q];
          fill(j, w);
          const Path a = S.plan(j, w);
          if (!a.ok) {
            gain[j] = -1;
            continue;
          }
          if (first && pass == 0) {
            gain[j] = 1e9 + P.pmax[P.at(j, 0)];
            continue;
          }
          const Path b = S.plan(j, w, &pl.u[P.at(j, 0)]);
          gain[j] = b.ok ? a.value - b.value : 1e9;
          if (b.ok && ramped[j] && gain[j] <= eps) {
            const double g = S.better(j, w, &pl.u[P.at(j, 0)], b.p.data(), &pcur[P.at(j, 0)]);
            if (g > epsp) {
              path[j] = 1;
              gain[j] = std::max(gain[j], g);
            }
          }
        }
      }
      vector<int> ord;
      for (int j : list)
        if (gain[j] > (path[j] ? epsp : eps)) ord.push_back(j);
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return gain[a] > gain[b]; });
      if (keepfrac < 1 && !first) ord.resize((size_t)std::ceil(ord.size() * keepfrac));
      if (ord.empty()) break;
      // The next devices are looked at together; whatever comes after a change is looked at again, so the result is
      // that of one after the other.
      struct Try {
        Path a, b;
        Prices w;
        double g = 0, h = 0;
        bool flip = false, move = false;
      };
      int ch = 0;
      const int team = omp_get_max_threads();
      vector<Try> tries(4 * team);
      vector<Scheduler> Ss(team, Scheduler(P));
      const bool force = first && pass == 0;
      int width = team;
      for (size_t at = 0; at < ord.size();) {
        const int nt = (int)std::min<size_t>(width, ord.size() - at);
        if (late()) break;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(team, nt))
        for (int q = 0; q < nt; ++q) {
          const int j = ord[at + q];
          Try& y = tries[q];
          Scheduler& S = Ss[omp_get_thread_num()];
          const signed char* u = &pl.u[P.at(j, 0)];
          y.flip = y.move = false;
          y.g = 0;
          fill(j, y.w);
          y.a = S.plan(j, y.w);
          if (!y.a.ok) continue;
          if (force) {
            y.flip = std::memcmp(u, y.a.u.data(), T) != 0;
            for (int t = 0; t < T && !y.flip; ++t) y.flip = std::fabs(y.a.p[t] - pcur[P.at(j, t)]) > 1e-4;
            continue;
          }
          y.b = S.plan(j, y.w, u);
          y.g = y.b.ok ? y.a.value - y.b.value : 1e9;
          if (y.g > eps)
            y.flip = true;
          else if (y.b.ok && ramped[j]) {
            y.h = S.better(j, y.w, u, y.b.p.data(), &pcur[P.at(j, 0)]);
            y.move = y.h > epsp;
          }
        }
        int q = 0;
        while (q < nt && !tries[q].flip && !tries[q].move) path[ord[at + q++]] = 0;
        if (q == nt) {
          at += nt;
          width = std::min(4 * team, 2 * width);
          continue;
        }
        at += q + 1;
        width = std::min(4 * team, std::max(team, 2 * q));
        const int j = ord[at - 1];
        signed char* u = &pl.u[P.at(j, 0)];
        Try& y = tries[q];
        Prices& w = y.w;
        const Path& a = y.a;
        const double g = y.g;
        Scheduler& S = Ss[0];
        if (y.move) {
          shift(j, y.b.p.data(), u, w, S);
          m.gain += y.h;
          ++m.paths;
          m.who.push_back(j);
          path[j] = 0;
          continue;
        }
        if (std::memcmp(u, a.u.data(), T) != 0) {
          ++m.flips;
          ++ch;
          m.who.push_back(j);
        }
        const vector<signed char> was(u, u + T);
        std::copy(a.u.begin(), a.u.end(), u);
        for (int t = 0; t < T; ++t)
          if (std::fabs(a.p[t] - pcur[P.at(j, t)]) > 1e-6 &&
              std::fabs(w.lam[t] + w.mk[t]->level(w.X[t] + (P.dev[j].pr ? 1 : -1) * (a.p[t] - w.pref[t])) - usual[t]) >
                  1.5 * std::fabs(usual[t]) + 500)
            calmed[t] = 1;
        shift(j, a.p.data(), u, w, S);
        for (int t = 0; t < T; ++t)
          if (was[t] && !u[t] && !gone[t][j]) {
            gone[t][j] = 1;
            ++ngone[t];
          }
        m.gain += g;
        pl.bounds(P, j);
        path[j] = 0;
        floors(j);
      }
      if (!ch) break;
    }
    const bool every = first || wlo.empty();
    vector<char> chg(nd, 0);
    for (int j : m.who) chg[j] = 1;
    auto again = [&](int j) { return every || chg[j]; };
    // a device that has moved to the edge of its window needs a new one around its present path
    if (!every)
      for (int j = 0; j < nd; ++j)
        if (cand[j] && ramped[j] && !chg[j])
          for (int t = 0; t < T && !chg[j]; ++t) {
            const size_t i = P.at(j, t);
            if (!pl.u[i]) continue;
            const double p = st[t].p[j], e = 1e-4 + 1e-3 * (pl.phi[i] - pl.plo[i]);
            if ((whi[i] < pl.phi[i] - e && p > whi[i] - e) || (wlo[i] > pl.plo[i] + e && p < wlo[i] + e)) chg[j] = 1;
          }
    if (o.verbose > 1 && !every) {
      int n = 0;
      for (int j = 0; j < nd; ++j) n += chg[j];
      log("  %d new windows", n - (int)m.who.size());
    }
#pragma omp parallel
    {
      Scheduler S(P);
      // outputs of periods solved one by one need not respect the ramps: such devices get a plan at the present prices
      Prices w;
#pragma omp for schedule(dynamic, 8)
      for (int j = 0; j < nd; ++j)
        if (cand[j] && ramped[j] && again(j) && !follows(j, &pcur[P.at(j, 0)])) {
          fill(j, w, true);
          const Path b = S.plan(j, w, &pl.u[P.at(j, 0)]);
          if (b.ok) std::copy(b.p.begin(), b.p.end(), &pcur[P.at(j, 0)]);
        }
    }
    for (int j = 0; j < nd; ++j)
      if (cand[j] && ramped[j] && again(j)) setpath(j, &pcur[P.at(j, 0)]);
    std::sort(m.who.begin(), m.who.end());
    m.who.erase(std::unique(m.who.begin(), m.who.end()), m.who.end());
    return m;
  }
  // Changes of two devices that pay only together: a path of one device that is nearly as good as the present one, and
  // the best answer of another. Prices only, no grid.
  int pairs(double eps, Moved& m, double budget) {
    const auto t0_ = Clock::now();
    vector<int> list;
    for (int j = 0; j < nd; ++j)
      if (cand[j] && look[j] && dix[j] >= 0) list.push_back(j);
    const int n = (int)list.size();
    if (n < 2) return 0;
    struct Task {
      int j;
      Path a;
      double loss;
      int k = -1;
      Path b;
      double total = 0;
    };
    vector<vector<Task>> alt(n);
    vector<double> level(T);
    auto same = [&](const vector<signed char>& a, const signed char* b) { return std::memcmp(a.data(), b, T) == 0; };
#pragma omp parallel
    {
      Scheduler S(P);
      Prices w;
#pragma omp for schedule(dynamic, 4)
      for (int q = 0; q < n; ++q) {
        const int j = list[q];
        const signed char* u = &pl.u[P.at(j, 0)];
        fill(j, w);
        const Path now = S.plan(j, w, u);
        if (!now.ok) continue;
        const vector<double> l0 = w.lam;
        for (double e : {0.01, -0.01, 0.03, -0.03, 0.08, -0.08, 0.2, -0.2}) {
          for (int t = 0; t < T; ++t) w.lam[t] = l0[t] * (1 + e);
          Path a = S.plan(j, w);
          w.lam = l0;
          if (!a.ok || same(a.u, u)) continue;
          bool dup = false;
          for (auto& x : alt[q]) dup |= same(x.a.u, a.u.data());
          if (dup) continue;
          a = S.plan(j, w, a.u.data());
          if (a.ok) {
            const double l = now.value - a.value;
            alt[q].push_back({j, std::move(a), l, -1, Path(), 0});
          }
        }
      }
    }
    vector<Task> task;
    for (auto& v : alt)
      for (auto& x : v) task.push_back(std::move(x));
    std::sort(task.begin(), task.end(), [](const Task& a, const Task& b) { return a.loss < b.loss; });
    int looked = 0;
#pragma omp parallel reduction(+ : looked)
    {
      Scheduler S(P);
      Prices w, wk;
      View v;
#pragma omp for schedule(dynamic, 1)
      for (int q = 0; q < (int)task.size(); ++q) {
        if (since(t0_) > budget || late()) continue;
        ++looked;
        Task& x = task[q];
        fill(x.j, w);
        v.lam = lam;
        v.Xs = Xs;
        v.more = more;
        shift(x.j, x.a.p.data(), x.a.u.data(), w, S, &v);
        double best = std::max(0.0, x.loss) + eps;
        for (int k : list) {
          if (k == x.j) continue;
          const signed char* u = &pl.u[P.at(k, 0)];
          fill(k, wk, false, false, &v);
          const Path b = S.plan(k, wk);
          if (!b.ok || same(b.u, u)) continue;
          const Path c = S.plan(k, wk, u);
          const double g = c.ok ? b.value - c.value : 0;
          if (g > best) {
            best = g;
            x.k = k;
            x.b = b;
            x.total = g - x.loss;
          }
        }
      }
    }
    vector<int> ord;
    for (int q = 0; q < (int)task.size(); ++q)
      if (task[q].k >= 0) ord.push_back(q);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return task[a].total > task[b].total; });
    int done = 0;
    double sum = 0;
    Scheduler S(P);
    Prices w;
    vector<char> used(nd, 0);
    auto apply = [&](int j, const Path& a, const Prices& w_) {
      signed char* u = &pl.u[P.at(j, 0)];
      shift(j, a.p.data(), a.u.data(), w_, S);
      for (int t = 0; t < T; ++t)
        if (u[t] && !a.u[t] && !gone[t][j]) {
          gone[t][j] = 1;
          ++ngone[t];
        }
      std::copy(a.u.begin(), a.u.end(), u);
      pl.bounds(P, j);
      ++m.flips;
      m.who.push_back(j);
      used[j] = 1;
      floors(j);
    };
    // prices have moved since: look again
    for (int q : ord) {
      Task& x = task[q];
      if (used[x.j] || used[x.k]) continue;
      const signed char *u = &pl.u[P.at(x.j, 0)], *uk = &pl.u[P.at(x.k, 0)];
      fill(x.j, w);
      const Path a = S.plan(x.j, w, x.a.u.data()), a0 = S.plan(x.j, w, u);
      if (!a.ok || !a0.ok) continue;
      View v{lam, Xs, more};
      shift(x.j, a.p.data(), a.u.data(), w, S, &v);
      Prices wk;
      fill(x.k, wk);
      fill(x.k, wk, false, false, &v);
      const Path b = S.plan(x.k, wk), b0 = S.plan(x.k, wk, uk);
      if (!b.ok || !b0.ok || same(b.u, uk)) continue;
      const double g = a.value - a0.value + b.value - b0.value;
      if (g <= eps) continue;
      apply(x.j, a, w);
      fill(x.k, wk);
      const Path c = S.plan(x.k, wk, b.u.data());
      apply(x.k, c.ok ? c : b, wk);
      sum += g;
      ++done;
    }
    m.gain += sum;
    std::sort(m.who.begin(), m.who.end());
    m.who.erase(std::unique(m.who.begin(), m.who.end()), m.who.end());
    log("pairs: %d of %zu paths of %d devices looked at, %zu pairs found, %d made, predicted %.0f, %.2f s", looked,
        task.size(), n, ord.size(), done, sum, since(t0_));
    return done;
  }
  bool follows(int j, const double* p) const {
    const Dev& d = P.dev[j];
    const size_t b = P.at(j, 0);
    double l = 0;
    for (int t = 0; t < T; ++t) {
      const double z = std::min(std::max(p[t], pl.plo[b + t]), pl.phi[b + t]);
      if (t && pl.u[b + t] && pl.u[b + t - 1] && (z - l > P.dt[t] * d.ru + 1e-9 || l - z > P.dt[t] * d.rd + 1e-9))
        return false;
      l = z;
    }
    return true;
  }
  // Ranges around a path of outputs in which any choice respects the ramps between consecutive periods.
  void setpath(int j, const double* p) {
    if (wlo.empty()) {
      wlo.assign((size_t)nd * T, 0.0);
      whi = wlo;
    }
    const Dev& d = P.dev[j];
    const size_t b = P.at(j, 0);
    vector<double> z(T), a(T), c(T);
    for (int t = 0; t < T; ++t) {
      z[t] = std::min(std::max(p[t], pl.plo[b + t]), pl.phi[b + t]);
      a[t] = pl.phi[b + t] - z[t];
      c[t] = z[t] - pl.plo[b + t];
    }
    for (int t = 1; t < T; ++t)
      if (pl.u[b + t] && pl.u[b + t - 1]) {
        auto split = [&](double& x, double& y, double room) {
          room = std::max(room, 0.0);
          if (x + y <= room) return;
          const double h = 0.5 * room;
          if (x < h)
            y = room - x;
          else if (y < h)
            x = room - y;
          else
            x = y = h;
        };
        split(a[t], c[t - 1], P.dt[t] * d.ru - (z[t] - z[t - 1]));
        split(c[t], a[t - 1], P.dt[t] * d.rd - (z[t - 1] - z[t]));
      }
    for (int t = 0; t < T; ++t) {
      wlo[b + t] = z[t] - c[t];
      whi[b + t] = z[t] + a[t];
    }
  }
  // ---- outages: rows for the worst ones of each period, price curves for the mean over all
  Security::Out sout;
  vector<vector<float>> cutflow;
  vector<uint64_t> cutver, solved;
  // flows for which the rows of a period were made, number of that version; what the state of a period was solved for
  uint64_t versions = 0;
  // everything a period depends on; a period whose number has not changed need not be solved again
  // periods in which new outage rows brought nothing while the schedule stayed the same: they keep their rows until it
  // changes
  vector<char> quiet;
  uint64_t number(int t, bool plan = false) const {  // plan: only the schedule
    uint64_t h = 1469598103934665603ull;
    auto add = [&](const auto& v) {
      uint64_t x = 0;
      std::memcpy(&x, &v, sizeof v);
      h = (h ^ x) * 1099511628211ull;
      h ^= h >> 29;
    };
    for (int j = 0; j < nd; ++j) {
      const size_t i = P.at(j, t);
      add(pl.u[i]);
      add(pl.act[i]);
      add(pl.plo[i]);
      add(pl.phi[i]);
      add(pl.traj[i]);
      if (!wlo.empty() && ramped[j]) {
        add(wlo[i]);
        add(whi[i]);
      }
    }
    if (plan) return h | 1;
    if (fixb)
      for (int i = 0; i < nb; ++i) add(bfix[(size_t)i * T + t]);
    for (size_t z = 0; z < P.pz.size(); ++z) add(zon[z * T + t]);
    if (!cutver.empty()) add(cutver[t]);
    add(onsig);
    return h | 1;
  }
  // [t]: outage and branch that were overloaded in a trial that was undone; they stay in the model, or the next trial
  // fails in the same way
  vector<std::set<std::pair<int, int>>> seen;
  int make_cuts(const Solution& S, const Evaluated& ev) {
    seen.resize(T);
    if (P.ctg.empty()) return 0;
    const int K = (int)P.ctg.size();
    vector<double> fl;
    Collect col;
    vector<signed char> onT((size_t)nl * T);
    for (int k = 0; k < nl; ++k)
      for (int t = 0; t < T; ++t) onT[(size_t)k * T + t] = on[k];
    if (cutver.empty()) {
      cutver.assign(T, 0);
      cutflow.assign(T, {});
    }
    vector<char> upd(T, 0);
    int nu = 0;
#pragma omp parallel for reduction(+ : nu)
    for (int t = 0; t < T; ++t) {
      auto& f0 = cutflow[t];
      if (!f0.empty() && !quiet.empty() && quiet[t]) continue;
      bool m = f0.empty();
      for (int l = 0; l < nl && !m; ++l)
        for (int q = 0; q < 4; ++q)
          if (std::fabs(acf[4 * ((size_t)l * T + t) + q] - f0[4 * l + q]) > o.still) {
            m = true;
            break;
          }
      if (!m) continue;
      upd[t] = 1;
      ++nu;
      f0.resize(4 * (size_t)nl);
      for (int l = 0; l < nl; ++l)
        for (int q = 0; q < 4; ++q) f0[4 * l + q] = (float)acf[4 * ((size_t)l * T + t) + q];
    }
    if (!nu) return 0;
    for (int t = 0; t < T; ++t)
      if (upd[t]) cutver[t] = ++versions;
    vector<double> inj = ev.inj;
    sout = sec->run(onT.data(), inj, S.ta, ev.qm, true, 1e300, &fl, &col);
    vector<vector<int>> want(T);
    for (int t = 0; t < T; ++t) {
      if (!upd[t]) continue;
      const double w = sout.worst[t];
      vector<int> c;
      if (w > 0)
        for (int k = 0; k < K; ++k)
          if (sout.pen[(size_t)k * T + t] > 0.3 * w) c.push_back(k);
      std::sort(c.begin(), c.end(),
                [&](int a, int b) { return sout.pen[(size_t)a * T + t] > sout.pen[(size_t)b * T + t]; });
      if ((int)c.size() > o.groups) c.resize(o.groups);
      for (int k : cuts[t].gk)
        if ((int)c.size() < 2 * o.groups && std::find(c.begin(), c.end(), k) == c.end()) c.push_back(k);
      for (auto& q : seen[t])
        if ((int)c.size() < 4 * o.groups && std::find(c.begin(), c.end(), q.first) == c.end()) c.push_back(q.first);
      want[t] = c;
    }
    auto det = sec->detail(onT.data(), fl, ev.qm, want, 0.3);
    {
      std::set<std::array<int, 3>> had;
      for (int t = 0; t < T; ++t)
        for (auto& r : cuts[t].rows) had.insert({t, cuts[t].gk[r.g], r.l});
      for (int t = 0; t < T; ++t)
        for (auto& q : seen[t]) had.insert({t, q.first, q.second});
      det.erase(
          std::remove_if(det.begin(), det.end(),
                         [&](const Hit& h) { return h.over < -0.03 * P.br[h.l].Sc && !had.count({h.t, h.k, h.l}); }),
          det.end());
    }
    const double w1 = P.cs / K;
    vector<vector<Hit>> byt(T);
    if (fac.cache.size() > 4000) fac.cache.clear();
    size_t np = 0;
    for (auto& h : det) byt[h.t].push_back(h);
    for (auto& v : byt)
      if ((int)v.size() > o.maxrows) {
        std::nth_element(v.begin(), v.begin() + o.maxrows, v.end(),
                         [](const Hit& a, const Hit& b) { return a.over > b.over; });
        v.resize(o.maxrows);
      }
    for (int t = 0; t < T; ++t) {
      if (!upd[t]) continue;
      Cuts& c = cuts[t];
      c.gk = want[t];
      c.rows.clear();
      c.flow.assign(nl, 0.0);
      c.curve.assign(nl, Curve());
      std::unordered_map<int, int> gi;
      for (size_t g = 0; g < c.gk.size(); ++g) gi[c.gk[g]] = (int)g;
      std::unordered_map<int, Collect::Bins> own;
      for (auto& h : byt[t]) {
        if (std::fabs(h.lodf) < 1e-4 && h.over <= 0) continue;
        const int e = P.ctg[h.k].br;
        CtgRow r;
        r.g = gi.at(h.k);
        r.l = h.l;
        const double* f = &acf[4 * ((size_t)h.l * T + t)];
        r.side = std::fabs(f[3]) > std::fabs(f[1]);
        r.lim = P.br[h.l].Sc;
        r.c0 = 0;
        {
          const vector<double>&a = fac.of(h.l), &b = fac.of(e);
          r.h.resize(nb);
          for (int i = 0; i < nb; ++i) r.h[i] = a[i] + h.lodf * b[i];
          for (int c_ : fac.shifted) {
            const double v = fac.be[c_] * (r.h[P.br[c_].f] - r.h[P.br[c_].t]) - (c_ == h.l ? fac.be[c_] : 0) -
                             (c_ == e ? h.lodf * fac.be[c_] : 0);
            if (P.br[c_].tahi - P.br[c_].talo > 1e-6)
              r.phi.push_back({c_, v});
            else
              r.c0 += v * P.br[c_].ta0;
          }
        }
        c.rows.push_back(std::move(r));
        ++np;
        const double q = h.over / P.br[h.l].Sc;
        if (q > -0.02) {
          auto& B = own[h.l];
          const int b = Collect::bin(q);
          B.n[b] += 1;
          B.s[b] += h.over;
        }
        if (h.over > 0) {
          const double p = fl[(size_t)h.l * T + t] + h.lodf * fl[(size_t)e * T + t];
          col.price[(size_t)h.k * T + t] -= (float)(h.lodf * p / (h.over + P.br[h.l].Sc));
        }
      }
      for (int k = 0; k < K; ++k)
        if (P.ctg[k].br >= 0) c.flow[P.ctg[k].br] += w1 * col.price[(size_t)k * T + t];
      for (int l = 0; l < nl; ++l) {
        const auto it = col.bins.find((int64_t)l * T + t);
        if (it == col.bins.end()) continue;
        Collect::Bins B = it->second;
        if (auto w = own.find(l); w != own.end())
          for (int b = 0; b < Collect::NB; ++b) {
            B.n[b] -= w->second.n[b];
            B.s[b] -= w->second.s[b];
          }
        const double* f = &acf[4 * ((size_t)l * T + t)];
        const double S0 = std::sqrt(std::max(f[0] * f[0] + f[1] * f[1], f[2] * f[2] + f[3] * f[3]));
        vector<std::array<double, 3>> br;
        br.push_back({P.br[l].S, P.cs, 1});
        for (int b = 0; b < Collect::NB; ++b)
          if (B.n[b] > 0.5) br.push_back({std::max(0.05 * P.br[l].S, S0 - B.s[b] / B.n[b]), w1 * B.n[b], 0});
        if (br.size() == 1) continue;
        std::sort(br.begin(), br.end());
        while (br.size() > 4) {
          size_t q = 0;
          double e = 1e300;
          for (size_t i = 0; i + 1 < br.size(); ++i) {
            const double d = br[i + 1][0] - br[i][0], z = d * br[i][1] * br[i + 1][1] / (br[i][1] + br[i + 1][1]);
            if (z < e) {
              e = z;
              q = i;
            }
          }
          const double a = br[q][1], b = br[q + 1][1];
          br[q] = {(a * br[q][0] + b * br[q + 1][0]) / (a + b), a + b, br[q][2] + br[q + 1][2]};
          br.erase(br.begin() + q + 1);
        }
        Curve& C = c.curve[l];
        C.from = br[0][0];
        double s = 0;
        bool seen = false;
        for (size_t i = 0; i < br.size(); ++i) {
          const double wd = i + 1 < br.size() ? br[i + 1][0] - br[i][0] : 1e30;
          s += br[i][1];
          if (br[i][2] > 0 && !seen) {
            C.base = C.n;
            seen = true;
          }
          if (wd < 1e-6) continue;
          C.w[C.n] = wd;
          C.c[C.n++] = s;
        }
      }
    }
    // The rows and curves act on flows of the ac model, the outages are scored on a linear one: replace their gradient
    // by the right one, to first order
    vector<double> sg((size_t)nl * T, 0.0), sh;
    for (int t = 0; t < T; ++t)
      if (!upd[t])
        continue;
      else if (!st[t].sig.empty())
        for (int l = 0; l < nl; ++l) {
          const double a = st[t].sig[l];
          sg[(size_t)l * T + t] = a + cuts[t].flow[l];
          cuts[t].flow[l] = -a;
        }
      else
        for (int l = 0; l < nl; ++l) {
          sg[(size_t)l * T + t] = cuts[t].flow[l];
          cuts[t].flow[l] = 0;
        }
    vector<double> yb;
    sec->carry(onT.data(), sg, yb, sh);
    if (ybus.size() != yb.size()) ybus.assign(yb.size(), 0.0);
    for (int t = 0; t < T; ++t) {
      if (!upd[t]) continue;
      for (int i = 0; i < nb; ++i) ybus[(size_t)i * T + t] = yb[(size_t)i * T + t];
      cuts[t].shift.resize(nl);
      for (int l = 0; l < nl; ++l) cuts[t].shift[l] = sh[(size_t)l * T + t];
      cuts[t].dc.resize(P.dc.size());
      for (size_t h = 0; h < P.dc.size(); ++h)
        cuts[t].dc[h] = ybus[(size_t)P.dc[h].t * T + t] - ybus[(size_t)P.dc[h].f * T + t];
    }
    return nu;
  }
  vector<double> acf;  // flows of the current solution [4 (branch * T + t)]
  // ---- integer steps of the shunts
  void round_shunts() {
    vector<vector<int>> at(nb);
    for (size_t h = 0; h < P.sh.size(); ++h) at[P.sh[h].bus].push_back((int)h);
    step.assign(P.sh.size() * T, 0);
    bfix.assign((size_t)nb * T, 0.0);
    for (int i = 0; i < nb; ++i)
      if (!at[i].empty()) {
        auto h = at[i];
        std::sort(h.begin(), h.end(), [&](int a, int b) { return std::fabs(P.sh[a].b) > std::fabs(P.sh[b].b); });
        for (int t = 0; t < T; ++t) {
          const double r = st[t].b[i];
          double b = 0;
          for (size_t q = 0; q < h.size(); ++q) {
            const Shunt& s = P.sh[h[q]];
            int v = s.lo;
            if (s.b != 0) {
              const double x = (r - b) / s.b;
              v = q + 1 == h.size() ? (int)std::lround(x) : (int)std::floor(x + 1e-6);
              v = std::min(std::max(v, s.lo), s.hi);
            }
            step[(size_t)h[q] * T + t] = v;
            b += s.b * v;
          }
          bfix[(size_t)i * T + t] = b;
        }
      }
    fixb = true;
  }
  Solution assemble() const {
    Solution S;
    S.init(P);
    for (int t = 0; t < T; ++t) {
      const State& s = st[t];
      for (int i = 0; i < nb; ++i) {
        S.v[(size_t)i * T + t] = std::min(std::max(s.v[i], P.bus[i].lo), P.bus[i].hi);
        S.th[(size_t)i * T + t] = s.th[i];
      }
      for (int k = 0; k < nl; ++k) {
        S.tm[(size_t)k * T + t] = std::min(std::max(s.tm[k], P.br[k].tmlo), P.br[k].tmhi);
        S.ta[(size_t)k * T + t] = std::min(std::max(s.ta[k], P.br[k].talo), P.br[k].tahi);
        S.on[(size_t)k * T + t] = on[k];
      }
      for (size_t h = 0; h < P.dc.size(); ++h) {
        S.pdc[h * T + t] = s.pdc[h];
        S.qdf[h * T + t] = s.qdf[h];
        S.qdt[h * T + t] = s.qdt[h];
      }
    }
    if (!step.empty()) S.step = step;
    S.u = pl.u;
    for (int j = 0; j < nd; ++j)
      for (int t = 0; t < T; ++t) {
        const size_t i = P.at(j, t);
        const State& s = st[t];
        S.pon[i] = pl.u[i] ? s.p[j] : 0;
        S.q[i] = s.q[j];
        for (int k = 0; k < 8; ++k) S.r[k][i] = std::max(0.0, s.r[k][j]);
        // the limits of the device hold exactly: rounding in the optimizer may leave 1e-8 too much
        // the first ones give way
        const Dev& d = P.dev[j];
        const double pm = P.pmax[i], pn = P.pmin[i];
        auto trim = [&](std::initializer_list<int> ks, double most) {
          double e = -std::max(most, 0.0);
          for (int k : ks) e += S.r[k][i];
          for (int k : ks)
            if (e > 0) {
              const double q = std::min(S.r[k][i], e);
              S.r[k][i] -= q;
              e -= q;
            }
        };
        if (pl.u[i]) {
          double& p = S.pon[i];
          p = std::min(std::max(p, pn), std::max(pn, pm));
          const double hi = pm - p, lo = p - pn;
          trim({RGU}, d.cap[0]);
          trim({SCR, RGU}, d.cap[2]);
          trim({RRU, SCR, RGU}, std::min(d.cap[4], d.pr ? hi : lo));
          trim({RGD}, d.cap[1]);
          trim({RRD, RGD}, std::min(d.cap[5], d.pr ? lo : hi));
        } else {
          const double left = pm - pl.traj[i];
          trim({NSC}, d.cap[3]);
          trim({RUF, NSC}, std::min(d.cap[6], left));
          trim({RDF}, std::min(d.cap[7], left));
        }
      }
    // reactive reserves cost nothing: offer all that is left
    for (auto& Z : P.qz)
      for (int t = 0; t < T; ++t)
        if (Z.req[0][t] > 0 || Z.req[1][t] > 0)
          for (int j : Z.dev) {
            const size_t i = P.at(j, t);
            const Dev& d = P.dev[j];
            const int A = pl.act[i];
            if (!A || d.lin) continue;
            const double q = S.q[i], p = S.pon[i] + pl.traj[i];
            double up = P.qmax[i] * A - q, dn = q - P.qmin[i] * A;
            if (d.cone_hi) {
              up = std::min(up, d.q0h * A + d.bh * p - q);
              dn = std::min(dn, q - d.q0l * A - d.bl * p);
            }
            if (P.rc[QRU][i] <= 0) S.r[QRU][i] = std::max(0.0, (d.pr ? up : dn) - 1e-10);
            if (P.rc[QRD][i] <= 0) S.r[QRD][i] = std::max(0.0, (d.pr ? dn : up) - 1e-10);
          }
    return S;
  }
  void acflows(const Solution& S) {
    acf.resize(4 * (size_t)nl * T);
#pragma omp parallel for
    for (int k = 0; k < nl; ++k)
      for (int t = 0; t < T; ++t) {
        const Branch& b = P.br[k];
        const size_t i = (size_t)k * T + t;
        double* f = &acf[4 * i];
        if (S.on[i])
          branch_flow(b, S.tm[i], S.ta[i], S.v[(size_t)b.f * T + t], S.v[(size_t)b.t * T + t],
                      S.th[(size_t)b.f * T + t] - S.th[(size_t)b.t * T + t], f);
        else
          f[0] = f[1] = f[2] = f[3] = 0;
      }
  }
  // ---- reserves of the zones that the grids leave out: a plain allocation meets all requirements unless there is not
  // enough
  vector<unsigned char> zon;  // [zone * T + t]: reserve rows that are modelled, one bit each
  vector<char> zcostly;       // zones with paid reserves
  void init_zones() {
    const int nz = (int)P.pz.size();
    zon.assign((size_t)nz * T, 0);
    zcostly.assign(nz, 0);
    bool multi = false;
    for (auto& b : P.bus) multi |= b.pz.size() > 1;
    if (multi) {
      std::fill(zon.begin(), zon.end(), 63);
      zcostly.assign(nz, 1);
      return;
    }
    for (int z = 0; z < nz; ++z)
      for (int j : P.pz[z].dev)
        for (int k = 0; k < 8 && !zcostly[z]; ++k)
          for (int t = 0; t < T; ++t)
            if (P.rc[k][P.at(j, t)] > 0) {
              zcostly[z] = 1;
              break;
            }
  }
  // uses free offers only; returns the rows that run short, one bit each
  unsigned allocate(Solution& S, int z, int t) const {
    const Zone& Z = P.pz[z];
    double ca = 0, cb = 0;
    const size_t n = Z.dev.size();
    vector<double> keep;
    unsigned wl = 0;
    double cl = 1e300;
    auto take = [&] {
      keep.resize(8 * n);
      for (size_t q = 0; q < n; ++q)
        for (int k = 0; k < 8; ++k) keep[8 * q + k] = S.r[k][P.at(Z.dev[q], t)];
    };
    auto put = [&] {
      for (size_t q = 0; q < n; ++q)
        for (int k = 0; k < 8; ++k) S.r[k][P.at(Z.dev[q], t)] = keep[8 * q + k];
    };
    if (zon[(size_t)z * T + t] == 63) {
      wl = shortage(S, z, t, cl);
      take();
    }
    unsigned w = greedy(S, z, t, false, ca);
    if (ca > 0) {
      if (ca < cl) {
        cl = ca;
        wl = w;
        take();
      }
      w = greedy(S, z, t, true, cb);
      if (cl <= cb) {
        put();
        return wl;
      }
    } else if (cl < ca) {
      put();
      return wl;
    }
    return w;
  }
  // cost of the reserves that are missing with the offers in S, and the rows concerned
  unsigned shortage(const Solution& S, int z, int t, double& cost) const {
    const Zone& Z = P.pz[z];
    double cons = 0, big = 0, s[8] = {};
    for (int j : Z.dev) {
      const size_t i = P.at(j, t);
      const double p = S.pon[i] + pl.traj[i];
      if (P.dev[j].pr)
        big = std::max(big, p);
      else
        cons += p;
      for (int k = 0; k < 8; ++k) s[k] += S.r[k][i];
    }
    unsigned w = 0;
    cost = 0;
    auto lack = [&](int k, double need, double has, double c) {
      if (c > 0 && need > has) {
        cost += c * (need - has);
        if (need - has > 1e-7) w |= 1u << k;
      }
    };
    const double r1 = Z.s[0] * cons, r2 = r1 + Z.s[2] * big, r3 = r2 + Z.s[3] * big;
    lack(0, r1, s[RGU], Z.c[0]);
    lack(1, r2, s[RGU] + s[SCR], Z.c[2]);
    lack(2, r3, s[RGU] + s[SCR] + s[NSC], Z.c[3]);
    lack(4, Z.s[1] * cons, s[RGD], Z.c[1]);
    lack(3, Z.req[0][t], s[RRU] + s[RUF], Z.c[4]);
    lack(5, Z.req[1][t], s[RRD] + s[RDF], Z.c[5]);
    return w;
  }
  unsigned greedy(Solution& S, int z, int t, bool ramp,
                  double& cost) const {  // ramp: ramping reserves before regulation down
    const Zone& Z = P.pz[z];
    double cons = 0, big = 0;
    for (int j : Z.dev) {
      const size_t i = P.at(j, t);
      const double p = S.pon[i] + pl.traj[i];
      if (P.dev[j].pr)
        big = std::max(big, p);
      else
        cons += p;
    }
    const double E = 1e-10;
    const double R1 = Z.s[0] * cons, R2 = R1 + Z.s[2] * big, R3 = R2 + Z.s[3] * big, D1 = Z.s[1] * cons;
    double s1 = 0, s2 = 0, s3 = 0, s4 = 0, d1 = 0, d2 = 0;
    const auto room = [&](int j, size_t i, bool up) {
      const double q = P.dev[j].pr == up ? P.pmax[i] - S.pon[i] : S.pon[i] - P.pmin[i];
      return std::max(0.0, q - E);
    };
    const double sl = 1 + 1e-9;
    const bool paid = zcostly[z];
    auto fr = [&](int k, size_t i, double c) { return paid && P.rc[k][i] > 0 ? 0.0 : c; };
    for (int j : Z.dev) {
      const size_t i = P.at(j, t);
      for (int k = 0; k < 8; ++k) S.r[k][i] = 0;
      if (!pl.u[i]) continue;
      const double* c = P.dev[j].cap;
      const double h = room(j, i, true), a = std::min(std::min(c[0], c[2]), std::min(c[4], h)),
                   x = fr(RGU, i, std::max(0.0, std::min(a, R1 * sl - s1)));
      S.r[RGU][i] = x;
      s1 += x;
    }
    s2 = s1;
    auto scr = [&](double want) {
      for (int j : Z.dev) {
        const size_t i = P.at(j, t);
        if (!pl.u[i]) continue;
        const double* c = P.dev[j].cap;
        const double h = room(j, i, true), a = std::min(std::min(c[2], c[4]), h) - S.r[RGU][i] - S.r[SCR][i],
                     x = fr(SCR, i, std::max(0.0, std::min(a, want - s2)));
        S.r[SCR][i] += x;
        s2 += x;
      }
    };
    scr(R2 * sl);
    s3 = s2;
    for (int j : Z.dev) {
      const size_t i = P.at(j, t);
      const Dev& d = P.dev[j];
      if (pl.u[i] || !d.pr) continue;
      const double x =
          std::max(0.0, std::min(std::min(std::min(d.cap[3], d.cap[6]), P.pmax[i] - pl.traj[i] - E), R3 * sl - s3)) *
          (paid && P.rc[NSC][i] > 0 ? 0 : 1);
      S.r[NSC][i] = x;
      s3 += x;
    }
    if (s3 < R3) {
      const double n = s3 - s2;
      scr(R3 * sl - n);
      s3 = s2 + n;
    }
    for (int j : Z.dev) {
      const size_t i = P.at(j, t);
      const Dev& d = P.dev[j];
      if (pl.u[i]) {
        const double x = std::max(0.0, std::min(std::min(d.cap[4], room(j, i, true)) - S.r[RGU][i] - S.r[SCR][i],
                                                Z.req[0][t] * sl - s4)) *
                         (paid && P.rc[RRU][i] > 0 ? 0 : 1);
        S.r[RRU][i] = x;
        s4 += x;
      } else if (d.pr) {
        const double x = std::max(0.0, std::min(std::min(d.cap[6], P.pmax[i] - pl.traj[i] - E) - S.r[NSC][i],
                                                Z.req[0][t] * sl - s4)) *
                         (paid && P.rc[RUF][i] > 0 ? 0 : 1);
        S.r[RUF][i] = x;
        s4 += x;
      }
    }
    if (ramp) {
      for (int j : Z.dev) {
        const size_t i = P.at(j, t);
        const Dev& d = P.dev[j];
        if (pl.u[i] || d.pr || (paid && P.rc[RDF][i] > 0)) continue;
        const double x = std::max(0.0, std::min(std::min(d.cap[7], P.pmax[i] - pl.traj[i] - E), Z.req[1][t] * sl - d2));
        S.r[RDF][i] = x;
        d2 += x;
      }
      // first what regulation cannot use
      for (int pass = 0; pass < 2; ++pass)
        for (int j : Z.dev) {
          const size_t i = P.at(j, t);
          const Dev& d = P.dev[j];
          if (!pl.u[i] || (paid && P.rc[RRD][i] > 0)) continue;
          const double all = std::min(d.cap[5], room(j, i, false)),
                       x = std::max(0.0, std::min((pass ? all : std::max(0.0, all - d.cap[1])) - S.r[RRD][i],
                                                  Z.req[1][t] * sl - d2));
          S.r[RRD][i] += x;
          d2 += x;
        }
    }
    for (int j : Z.dev) {
      const size_t i = P.at(j, t);
      const Dev& d = P.dev[j];
      if (pl.u[i]) {
        const double x = std::max(0.0, std::min(d.cap[1], std::min(d.cap[5], room(j, i, false)) - S.r[RRD][i]));
        const double y = fr(RGD, i, std::min(x, std::max(0.0, D1 * sl - d1)));
        S.r[RGD][i] = y;
        d1 += y;
      }
    }
    if (!ramp)
      for (int j : Z.dev) {
        const size_t i = P.at(j, t);
        const Dev& d = P.dev[j];
        const double left = std::max(0.0, Z.req[1][t] * sl - d2);
        if (pl.u[i]) {
          const double x = std::max(0.0, std::min(std::min(d.cap[5], room(j, i, false)) - S.r[RGD][i], left)) *
                           (paid && P.rc[RRD][i] > 0 ? 0 : 1);
          S.r[RRD][i] = x;
          d2 += x;
        } else if (!d.pr) {
          const double x = std::max(0.0, std::min(std::min(d.cap[7], P.pmax[i] - pl.traj[i] - E), left)) *
                           (paid && P.rc[RDF][i] > 0 ? 0 : 1);
          S.r[RDF][i] = x;
          d2 += x;
        }
      }
    return shortage(S, z, t, cost);
  }
  // Fill the reserves of the zones that are left out; those that run short are modelled from now on. Returns the
  // periods to solve again.
  vector<int> reserves(Solution& S) {
    vector<int> again;
    const int nz = (int)P.pz.size();
    for (int t = 0; t < T; ++t) {
      bool a = false;
      for (int z = 0; z < nz; ++z) {
        unsigned char& c = zon[(size_t)z * T + t];
        if (zcostly[z] && c) continue;
        const unsigned m = allocate(S, z, t);
        if (m & ~(unsigned)c) {
          c = 63;
          a = true;
        }
      }
      if (a) again.push_back(t);
    }
    return again;
  }
  Swept settle(const vector<int>& ts, double mu0,
               double gap) {  // grids, then once more those where a reserve ran short
    vector<int> todo;
    for (int t : ts)
      if (solved[t] != number(t)) todo.push_back(t);
    Swept a = sweep(todo, false, mu0, gap);
    a.n = (int)todo.size();
    Solution S = assemble();
    const auto more = reserves(S);
    if (!more.empty()) {
      const Swept b = sweep(more, false, std::max(mu0, 0.1), gap);
      a.iters += b.iters;
      a.time += b.time;
      a.bad += b.bad;
      a.n += (int)more.size();
    }
    return a;
  }
  Score judge(Solution& S, Evaluated& ev) {
    S = assemble();
    for (int z = 0; z < (int)P.pz.size(); ++z)
      for (int t = 0; t < T; ++t)
        if (!(zcostly[z] && zon[(size_t)z * T + t])) allocate(S, z, t);
    Score z = evaluate(P, S, *sec, nullptr, 1e300, &ev, true);
    acflows(S);
    if (z.ok && z.z > bz) {
      std::lock_guard<std::mutex> l(guard);
      bz = z.z;
      best = S;
      bestz = z;
      save_best();
    }
    return z;
  }

  // ---- line switching: a branch changes its status for the whole horizon
  uint64_t onsig = 0;
  void topology() {
    vector<signed char> b((size_t)nl * T);
    onsig = 1469598103934665603ull;
    for (int k = 0; k < nl; ++k) {
      onsig = (onsig ^ (uint64_t)(on[k] + 1)) * 1099511628211ull;
      for (int t = 0; t < T; ++t) b[(size_t)k * T + t] = on[k];
    }
    sec->factors(b.data(), 0, fac);
  }
  bool secure() const {
    vector<char> bridge;
    if (!sec->connected(reinterpret_cast<const signed char*>(on.data()), 1, &bridge)) return false;
    for (auto& c : P.ctg)
      if (c.br >= 0 && on[c.br] && bridge[c.br]) return false;
    return true;
  }
  // What a change of status would be worth at the present prices: the flows of the branch are bought at one end and
  // sold at the other.
  vector<std::pair<double, int>> toggles(const Solution& S) const {
    vector<double> v(nl, 0.0);
#pragma omp parallel for schedule(static)
    for (int k = 0; k < nl; ++k) {
      const Branch& b = P.br[k];
      double s = 0;
      for (int t = 0; t < T; ++t) {
        double g[4];
        const double* f = &acf[4 * ((size_t)k * T + t)];
        if (!on[k]) {
          branch_flow(b, b.tm0, b.ta0, S.v[(size_t)b.f * T + t], S.v[(size_t)b.t * T + t],
                      S.th[(size_t)b.f * T + t] - S.th[(size_t)b.t * T + t], g);
          f = g;
        }
        const double w = st[t].lp[b.f] * f[0] + st[t].lq[b.f] * f[1] + st[t].lp[b.t] * f[2] + st[t].lq[b.t] * f[3],
                     over =
                         std::max(0.0, std::sqrt(std::max(f[0] * f[0] + f[1] * f[1], f[2] * f[2] + f[3] * f[3])) - b.S);
        s += P.dt[t] * (on[k] ? w : -w - P.cs * over);
      }
      v[k] = s - (on[k] == b.on0 ? (on[k] ? b.coff : b.con) : -(on[k] ? b.con : b.coff));
    }
    vector<std::pair<double, int>> r;
    for (int k = 0; k < nl; ++k)
      if (v[k] > 0) r.push_back({v[k], k});
    std::sort(r.rbegin(), r.rend());
    return r;
  }

  // Takes out one or two runs of units, or brings one in, so that the others have to rearrange themselves.
  std::mt19937_64 rng{1};
  void ruin(int kind) {
    forced.clear();
    struct Run {
      int j, a, b;
    };
    vector<Run> on_, off_;
    for (int j = 0; j < nd; ++j) {
      const Dev& d = P.dev[j];
      if (!cand[j] || !d.pr || (d.csu <= 0 && d.con <= 0)) continue;
      const signed char* u = &pl.u[P.at(j, 0)];
      for (int t = 0; t < T;) {
        int e = t;
        while (e < T && u[e] == u[t]) ++e;
        (u[t] ? on_ : off_).push_back({j, t, e});
        t = e;
      }
    }
    auto pick = [&](vector<Run>& v) {
      const Run r = v[rng() % v.size()];
      return r;
    };
    for (int n = kind == 1 ? 2 : 1; n > 0; --n) {
      auto& v = kind == 2 ? off_ : on_;
      if (v.empty()) break;
      for (int tr = 0; tr < 20; ++tr) {
        Run r = pick(v);
        const int j = r.j;
        bool dup = false;
        for (auto& f : forced) dup |= f.first == j;
        if (dup) continue;
        vector<signed char> u(&pl.u[P.at(j, 0)], &pl.u[P.at(j, 0)] + T);
        // a stretch of the time off
        if (kind == 2) {
          const int len = std::max(1, (int)(r.b - r.a) / (1 + (int)(rng() % 4))),
                    s = r.a + (int)(rng() % (r.b - r.a - len + 1));
          r.a = s;
          r.b = s + len;
        }
        bool free = true;
        for (int t = r.a; t < r.b; ++t) {
          u[t] = kind == 2;
          free &= kind == 2 ? P.uhi[P.at(j, t)] != 0 : P.ulo[P.at(j, t)] == 0;
        }
        if (!free) continue;
        Scheduler S(P);
        Prices w;
        if (dix[j] < 0 || !S.windows_ok(j, u.data())) continue;
        fill(j, w);
        if (!S.plan(j, w, u.data()).ok) continue;
        forced.push_back({j, u});
        break;
      }
    }
  }

  void run() {
    init_zones();
    topology();
    cand.assign(nd, 0);
    ramped = cand;
    for (int j = 0; j < nd; ++j) {
      bool free = false, pm = false;
      for (int t = 0; t < T; ++t) {
        free |= !P.ulo[P.at(j, t)];
        pm |= P.pmin[P.at(j, t)] > 1e-9;
      }
      const Dev& d = P.dev[j];
      bool ramp = false;
      for (int t = 0; t < T; ++t)
        if (t)
          ramp |= d.ru * P.dt[t] < P.pmax[P.at(j, t)] - P.pmin[P.at(j, t - 1)] - 1e-9 ||
                  d.rd * P.dt[t] < P.pmax[P.at(j, t - 1)] - P.pmin[P.at(j, t)] - 1e-9;
      ramped[j] = ramp;
      cand[j] = d.pr || pm || !d.u0 || ramp;
    }
    for (int j = 0; j < nd; ++j)
      if (!cand[j]) {
        for (int t = 0; t < T; ++t) pl.u[P.at(j, t)] = P.uhi[P.at(j, t)];
        pl.bounds(P, j);
      }
    if (o.time < 1e8) stop = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(o.time));
    banned.assign(nd, 0);
    rest.assign(nd, 2);
    Swept a = sweep(all(), true, 1, 1e-5);
    log("relaxed: %.2f  (%d iterations, %d failed, %.2f s)", a.obj, a.iters, a.bad, a.time);
    // a line that has to be switched shows already here
    if (o.sw)
      for (bool again = true; again && !late();) {
        again = false;
        Solution S = assemble();
        acflows(S);
        int n = 0;
        for (auto& q : toggles(S)) {
          if (++n > 5 || q.first < 0.01 * std::fabs(a.obj) || late()) break;
          const int k = q.second;
          on[k] ^= 1;
          if (!secure()) {
            on[k] ^= 1;
            continue;
          }
          topology();
          const auto st0 = st;
          const Swept b = sweep(all(), true, 1, 1e-5);
          const bool good = b.obj > a.obj + 1e-3 * std::fabs(a.obj);
          log("switch %s %s: predicted %.0f, relaxed %.2f%s  (%d iterations, %d failed, %.2f s)", P.br[k].uid.c_str(),
              on[k] ? "on" : "off", q.first, b.obj, good ? "" : " (undone)", b.iters, b.bad, b.time);
          if (good) {
            a = b;
            again = true;
            break;
          }
          on[k] ^= 1;
          topology();
          st = st0;
        }
      }
    bool lack = false;
    {  // reserves that run short belong into the prices from which the schedule is made
      const Plan keep = pl;
      for (int j = 0; j < nd; ++j)
        if (cand[j])
          for (int t = 0; t < T; ++t) pl.u[P.at(j, t)] = P.uhi[P.at(j, t)] && st[t].p[j] > 1e-6;
      Solution S = assemble();
      lack = !reserves(S).empty();
      pl = keep;
      if (lack) {
        for (auto& c : zon) c = 63;
        const auto before = st;
        ownu = true;
        chill.assign(T, 1);
        a = sweep(all(), true, 1, 1e-5, nb > 10000 ? o.hugeit : 150);
        ownu = false;
        if (o.soft > 0) {
          worth.assign(T, {});
          prices();
          soft = o.soft;
        }
        for (int t = 0; t < T; ++t)
          if (poor[t]) st[t] = before[t];
        log("relaxed with reserves: %.2f  (%d iterations, %d failed, %.2f s)", a.obj, a.iters, a.bad, a.time);
      }
    }
    screen(true, 1);
    responses();
    predict_from_states();
    log("price responses between %zu buses", gbus.size());
    Moved m = improve(1, 6, true);
    log("schedule: %d changes", m.flips);
    a = sweep(all(), false, lack ? 0.1 : 1, 1e-5, 150, o.passes > 0);
    log("fixed: %.2f  (%d iterations, %d failed, %.2f s)", a.obj, a.iters, a.bad, a.time);
    // keep enough time for a complete solution
    double tpass = 0;
    for (int k = 0; k < o.passes && !late(); ++k) {
      if ((k ? since(t0) + 2.5 * tpass : since(t0) + 1.3 * a.time) > 0.5 * o.time) break;
      const auto tk = Clock::now();
      // reserves that run short with this schedule: put a price on them, then schedule again
      Solution S = assemble();
      const auto more = reserves(S);
      if (more.empty() && (!(lack && k == 0) || (nb > 10000 && soft > 0)))
        break;  // huge networks: the first round does the same, with outages
      const bool rough = nb > 10000;
      if (!more.empty()) a = sweep(more, false, 0.1, 1e-5, 150, rough);
      // devices that pay only with these prices
      const vector<char> had = look;
      screen(false, 1);
      for (int j = 0; j < nd; ++j) look[j] |= had[j];
      // a handful of changes needs no grids of their own
      responses();
      predict_from_states();
      const double t2 = since(tk);
      m = improve(1, 6, k == 0);
      if (o.verbose > 1) log("  responses until %.2f s, schedule until %.2f s", t2, since(tk));
      vector<int> todo;
      for (int t = 0; t < T; ++t)
        if (solved[t] != number(t)) todo.push_back(t);
      if (m.flips + m.paths < nd / 200) {
        log("reserves: %d changes", m.flips);
        break;
      }
      a = sweep(todo, false, 0.1, 1e-5, 150, rough);
      log("reserves: %zu periods priced, %d changes, %.2f  (%d iterations, %d failed, %.2f s)", more.size(), m.flips,
          a.obj, a.iters, a.bad, a.time);
      tpass = since(tk);
    }
    round_shunts();
    Solution S;
    Evaluated ev;
    double frac = 1;
    int fruitless = 0;
    a = settle(all(), o.mu, o.gap);
    Score z = judge(S, ev);
    log("round 0: z %.2f (%d it, %d failed, %.2f s)", z.z, a.iters, a.bad, a.time);
    if (o.verbose > 1 || !z.ok) z.print();
    struct Point {
      vector<char> on;
      vector<uint64_t> solved, cutver;
      vector<vector<float>> cutflow;
      Plan pl;
      vector<State> st;
      vector<double> wlo, whi, ybus;
      vector<Cuts> cuts;
      Solution S;
      Evaluated ev;
      vector<double> acf;
      double z;
      int calm = 0;
      vector<double> zt;
      vector<uint64_t> plan;
      double ctg = 0;
    };
    auto plans = [&] {
      vector<uint64_t> v(T);
      for (int t = 0; t < T; ++t) v[t] = number(t, true);
      return v;
    };
    Point c{on,   solved, cutver, cutflow, pl,  st, wlo,  whi,     ybus,
            cuts, S,      ev,     acf,     z.z, 0,  z.zt, plans(), z.worst + z.mean};
    auto back_to = [&] {
      const bool topo = on != c.on;
      on = c.on;
      if (topo) topology();
      solved = c.solved;
      cutver = c.cutver;
      cutflow = c.cutflow;
      pl = c.pl;
      st = c.st;
      wlo = c.wlo;
      whi = c.whi;
      ybus = c.ybus;
      cuts = c.cuts;
      S = c.S;
      ev = c.ev;
      acf = c.acf;
    };
    vector<int> tried(nl, -100);
    int nsw = 0;
    // tries the changes of status that promise most, one after the other
    auto switching = [&](int tests, double least) {
      int kept = 0;
      const double tol = std::max(1.0, 1e-8 * std::fabs(c.z));
      for (bool again = true; again && !late();) {
        again = false;
        auto list = toggles(S);
        vector<int> open;
        for (auto& q : list)
          if (q.first >= least && !on[q.second] && tried[q.second] < 0) open.push_back(q.second);
        if (open.size() < 3)
          open.clear();
        else
          list.insert(list.begin(), {1e300, -1});
        for (auto& q : list) {
          if (q.second < 0) {  // all branches that are worth closing at once
            const auto ts = Clock::now();
            for (int k : open) on[k] ^= 1;
            topology();
            a = settle(all(), 10 * o.mu, o.gap);
            Score z = judge(S, ev);
            if (z.ok && !P.ctg.empty() && !late()) {
              for (auto& f : cutflow) f.clear();
              make_cuts(S, ev);
              settle(all(), o.mu, o.gap);
              z = judge(S, ev);
            }
            const bool good = z.ok && z.z - c.z > tol;
            log("switch %zu branches on: got %.0f%s | %.2f s", open.size(), z.z - c.z, good ? "" : " (undone)",
                since(ts));
            if (good) {
              c = Point{on,   solved, cutver, cutflow, pl,  st, wlo,  whi,     ybus,
                        cuts, S,      ev,     acf,     z.z, 0,  z.zt, plans(), z.worst + z.mean};
              ++kept;
              ++nsw;
              again = true;
              break;
            }
            back_to();
            for (int k : open) tried[k] = 0;
            continue;
          }
          if (tests <= 0 || q.first < least || late()) break;
          const int k = q.second;
          if (tried[k] >= nsw - 3 && tried[k] >= 0 && nsw > 0 && tried[k] > 0) continue;
          if (tried[k] >= 1 << 20) continue;
          on[k] ^= 1;
          if (!secure()) {
            on[k] ^= 1;
            tried[k] = 1 << 20;
            continue;
          }
          --tests;
          tried[k] = nsw;
          const auto ts = Clock::now();
          topology();
          a = settle(all(), 10 * o.mu, o.gap);
          Score z = judge(S, ev);
          const double first = z.z - c.z;
          if (z.ok && first > -std::max(0.5 * q.first, 1e-4 * std::fabs(c.z)) && !P.ctg.empty() && !late()) {
            for (auto& f : cutflow) f.clear();
            make_cuts(S, ev);
            const Swept b = settle(all(), o.mu, o.gap);
            a.iters += b.iters;
            a.bad += b.bad;
            z = judge(S, ev);
          }
          const bool good = z.ok && z.z - c.z > tol;
          log("switch %s %s: predicted %.0f, got %.0f, then %.0f%s | %d it, %d failed, %.2f s", P.br[k].uid.c_str(),
              on[k] ? "on" : "off", q.first, first, z.z - c.z, good ? "" : " (undone)", a.iters, a.bad, since(ts));
          if (good) {
            c = Point{on,   solved, cutver, cutflow, pl,  st, wlo,  whi,     ybus,
                      cuts, S,      ev,     acf,     z.z, 0,  z.zt, plans(), z.worst + z.mean};
            ++kept;
            ++nsw;
            again = true;
            break;
          }
          back_to();
          if (first < -3e-5 * std::fabs(c.z)) tried[k] = 1 << 20;
        }
      }
      return kept;
    };
    Point base = c;
    int kicks = 0, lost = 0, since_kick = 0, slow = 0;
    bool away = false, swept = false, paired = false, pairnow = false;
    for (int r = 1; r <= o.rounds && !late(); ++r) {
      const auto tr = Clock::now();
      round_ = r;
      if (soft > 0 && r > 1) soft = std::max(0.01, soft * o.softfall);
      ++since_kick;
      bool jump = false;
      // ways out of a local optimum: schedule once more from the relaxation, now with the outage rows that are known; a
      // wider price for spare reserves; or force a few changes
      int kind = -1;
      double wide = 1;
      if (away && since_kick == 1) {
        jump = true;
        for (int& b : banned) b = 0;
        static const double width[] = {1, 0.4, 2, 0.7};
        if (nb > 1000 && soft > 0) {
          kind = kicks % 2;
          wide = width[kicks / 2 % 4];
        } else
          kind = kicks % 8;
        if (kind == 1 && !(soft > 0)) kind = 2;
        if (kind == 1) soft = o.soft * wide;
      }
      const double tol = 1e-8 * std::fabs(c.z), eps = std::max(1.0, tol);
      m = Moved();
      const int nu = make_cuts(S, ev);
      size_t nr = 0;
      for (auto& q : cuts) nr += q.rows.size();
      if (kind == 0) {
        ownu = true;
        chill.assign(T, 1);
        const Swept q = sweep(all(), true, 1, 1e-5);
        ownu = false;
        if (soft > 0) {
          prices();
          soft = o.soft * wide;
        }
        screen(true, 1);
        responses();
        predict_from_states();
        m = improve(1, 6, true);
        log("relaxed again: %.2f  (%d iterations, %d failed, %.2f s), %d changes", q.obj, q.iters, q.bad, q.time,
            m.flips);
      } else {
        screen(false, eps);
        if ((jump || pairnow) && std::count(cand.begin(), cand.end(), 1) < 1500) look = cand;
        const double t1 = since(tr);
        responses();
        predict_from_states();
        if (kind > 1) ruin(kicks % 3);
        const double t2 = since(tr);
        bool joint = false;
        if (capsleep-- <= 0) {
          capsleep = 0;
          joint = caps(eps, pre) > 0;
        }
        if (joint) capsleep = o.capsrest;
        m = improve(eps, 3, false, jump ? 1.0 : frac);
        forced.clear();
        if (pairnow) {
          pairs(eps, m, std::max(2.0, o.pairtime * std::min(o.time, 1e5)));
          for (int j : m.who)
            if (ramped[j]) {
              if (!follows(j, &pcur[P.at(j, 0)])) {
                Scheduler S(P);
                Prices w;
                fill(j, w, true);
                const Path b = S.plan(j, w, &pl.u[P.at(j, 0)]);
                if (b.ok) std::copy(b.p.begin(), b.p.end(), &pcur[P.at(j, 0)]);
              }
              setpath(j, &pcur[P.at(j, 0)]);
            }
        }
        if (o.verbose > 1)
          log("  cuts and screen %.2f s, responses %.2f s (%zu buses), schedule %.2f s: %d flips", t1, t2 - t1,
              gbus.size(), since(tr) - t2, m.flips);
      }
      const double tp = since(tr);
      const double mur = m.flips + m.paths > 30 ? 10 * o.mu : o.mu;  // many changes: start further inside
      vector<uint64_t> plan(T);
      vector<char> fresh_(T);
      for (int t = 0; t < T; ++t) {
        plan[t] = number(t, true);
        fresh_[t] = solved[t] != number(t);
      }
      a = settle(all(), mur, o.gap);
      z = judge(S, ev);
      quiet.resize(T, 0);
      if (z.zt.size() == (size_t)T && c.zt.size() == (size_t)T)
        for (int t = 0; t < T; ++t) {
          if (plan[t] != c.plan[t])
            quiet[t] = 0;
          else if (fresh_[t])
            quiet[t] = z.zt[t] - c.zt[t] < o.quiet * std::fabs(c.z);
        }
      double got = z.z - c.z;
      bool ok = z.ok && (got > -tol || jump);
      const double first = got;
      int back = 0;
      vector<char> met(T, 0);
      // the changes overload branches after outages that the grids did not know: once more with these outages
      if (!ok && z.ok && !P.ctg.empty() && !late() &&
          z.worst + z.mean - c.ctg > std::max(0.3 * (m.gain - got), 1e-5 * std::fabs(c.z))) {
        const auto keep = cuts;
        for (auto& f : cutflow) f.clear();
        const vector<char> q0 = quiet;
        quiet.assign(T, 0);
        make_cuts(S, ev);
        quiet = q0;
        int fresh = 0;
        for (int t = 0; t < T; ++t) {
          std::set<std::pair<int, int>> had;
          for (auto& x : keep[t].rows) had.insert({keep[t].gk[x.g], x.l});
          for (auto& x : cuts[t].rows) {
            const std::pair<int, int> k{cuts[t].gk[x.g], x.l};
            if (!had.count(k) && seen[t].insert(k).second) {
              met[t] = 1;
              ++fresh;
            }
          }
        }
        const Swept b = settle(all(), 10 * o.mu, o.gap);
        a.iters += b.iters;
        a.bad += b.bad;
        a.time += b.time;
        a.n += b.n;
        z = judge(S, ev);
        const double g0 = got;
        got = z.z - c.z;
        ok = z.ok && (got > -tol || jump);
        log("  %d rows for outages that were not known: got %.0f, now %.0f", fresh, g0, got);
      }
      if (!ok && m.flips + m.paths > 1 &&
          !late()) {  // some of the changes were wrong: take back those that do not pay at the point they led to
        look.assign(nd, 0);
        for (int j : m.who) look[j] = 1;
        responses();
        predict_from_states();
        const Moved q = improve(eps, 2, false);
        back = q.flips + q.paths;
        if (m.who.size() <= 3)
          for (int j : q.who) {
            banned[j] = r + 1 + rest[j];
            rest[j] = std::min(2 * rest[j], 16);
          }
        if (back) {
          const Swept b = settle(all(), o.mu, o.gap);
          a.iters += b.iters;
          a.bad += b.bad;
          a.time += b.time;
          a.n += b.n;
          z = judge(S, ev);
          got = z.z - c.z;
          ok = z.ok && got > -tol;
        }
      }
      if (pairnow) {
        pairnow = false;
        if (got > 10 * tol && ok) paired = false;
      }
      log("round %d: z %.2f  best %.2f | %d flips %d paths, predicted %.0f, got %.0f%s%s | %zu rows (%d new) %d zones "
          "| %d periods, %d it, %d failed, %.2f + %.2f s",
          r, z.z, bz, m.flips, m.paths, m.gain, got,
          back ? (" (" + std::to_string((long long)first) + " before " + std::to_string(back) + " were taken back)")
                     .c_str()
               : "",
          ok ? "" : " (undone)", nr, nu,
          (int)std::count_if(zon.begin(), zon.end(), [](unsigned char c_) { return c_ != 0; }), a.n, a.iters, a.bad, tp,
          a.time);
      if (o.verbose > 1 || !z.ok) z.print();
      // batches that did not deliver get smaller, changes that fail on their own rest for a while
      const bool idle = m.who.empty();
      int calm = c.calm;
      if (!idle) {
        if (ok && !back)
          frac = std::min(1.0, 2 * frac);
        else if (m.who.size() <= 3) {
          if (!ok)
            for (int j : m.who) {
              banned[j] = std::max(banned[j], r + 1 + rest[j]);
              rest[j] = std::min(2 * rest[j], 16);
            }
          frac = std::min(1.0, 2 * frac);
        } else
          frac *= 0.3;
      }
      const bool gone = got <= 10 * tol;
      slow = got < 2e-6 * std::fabs(c.z) && !idle ? slow + 1 : 0;
      fruitless = !gone ? 0 : fruitless + 1;
      bool asleep = false;
      for (int b : banned) asleep |= b > r;
      if (idle) {
        frac = 1;
        if (asleep)
          for (int& b : banned) b = std::min(b, r);
        else
          ++calm;
      } else if (!gone)
        calm = 0;
      if (ok)
        c = Point{on,   solved, cutver, cutflow, pl,  st,   wlo,  whi,     ybus,
                  cuts, S,      ev,     acf,     z.z, calm, z.zt, plans(), z.worst + z.mean};
      else {
        back_to();
        c.calm = calm;
        for (int t = 0; t < T; ++t)
          if (met[t]) {
            cutflow[t].clear();
            c.cutflow[t].clear();
          }
      }
      if (o.sw && r == 2 && !late())
        if (switching(5, 1e-3 * std::fabs(c.z))) {
          calm = c.calm = fruitless = 0;
          frac = 1;
        }
      // the first schedule was made without outages: once the ones that matter are known, begin again from the
      // relaxation before polishing anything
      const bool soon = r == o.early && !away && kicks == 0 && nb > 1000 && nb <= o.earlymax && soft > 0 &&
                        !P.ctg.empty() && since(t0) < 0.4 * o.time;
      if (soon || calm >= 2 || fruitless >= (away ? 2 : o.patience) || slow >= 3 ||
          (away && since_kick >= 4 && c.z < base.z - 1e-4 * std::fabs(base.z))) {
        if (away) {
          const bool won = c.z > base.z + tol;
          log("kick %d: %.0f after %d rounds", kicks, c.z - base.z, since_kick);
          if (won) {
            base = c;
            lost = 0;
            swept = paired = false;
          } else {
            c = base;
            back_to();
            ++lost;
          }
          ++kicks;
          away = false;
          if (won) {
            c.calm = fruitless = slow = 0;
            frac = 1;
            continue;
          }
        }
        if (!soon && !paired && !late()) {
          paired = pairnow = true;
          c.calm = fruitless = slow = 0;
          frac = 1;
          continue;
        }
        // large networks: first a new schedule, which is cheaper
        if (!soon && o.sw && !swept && (kicks > 0 || nb <= 1000) && !late()) {
          swept = true;
          if (switching(o.sw, eps)) {
            swept = false;
            c.calm = fruitless = slow = 0;
            frac = 1;
            for (int& b : banned) b = std::min(b, r);
            continue;
          }
        }
        if (lost >= o.kicks || late()) break;
        base = c;
        away = true;
        since_kick = slow = 0;
        c.calm = fruitless = 0;
        frac = 1;
      }
    }
  }
};
}  // namespace uc
int main(int c, char** v) {
  if (c < 3) {
    std::puts(
        "usage: acuc problem.json solution.json [--time=s] [--threads=n] [--rounds=n] [--gap=x] [--verbose=n] "
        "[--trace=t]");
    return 2;
  }
  uc::Driver d;
  auto& o = d.o;
  for (int i = 3; i < c; ++i) {
    const char* e = std::strchr(v[i], '=');
    if (std::strncmp(v[i], "--", 2) || !e) {
      std::printf("unknown option %s\n", v[i]);
      return 2;
    }
    const std::string k(v[i] + 2, (size_t)(e - v[i] - 2));
    const double x = atof(e + 1);
    if (k == "rounds")
      o.rounds = (int)x;
    else if (k == "time")
      o.time = x;
    else if (k == "threads")
      o.threads = (int)x;
    else if (k == "verbose")
      o.verbose = (int)x;
    else if (k == "trace")
      o.trace = (int)x;
    else if (k == "gap")
      o.gap = x;
    else {
      std::printf("unknown option %s\n", v[i]);
      return 2;
    }
  }
  if (o.threads > 0) omp_set_num_threads(o.threads);
  d.file = v[2];
  try {
    d.watch();
    d.init(v[1]);
    d.run();
  } catch (const std::exception& e) {
    std::printf("error: %s\n", e.what());
    return 1;
  }
  if (d.bz <= -1e18) {
    std::puts("no feasible solution");
    return 1;
  }
  d.finish();
}
