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

// Security-constrained AC optimal power flow (GO Competition, Challenge 1).
//   scopf case [--threads=n] [--time=s] [--out=dir] [--rough=n] [--rounds=n] [--price=x] [--verbose=n]
#include <atomic>
#include <cstring>
#include <filesystem>
#include <map>
#include <numeric>

#include "ctg.hpp"
#include "mat.hpp"
using namespace scopf;

static constexpr double RATE = 5e-6;  // a second is worth this part of the total
static constexpr double budget = 8;   // seconds for one stage of the outage optimizer
// New rounds end at `soft`, so that there is time left to finish the best point. After `deadline` only outages without
// any valid state are optimized.
static Clock::time_point soft = Clock::time_point::max(), deadline = Clock::time_point::max();
static bool optional = false;  // the evaluation under way may be abandoned
static bool trace = false;     // print every task of the outage optimizer
static double floor_ = 0;      // cost of the base case alone, nearly a lower bound for the total

struct Eval {
  double cost = 0, base = 0, ctg = 0, total = 1e300, hard = 0;
  int clean = 0, opt = 0, unconv = 0, zero = 0, nostate = 0;
  double tpf = 0, trow = 0, topt = 0, copt = 0;
  double worst = 0;
  int its = 0;
  vector<CtgOut> pf;
  vector<float> pen;
  vector<vector<Row>> row;
  std::map<int, CtgSolver::Opt> sol;  // sol: optimized outages
};

struct Pool {  // private solver objects, one set per thread
  const Net& N;
  vector<std::unique_ptr<CtgSolver::Work>> W;
  std::map<int, vector<std::unique_ptr<BaseIpm>>> S;
  const int T;
  Pool(const Net& n, int t) : N(n), W(t), T(t) {}
  // threads per outage for n outages: more than one if there are fewer outages than threads
  int inner(int n) const {
    const double speed[4] = {1, 1.8, 3.1, 5};
    double best = 1e300;
    int w = 1;
    for (int q = 0; q < 4; ++q) {
      const int in = 1 << q, o = std::min(n, T / in);
      if (o < 1) break;
      const double t = ((n + o - 1) / o) / speed[q];
      if (t < 0.95 * best) {
        best = t;
        w = in;
      }
    }
    return w;
  }
  void ready(int in) {
    auto& v = S[in];
    if (v.empty()) v.resize(T);
  }
  BaseIpm& ipm(int in, int me) {
    auto& p = S.at(in)[me];
    if (!p) {
      IpmOpt o;
      o.threads = in;
      p = std::make_unique<BaseIpm>(N, o, in);
    }
    return *p;
  }
};

// strict: optimize every outage whose cheapest quick repair is worth it; otherwise only those that cost a millionth of
// the total
// out: if given, one file per thread that receives the solution text of its outages
// prev: results of an earlier round, from which the outage optimizer starts
// run, rest: if given, only outages with run[k] are solved and the others are taken from rest
Eval evaluate(const Net& N, CtgSolver& C, Pool& P, const Point& y, int T, bool strict, const vector<vector<Row>>& old,
              vector<FILE*>* out = nullptr, const Eval* prev = nullptr, const vector<char>* run = nullptr,
              const Eval* rest = nullptr) {
  Eval E;
  const int K = (int)N.ctg.size();
  E.pf.resize(K);
  E.pen.assign(K, 0);
  E.row.resize(K);
  const auto b = go::score(N, y, -1);
  E.cost = go::cost(N, y);
  E.base = 0.5 * b.pen;
  E.hard = b.hard;
  auto t = Clock::now();
  C.set_base(y);
  vector<int> todo;
  vector<double> cpu(T, 0.0);
  vector<CtgSolver::State> state(K);
  // the power flow of outage k back into W
  auto again = [&](int k, CtgSolver::Work& W, bool factor) {
    if (E.pf[k].status) return;
    if (state[k].v.empty())
      C.run(k, W);
    else
      C.restore(k, W, state[k], factor);
  };
#pragma omp parallel num_threads(T)
  {
    const int me = omp_get_thread_num();
    if (!P.W[me]) {
      P.W[me] = std::make_unique<CtgSolver::Work>();
      C.prepare(*P.W[me]);
    }
#pragma omp for schedule(dynamic, 4)
    for (int k = 0; k < K; ++k)
      if (!run || (*run)[k]) {
        E.pf[k] = C.run(k, *P.W[me]);
        const auto& q = E.pf[k];
        if (!out && q.status == 0 && !q.settled(go::PB[0] / N.base)) C.save(*P.W[me], q.delta, state[k]);
      }
  }
  E.tpf = since(t);
  t = Clock::now();
  const double b2 = go::PB[0] / N.base;
  vector<char> sel(K, 0);
  for (int k = 0; k < K; ++k)
    if (!run || (*run)[k]) {
      auto& q = E.pf[k];
      E.pen[k] = (float)q.pen;
      // no recourse after an outage: its state is the power flow
      if (go::strict_limits && !q.status) {
        E.pen[k] += (float)(go::PC[0] * N.base * q.over_v());
        continue;
      }
      if (!q.settled(b2)) {
        sel[k] = 1;
        todo.push_back(k);
      }
    }
  // overloads that together cannot change the total by more than a few parts per million stay as they are
  const double unit = 0.5 / std::max(K, 1), scale = E.cost + E.base;
  std::sort(todo.begin(), todo.end(), [&](int a, int b) { return E.pf[a].pen < E.pf[b].pen; });
  {
    double left = 3e-6 * scale;
    vector<int> keep;
    for (int k : todo) {
      const auto& q = E.pf[k];
      if (!q.status && q.vio < 5e-5 && std::fabs(q.lack) < 1e-6 && unit * q.pen < left) {
        left -= unit * q.pen;
        sel[k] = 0;
      } else
        keep.push_back(k);
    }
    todo.swap(keep);
  }
  std::atomic<int> its{0}, none{0};
  if (out) {
#pragma omp parallel for schedule(dynamic, 4) num_threads(T)
    for (int k = 0; k < K; ++k)
      if (!sel[k]) {
        const int me = omp_get_thread_num();
        const auto R = C.run(k, *P.W[me]);
        go::write_state((*out)[me], N, C.point(*P.W[me], R, k), N.ctg[k].label.c_str(), N.ctg[k].gen);
      }
  }
  auto finish = [&] {  // counts and totals, with the outages not solved here
    if (run)
      for (int k = 0; k < K; ++k)
        if (!(*run)[k]) {
          E.pf[k] = rest->pf[k];
          E.pen[k] = rest->pen[k];
          E.row[k] = rest->row[k];
          auto z = rest->sol.find(k);
          if (z != rest->sol.end()) E.sol[k] = z->second;
        }
    double s = 0;
    E.unconv = E.clean = E.opt = E.zero = 0;
    E.worst = 0;
    for (int k = 0; k < K; ++k) {
      const auto& q = E.pf[k];
      E.unconv += q.status != 0;
      E.clean += q.clean();
      s += E.pen[k];
      E.worst = std::max(E.worst, (double)E.pen[k]);
    }
    for (auto& z : E.sol) {
      ++E.opt;
      E.zero += z.second.s.pen < 1;
      E.hard = std::max(E.hard, z.second.s.hard);
    }
    E.ctg = 0.5 * s / std::max(K, 1);
    E.total = E.cost + E.base + E.ctg;
  };
  t = Clock::now();
  std::sort(todo.begin(), todo.end(), [&](int a, int b) {
    return E.pf[a].status != E.pf[b].status ? E.pf[a].status > E.pf[b].status : E.pf[a].pen > E.pf[b].pen;
  });
  const int m = (int)todo.size();
  const double enough = std::max(1.0, (strict ? 1e-7 : 1e-6) * scale / unit);
  vector<CtgSolver::Opt> best(m);
  vector<std::pair<int, int>> more;
  // in the first round the base case has not reacted yet: overloads go to it as they are, at full price
  vector<char> asis(m, 0);
  if (!prev && !strict)
    for (int q = 0; q < m; ++q) {
      const auto& R = E.pf[todo[q]];
      if (R.status == 0)
        for (auto& h : R.hit) asis[q] |= h.over > b2;
    }
  // the better of two results of one outage
  auto take = [](CtgSolver::Opt& a, CtgSolver::Opt&& b) {
    const int n = a.its + b.its;
    if (!b.x.v.empty() && (a.x.v.empty() || b.s.pen < a.s.pen)) a = std::move(b);
    a.its = n;
  };
  // in the first round the base case has not reacted yet, and most violations will be gone after it: prices are enough
  const bool lean = !prev && !strict && m > T;
  const double dear = 1e-4 * scale / unit;  // dear: this one alone would change the total by 0.01%
  // voltage violations that cost next to nothing to repair with unbalanced reactive power need no optimization
  if (!out) {
    vector<std::pair<double, int>> o;
    vector<CtgSolver::Opt> qk(m);
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for (int q = 0; q < m; ++q) {
      const int me = omp_get_thread_num(), k = todo[q];
      auto& W = *P.W[me];
      const auto& R = E.pf[k];
      bool ok = R.status == 0 && std::fabs(R.lack) < 1e-6;
      for (auto& h : R.hit) ok &= h.over <= b2;
      if (!ok || asis[q]) continue;
      for (int how = 1; how <= 2; ++how) {  // paid where it is needed; if that is dear, spread
        const auto R2 = C.run(k, W, how, state[k].v.empty() ? nullptr : &state[k]);
        if (!C.valid(R2)) continue;
        CtgSolver::Opt O;
        O.x = C.point(W, R2, k);
        O.s = go::score(N, O.x, k, &y);
        if (O.s.hard > 9e-5) continue;
        if (how == 2) {  // the prices of the limits, in the order of the power flow's list
          for (auto& h : R.vhit) {
            double v = 0;
            for (auto& z : W.pay)
              if (z.first == h.bus) v = z.second;
            O.yv.push_back(v);
          }
          for (auto& z : W.pay) {
            O.act.push_back({1, z.first, C.high(W, z.first)});
            O.ya.push_back(z.second);
          }
          O.yh.assign(R.hit.size(), 0.0);
        }
        O.type = W.type;
        O.quick = true;
        const bool good = O.s.pen < enough;
        if (qk[q].x.v.empty() || O.s.pen < qk[q].s.pen) qk[q] = std::move(O);
        if (good) break;
      }
    }
    for (int q = 0; q < m; ++q)
      if (!qk[q].x.v.empty()) o.push_back({qk[q].s.pen, q});
    std::sort(o.begin(), o.end());
    double left = strict ? 5e-6 * scale : 1e300;
    int n = 0;
    for (auto& e : o) {
      left -= unit * e.first;
      if (left < 0) break;
      if (e.first > enough && !(lean && e.first < dear && !qk[e.second].yv.empty())) continue;
      best[e.second] = std::move(qk[e.second]);
      ++n;
    }
    // still a bound for the optimizer
    for (int q = 0; q < m; ++q)
      if (!best[q].quick && !qk[q].x.v.empty()) {
        best[q] = std::move(qk[q]);
        best[q].quick = false;
        best[q].its = -1;
      }
    if (trace) {
      double t_ = 0;
      for (auto& e : o) t_ += e.first;
      std::printf("        quick repairs: %d of %d outages, %d accepted, mean penalty %.0f, enough %.0f, %.2f s\n",
                  (int)o.size(), m, n, o.empty() ? 0.0 : t_ / o.size(), enough, since(t));
    }
  }
  for (int stage = 0; stage < 2; ++stage) {
    if (stage)
      for (int q = 0; q < m && !out; ++q) {
        if (best[q].quick || asis[q]) continue;  // expensive ones again from other starts
        // a quick repair says nothing about what is possible
        const auto& O = best[q];
        double seen = 0;
        bool warm = false;
        if (prev) {
          auto z = prev->sol.find(todo[q]);
          if (z != prev->sol.end() && !z->second.quick) {
            seen = z->second.s.pen;
            warm = true;
          }
        }
        if (O.x.v.empty() ||
            (O.s.pen > 200 * enough &&
             O.s.pen >
                 1.3 * seen)) {  // the most promising start first; 3 needs a power flow solution; 0: this time cold
          if (E.pf[todo[q]].status) {
            more.push_back({q, 2});
            more.push_back({q, 4});
            more.push_back({q, 1});
            if (warm) more.push_back({q, 0});
          } else {
            more.push_back({q, 1});
            more.push_back({q, 3});
            more.push_back({q, 4});
          }
        }
      }
    else
      for (int q = 0; q < m; ++q)
        if (!best[q].quick && !asis[q]) more.push_back({q, 0});
    // the most expensive first, before them those without a valid state
    auto worth = [&](const std::pair<int, int>& e) {
      const auto& O = best[e.first];
      return O.x.v.empty() ? 1e300 : O.s.pen;
    };
    vector<double> w0(m, 0.0);
    for (auto& e : more) w0[e.first] = worth(e);
    std::map<int, int> nth;
    vector<int> turn;
    for (auto& e : more) turn.push_back(nth[e.first]++);  // first starts of all outages before second ones
    {
      vector<int> o_(more.size());
      std::iota(o_.begin(), o_.end(), 0);
      std::stable_sort(o_.begin(), o_.end(), [&](int a_, int b_) {
        return turn[a_] != turn[b_] ? turn[a_] < turn[b_] : w0[more[a_].first] > w0[more[b_].first];
      });
      vector<std::pair<int, int>> z_;
      for (int j : o_) z_.push_back(more[j]);
      more.swap(z_);
    }
    // the budget is for outages that matter little; one that costs more than a hundred thousandth of the total has five
    // times as long
    const auto end_ = optional ? soft : deadline,
               stop = std::min(end_, Clock::now() + std::chrono::milliseconds((long)(1e3 * budget))),
               late = std::min(end_, Clock::now() + std::chrono::milliseconds((long)(5e3 * budget)));
    const double big = 1e-5 * scale / unit;
    std::atomic<int> left_out{0};
    std::atomic<long> spent{0}, done{0};  // spent: ms over all threads
    const int in = P.inner((int)more.size()), outer = std::min(std::max((int)more.size(), 1), T / in);
    P.ready(in);
#pragma omp parallel num_threads(outer) proc_bind(spread)
    {
      const int me = omp_get_thread_num();
      const auto t0 = Clock::now();
#pragma omp for schedule(dynamic, 1) nowait
      for (int j = 0; j < (int)more.size(); ++j) {
        const int q = more[j].first, k = todo[q];
        auto& W = *P.W[me];
        const CtgSolver::Opt* z = nullptr;
        if (prev && !stage) {
          auto i = prev->sol.find(k);
          if (i != prev->sol.end() && (out || !i->second.quick)) z = &i->second;
        }
        if (stage) {
          bool cheap;  // another start has already done it
#pragma omp critical
          cheap = !best[q].x.v.empty() && best[q].s.pen < 10 * enough;
          if (cheap) continue;
        }
        if (optional && Clock::now() > soft) {
          ++left_out;
          continue;
        }  // this round will not be finished
        bool have;
        double cost;
        const bool paid = C.valid(E.pf[k]);  // paid: the power flow itself is a solution, with overloads at full price
#pragma omp critical
        {
          have = !best[q].x.v.empty();
          cost = have ? best[q].s.pen : 1e300;
          if (paid) {
            cost = std::min(cost, E.pf[k].pen);
            have = true;
          }
        }
        // at the end nobody comes after us: go on as long as an outage can save more than the time for it is worth
        const bool pays =
            strict && done > 0 && unit * std::min(cost, 1e12) > 2 * RATE * scale * (1e-3 * spent / done) / outer;
        const auto until = out                  ? Clock::time_point::max()
                           : !have              ? end_ + std::chrono::seconds(20)
                           : cost > big || pays ? late
                                                : stop;
        if (!out && have && Clock::now() > until) {
#pragma omp critical
          // the power flow or the quick repair stays
          {
            if (best[q].x.v.empty())
              asis[q] = 1;
            else if (!stage && best[q].its < 0)
              best[q].quick = true;
          }
          ++left_out;
          continue;
        }
        if (out && z) {
          best[q] = *z;
          continue;
        }  // same base point: the solution is already there
        const auto t1 = Clock::now();
        const auto& R = E.pf[k];
        again(k, W, false);
        auto& ipm = P.ipm(in, me);
        // left as it was
        if (out && paid) {
          best[q].x = C.point(W, R, k);
          best[q].s = go::score(N, best[q].x, k, &y);
          continue;
        }
        ipm.o.until = std::max(
            until,
            Clock::now() + std::chrono::seconds(have ? 0 : 5));  // without a valid state there has to be one in the end
        auto O =
            C.optimise(k, W, R, ipm, y, enough, z, more[j].second, !strict, state[k].v.empty() ? nullptr : &state[k]);
        if (!stage && C.valid(R) && (O.x.v.empty() || R.pen < O.s.pen)) {
          O.type = W.type;
          O.x = C.point(W, R, k);
          O.s = go::score(N, O.x, k, &y);
          O.yh.clear();
          O.yv.clear();
        }
#pragma omp critical
        {
          if (trace)
            std::printf(
                "        %s start %d%s: %d rounds %d it status %d, power flow %d pen %.0f, first %.0f best %.0f, %.2f "
                "s\n",
                N.ctg[k].label.c_str(), more[j].second, z && R.status ? " warm" : "", O.rounds, O.its, O.status,
                R.status, R.pen, O.pf, O.x.v.empty() ? -1.0 : O.s.pen, since(t1));
          take(best[q], std::move(O));
        }
        spent += (long)(1e3 * since(t1));
        ++done;
      }
      cpu[me] += since(t0);
    }
    if (trace && left_out)
      std::printf("        stage %d: %d of %d left out, time is up\n", stage, (int)left_out, (int)more.size());
    more.clear();
  }
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
  for (int q = 0; q < m; ++q) {
    const int me = omp_get_thread_num(), k = todo[q];
    const auto& O = best[q];
    its += O.its;
    if (asis[q]) continue;
    if (O.x.v.empty()) {
      ++none;
      E.pen[k] = 1e9f;
      continue;
    }
    if (out) go::write_state((*out)[me], N, O.x, N.ctg[k].label.c_str(), N.ctg[k].gen);
    E.pen[k] = (float)O.s.pen;
  }
  E.topt = since(t);
  for (double c : cpu) E.copt += c;
  t = Clock::now();
  // Limits for the base problem, unless this is good enough to stop.
  {
    double s_ = 0;
    for (int k = 0; k < K; ++k) s_ += run && !(*run)[k] ? rest->pen[k] : E.pen[k];
    const double total = E.cost + E.base + unit * s_;
    if (!out && total - floor_ >= 4e-5 * total) {
      CtgSolver::Sens S;
      C.prepare_sens(E.pf, old, S);
      vector<int> of(K, -1);
      for (int q = 0; q < m; ++q) of[todo[q]] = q;
#pragma omp parallel for schedule(dynamic, 4) num_threads(T)
      for (int k = 0; k < K; ++k) {
        if (run && !(*run)[k]) continue;
        auto& W = *P.W[omp_get_thread_num()];
        const int q = of[k];
        if (q < 0) {
          if (!E.pf[k].hit.empty() || !E.pf[k].vhit.empty()) C.rows(k, W, E.pf[k], nullptr, S, false, old[k], E.row[k]);
          continue;
        }
        const auto& R = E.pf[k];
        if (asis[q]) {
          again(k, W, true);
          C.rows(k, W, R, nullptr, S, true, old[k], E.row[k]);
          continue;
        }
        const auto& O = best[q];
        if (O.x.v.empty()) continue;
        if (E.pf[k].status)
          C.rows_at(k, W, O, old[k], E.row[k]);
        else {
          again(k, W, true);
          C.rows(k, W, R,
                 O.yh.size() + O.yv.size() < R.hit.size() + R.vhit.size() || (O.quick && O.yv.empty()) ? nullptr : &O,
                 S, true, old[k], E.row[k]);
        }
      }
    }
  }
  E.trow = since(t);
  for (int q = 0; q < m; ++q)
    if (!best[q].x.v.empty() && !asis[q]) E.sol[todo[q]] = std::move(best[q]);
  E.its = its;
  E.nostate = none;
  finish();
  return E;
}

// Weakly coupled limits on the same branch side or bus voltage differ by a constant: those within a small band at the
// base point y become one row.
void merge(const BaseIpm& B, const Point& y, vector<Row>& L) {
  const double band = go::strict_limits ? 1e-7 : 0.002, vband = go::strict_limits ? 1e-7 : 5e-5;
  struct H {
    double h;
    int i;
  };
  std::map<std::array<int, 3>, vector<H>> g;
  vector<Row> out;
  for (size_t i = 0; i < L.size(); ++i) {
    const Row& q = L[i];
    if (!q.weak) {
      out.push_back(q);
      continue;
    }
    double h;
    if (q.br < 0)
      h = q.sg * (y.v[q.bus] + q.cv - q.lim);
    else {
      const auto& r = B.N.br[q.br];
      double f[4];
      go::flow(r, y.v[r.i], y.v[r.j], y.th[r.i] - y.th[r.j], f);
      h = std::hypot(f[2 * q.side] + q.cP, f[2 * q.side + 1] + q.cQ) -
          q.R * (r.line ? y.v[q.side ? r.j : r.i] + q.cv : 1);
    }
    if (h < (q.br < 0 ? -0.02 : -0.5)) continue;
    g[q.br >= 0 ? std::array<int, 3>{0, q.br, q.side} : std::array<int, 3>{1, q.bus, q.sg > 0}].push_back({h, (int)i});
  }
  for (auto& e : g) {
    auto& v = e.second;
    std::sort(v.begin(), v.end(), [](const H& a, const H& b) { return a.h < b.h; });
    const double d = e.first[0] ? vband : band;
    for (size_t i = 0; i < v.size();) {
      size_t j = i;
      Row z = L[v[i].i];
      double n = 0;
      for (double* x : {&z.cP, &z.cQ, &z.cv, &z.R, &z.lim, &z.w[0], &z.w[1], &z.c[0], &z.c[1], &z.c[2]}) *x = 0;
      for (; j < v.size() && v[j].h <= v[i].h + d; ++j) {
        const Row& q = L[v[j].i];
        n += q.n;
        z.cP += q.n * q.cP;
        z.cQ += q.n * q.cQ;
        z.cv += q.n * q.cv;
        z.R += q.n * q.R;
        z.lim += q.n * q.lim;
        for (int s = 0; s < 2; ++s) z.w[s] += q.n * q.w[s];
        for (int s = 0; s < 3; ++s) z.c[s] += q.n * q.c[s];
      }
      for (double* x : {&z.cP, &z.cQ, &z.cv, &z.R, &z.lim, &z.w[0], &z.w[1], &z.c[0], &z.c[1], &z.c[2]}) *x /= n;
      z.n = n;
      out.push_back(z);
      i = j;
    }
  }
  L.swap(out);
}

// Violation of a row at the base point y, as the base problem models it (coupling included).
double modelled(const BaseIpm& B, const CtgSolver& C, const Point& y, const Row& q) {
  const Net& N = B.N;
  const auto& K = N.ctg[q.k];
  double u[2] = {0, 0};
  if (K.br >= 0) {
    const auto& r = N.br[K.br];
    double f[4];
    go::flow(r, y.v[r.i], y.v[r.j], y.th[r.i] - y.th[r.j], f);
    u[0] = f[0];
    u[1] = f[1];
  } else if (K.gen >= 0)
    u[0] = y.p[K.gen];
  const double s = q.weak ? 0 : q.m[0] * (u[0] - q.u0[0]) + q.m[1] * (u[1] - q.u0[1]);
  if (q.br < 0) return q.sg * (y.v[q.bus] + q.cv + s - q.lim);
  const auto& r = N.br[q.br];
  double f[4];
  go::flow(r, y.v[r.i], y.v[r.j], y.th[r.i] - y.th[r.j], f);
  return std::hypot(f[2 * q.side] + q.cP + q.dP * s, f[2 * q.side + 1] + q.cQ + q.dQ * s) -
         q.R * (r.line ? y.v[q.side ? r.j : r.i] + q.cv : 1);
}

struct Args {
  std::string in, out;        // case; directory for the solution, empty: none is written
  int threads = 0;            // 0: all cores
  double time = 240;          // limit for the solve in seconds; new rounds end at 85% of it
  int rough = 4, rounds = 0;  // rounds with rough outage results; rounds in all, 0: 8, or 300 with strict limits
  double price = 3e3;         // strict limits: first price of a violation
  int verbose = 0;
};

static bool parse(int c, char** a, Args& A) {
  for (int i = 1; i < c; ++i) {
    const std::string s = a[i];
    const size_t e = s.find('=');
    if (s.rfind("--", 0)) {
      if (!A.in.empty()) return false;
      A.in = s;
      continue;
    }
    if (e == s.npos) return false;
    const std::string k = s.substr(2, e - 2), v = s.substr(e + 1);
    const double x = std::atof(v.c_str());
    if (k == "threads")
      A.threads = (int)x;
    else if (k == "time")
      A.time = x;
    else if (k == "out")
      A.out = v;
    else if (k == "rough")
      A.rough = (int)x;
    else if (k == "rounds")
      A.rounds = (int)x;
    else if (k == "price")
      A.price = x;
    else if (k == "verbose")
      A.verbose = (int)x;
    else
      return false;
  }
  return !A.in.empty();
}

int main(int c, char** a) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  Args A;
  if (!parse(c, a, A)) {
    std::puts(
        "usage: scopf case [--threads=n] [--time=s] [--out=dir] [--rough=n] [--rounds=n] [--price=x] [--verbose=n]");
    std::puts("  case: scenario directory, or case.m:K, case.m:all, case.m:@list for a MATPOWER network");
    return 2;
  }
  const auto t0 = Clock::now();
  Net N;
  std::string e;
  go::MatInfo mat;
  const bool ism = A.in.find(".m:") != std::string::npos;
  if (!(ism ? go::read_mat(N, A.in.c_str(), mat, e, A.price) : go::read_dir(N, A.in.c_str(), e))) {
    std::printf("cannot read: %s\n", e.c_str());
    return 1;
  }
  const int T = A.threads > 0 ? A.threads : omp_get_max_threads();
  const double tr = since(t0);
  omp_set_num_threads(T);
  IpmOpt o;
  o.threads = std::min(T, 8);
  BaseIpm B(N, o, o.threads);
  Point x;
  x.th = N.th0;
  x.v = N.v0;
  x.b = N.b0;
  for (auto& g : N.gen) {
    x.p.push_back(g.p0);
    x.q.push_back(g.q0);
  }
  // at most this many rounds with rough outage results, and in all
  const int rough = A.rough, most = A.rounds > 0 ? A.rounds : ism ? 300 : 8, vb = A.verbose;
  trace = vb > 2;
  auto t = Clock::now();
  B.o.verbose = vb - 2;
  B.start(x, o.mu0);
  int st = B.solve(), it = B.iters;
  if (ism && st) {  // badly scaled: from a low price of violations to the full one, each time from the last solution
    double pc[3];
    std::copy(go::PC, go::PC + 3, pc);
    Point z = x;
    bool ok = false;
    // the first price is 60 USD/MWh whatever the scaling of the cost
    for (double f = std::min(0.1, 60 / (mat.hard * go::PC[0])), up = std::sqrt(10.0); f < 1.0001;
         f = f < 0.999 ? std::min(1.0, f * up) : 2, up = ok ? 10 : up) {
      const double g_ = f;
      for (int i = 0; i < 3; ++i) go::PC[i] = pc[i] * g_;
      BaseIpm Q(N, o, o.threads);
      Q.o.verbose = vb - 2;
      Q.o.push = ok ? 0.02 : o.push;
      if (!ok) Q.o.max_iter = 800;
      Q.start(z, ok ? 1e-1 : o.mu0);
      const int s_ = Q.solve();
      it += Q.iters;
      if (vb)
        std::printf("   base at %.3g of the price: status %d after %d iterations, cost %.2f, penalty %.4g\n", g_, s_,
                    Q.iters, go::cost(N, Q.point()), go::score(N, Q.point(), -1, nullptr).pen);
      if (!s_ || ok) z = Q.point();
      ok |= !s_;
    }
    std::copy(pc, pc + 3, go::PC);
    B.o.push = 0.02;
    B.start(z, 1e-1);
    st = B.solve();
    it += B.iters;
    if (vb) std::printf("   base: status %d after %d iterations\n", st, B.iters);
  }
  const double tb = since(t), cost0 = go::cost(N, B.point());
  floor_ = cost0;
  CtgSolver C(B);
  const double gain = 3e-6, gain0 = 2e-5;  // a round has to gain this part of the total; rough rounds
  {
    deadline = t0 + std::chrono::milliseconds((long)(1e3 * A.time));
    soft = t0 + std::chrono::milliseconds((long)(850 * A.time));
  }
  omp_set_max_active_levels(2);
  Pool P(N, T);
  Point y = B.point(), ybest = y, yc = y;
  const char* dir = A.out.empty() ? nullptr : A.out.c_str();
  if (dir) std::filesystem::create_directories(dir);
  go::strict_limits = ism;
  Net near_;
  // strict limits: largest change of a voltage per round, its value for a restart, and its change after a good and a
  // bad round
  double rho = 0.05, raised = 1, mark_ = 1e300;
  const double rs_ = 0.01, kg_ = 2, kb_ = 0.25;
  vector<char> ran;
  bool full = false, strict = false;
  Eval E, cur;
  double tpf = 0, trow = 0, topt = 0, tm = 0;
  int rbest = 0;
  double last = 1e300;
  vector<vector<Row>> old(N.ctg.size());  // rows of the last base problem, by outage
  // Outages worth solving at the base point y, given their results R at the base point w. The violation of each limit
  // near its bound is moved along with the base flow or voltage it belongs to; weak couplings need no more than that.
  auto follow = [&](vector<CtgOut>& R, const Point& w, vector<char>& run) {
    const int nl = B.nl;
    vector<double> d(2 * nl), v(B.nb);
    int n = 0;
#pragma omp parallel for schedule(static) num_threads(T)
    for (int l = 0; l < nl; ++l) {
      const auto& q = N.br[B.id[l]];
      double f[4], g[4];
      go::flow(q, y.v[q.i], y.v[q.j], y.th[q.i] - y.th[q.j], f);
      go::flow(q, w.v[q.i], w.v[q.j], w.th[q.i] - w.th[q.j], g);
      for (int s = 0; s < 2; ++s) {
        const int e = s ? q.j : q.i;
        d[2 * l + s] = std::hypot(f[2 * s], f[2 * s + 1]) - std::hypot(g[2 * s], g[2 * s + 1]) -
                       (q.line ? C.rc[l] * (y.v[e] - w.v[e]) : 0);
      }
    }
    for (int i = 0; i < B.nb; ++i) {
      const int e = B.ls.perm[i];
      v[i] = y.v[e] - w.v[e];
    }
#pragma omp parallel for schedule(static) reduction(+ : n) num_threads(T)
    for (size_t k = 0; k < run.size(); ++k) {
      bool go_ = !R[k].clean();
      for (auto& q : old[k]) go_ |= !q.weak;
      for (auto& h : R[k].hit) {
        h.over += d[2 * h.br + h.side];
        go_ |= h.over > 5e-5;
      }
      for (auto& h : R[k].vhit) {
        h.over += h.up ? v[h.bus] : -v[h.bus];
        go_ |= h.over > 2e-5;
      }
      run[k] = go_;
      n += go_;
    }
    return n;
  };
  auto same = [](const Row& a, const Row& b) {
    return a.br == b.br && (a.br >= 0 ? a.side == b.side : a.bus == b.bus && a.sg == b.sg);
  };
  // What was left out or repaired roughly so far, at the best point.
  auto polish = [&](const char* why) {
    vector<char> run(old.size());
    int n = 0;
    for (size_t k = 0; k < run.size(); ++k) {
      auto z = E.sol.find((int)k);
      n += run[k] = !ran[k] || (!full && (z != E.sol.end() ? z->second.quick : !E.pf[k].settled(go::PB[0] / N.base)));
    }
    if (!n) return;
    const double was = E.total;
    Eval z = evaluate(N, C, P, ybest, T, true, old, nullptr, &E, &run, &E);
    tpf += z.tpf;
    trow += z.trow;
    topt += z.topt;
    E = std::move(z);
    ran.assign(ran.size(), 1);
    full = true;
    if (vb)
      std::printf("   %s (%d outages) t %.2f: %.2f, was %.2f | opt %d worst %.0f\n", why, n, since(t0), E.total, was,
                  E.opt, E.worst);
  };
  int lowered = 0;
  auto price = [&](double f) {  // changes the price of a violation everywhere
    for (double& c_ : go::PC) c_ *= f;
    for (auto* R_ : {&E.row, &cur.row, &old})
      for (auto& v_ : *R_)
        for (auto& q_ : v_)
          for (double& c_ : q_.c) c_ *= f;
    for (auto* e_ : {&E, &cur}) {
      for (auto& z : e_->pen) z *= f;
      for (auto& z : e_->pf) {
        z.pen *= f;
        z.bal *= f;
      }
      e_->base *= f;
      e_->ctg *= f;
      e_->worst *= f;
      e_->total = e_->cost + e_->base + e_->ctg;
    }
  };
  auto begun = Clock::now();  // start of the round
  for (int r = 0;; ++r) {
    // after the first round only outages near a limit are followed; the others are checked at the end (yc: where cur
    // was evaluated)
    vector<char> run(old.size(), 1);
    int nrun = (int)run.size();
    if (r) nrun = follow(cur.pf, yc, run);
    const bool part = nrun < (int)run.size();
    optional = r > 0;
    {
      Eval z = evaluate(N, C, P, y, T, strict, old, nullptr, r ? &E : nullptr, part ? &run : nullptr, &cur);
      cur = std::move(z);
      yc = y;
    }
    optional = false;
    tpf += cur.tpf;
    trow += cur.trow;
    topt += cur.topt;
    if (cur.total < E.total) {
      E = cur;
      ybest = y;
      rbest = r;
      ran = run;
      full = strict;
    }
    if (vb)
      std::printf(
          "   round %d (%d outages) t %.2f cost %.2f base %.2f ctg %.2f total %.2f | clean %d unconv %d opt %d zero %d "
          "worst %.0f\n",
          r, nrun, since(t0), cur.cost, cur.base, cur.ctg, cur.total, cur.clean, cur.unconv, cur.opt, cur.zero,
          cur.worst);
    if (vb)
      for (size_t k = 0, n = 0; k < cur.pf.size() && n < 4; ++k)
        if (cur.pf[k].status) {
          ++n;
          std::printf("      unsolved: %s status %d it %d lack %.4f pen %.0f\n", N.ctg[k].label.c_str(),
                      cur.pf[k].status, cur.pf[k].its, cur.pf[k].lack, cur.pen[k]);
        }
    if (vb > 1) {  // what is violated, and where
      std::map<std::pair<int, int>, std::pair<int, double>> m;
      int nt = 0, nv = 0, nb_ = 0, nl_ = 0;
      for (auto& q : cur.pf)
        if (!q.status && !q.settled(go::PB[0] / N.base)) {
          bool th = false;
          for (auto& h : q.hit)
            if (h.over > go::PB[0] / N.base) {
              th = true;
              auto& z = m[{0, B.id[h.br]}];
              ++z.first;
              z.second = std::max(z.second, h.over);
            }
          nt += th;
          nv += q.vio >= 5e-5;
          nb_ += q.bal > 1;
          nl_ += std::fabs(q.lack) >= 1e-6;
          double vh = 0;
          for (auto& h : q.vhit)
            if (h.over > 5e-5) {
              auto& z = m[{1 + h.up, N.num[B.ls.perm[h.bus]]}];
              ++z.first;
              z.second = std::max(z.second, h.over);
              vh = std::max(vh, h.over);
            }
          if (q.vio >= 5e-5 && vh < 5e-5) {
            auto& z = m[{3, 0}];
            ++z.first;
            z.second = std::max(z.second, q.vio);
          }
        }
      vector<std::pair<int, std::pair<int, int>>> o_;
      for (auto& q : m) o_.push_back({-q.second.first, q.first});
      std::sort(o_.begin(), o_.end());
      std::printf("      over %d volt %d mismatch %d lack %d;", nt, nv, nb_, nl_);
      for (size_t q = 0; q < o_.size() && q < 8; ++q)
        std::printf(" %s%d: %d x (max %.4f)",
                    o_[q].second.first == 0   ? "branch "
                    : o_[q].second.first == 1 ? "low "
                    : o_[q].second.first == 2 ? "high "
                                              : "side ",
                    o_[q].second.second, -o_[q].first, m[o_[q].second].second);
      std::printf("\n");
    }
    if (vb > 1) {
      vector<int> o_(cur.pen.size());
      for (size_t k = 0; k < o_.size(); ++k) o_[k] = (int)k;
      std::partial_sort(o_.begin(), o_.begin() + std::min<size_t>(5, o_.size()), o_.end(),
                        [&](int x_, int y_) { return cur.pen[x_] > cur.pen[y_]; });
      for (size_t q = 0; q < 5 && q < o_.size(); ++q) {
        const auto& z = cur.pf[o_[q]];
        std::printf("      worst: %s pen %.0f | power flow status %d pen %.0f vio %.4f lack %.3f\n",
                    N.ctg[o_[q]].label.c_str(), cur.pen[o_[q]], z.status, z.pen, z.vio, z.lack);
      }
    }
    if (vb > 0)
      std::printf("      pf %.2f rows %.2f opt %.2f s (%.0f core-s, %d its)\n", cur.tpf, cur.trow, cur.topt, cur.copt,
                  cur.its);
    const bool small = E.total - cost0 < 4e-5 * E.total,
               end = r + 1 >= most || Clock::now() + std::chrono::milliseconds((long)(600 * since(begun))) > soft;
    bool back = false;  // further rounds while they pay
    const double took = since(begun), pay = took > 3 ? RATE * took : 0, won = last - E.total;
    begun = Clock::now();
    if (ism) {  // strict limits: voltages move less and less from round to round
      const bool better = rbest == r;
      strict = true;
      auto far = [&] {
        double e = E.base;
        for (auto& q : E.pf) e = std::max(e, q.excess());
        return e;
      };
      auto met = [&] { return far() <= 1; };
      if (r) {
        if (better)
          rho = std::min(rho * kg_, 0.1);
        else {
          rho *= kb_;
          back = true;
        }
      }
      if (vb)
        std::printf("      strict: best round %d cost %.6f base %.3g excess %.3g, next step %.2g\n", rbest, E.cost,
                    E.base, far(), rho);
      if (end || (r && met() && (better ? won < gain * E.total : rho < 1e-3)) || rho < 1e-6 ||
          (r > 3 && better && !met() && won < 1e-6 * E.total && far() > 20)) {
        const double was = E.total;
        polish("check");
        if (end) break;
        if (met()) {  // valid: again with a larger step from here, as long as that pays
          if (!(E.total < mark_ * (1 - 1e-5))) break;
          mark_ = E.total;
          rho = rs_;
          back = true;
        } else {
          // paying is cheaper than keeping the limit: a higher price, or an outage that was left out after all
          back = true;
          if (E.total - was < gain * E.total) {
            if (raised > 999) break;
            raised *= 10;
            price(10);
          }
          rho = 5e-3;
          mark_ = 1e300;
        }
      }
    } else if (!strict && (small || end || r + 1 >= rough || (r && won < std::max(gain0, pay) * E.total))) {
      polish("polish");
      strict = back = true;
      if (E.total - cost0 < 4e-5 * E.total || end || (r && won < pay * E.total)) break;
    } else if (strict && (end || won < std::max(gain, pay) * E.total)) {
      const double was = E.total;
      polish("check");
      if (end || E.total - was < std::max(gain, pay) * E.total) break;
      back = true;  // some that were left out were not harmless after all
    }
    if (back) {
      y = yc = ybest;
      cur = E;
      run.assign(run.size(), 1);
    }
    last = E.total;
    vector<Row> L;
    size_t fresh = 0, moved = 0;
    for (size_t k = 0; k < old.size(); ++k) {
      if (!run[k]) {
        L.insert(L.end(), old[k].begin(), old[k].end());
        continue;
      }
      auto& n = cur.row[k];
      fresh += n.size();
      // no power flow solution: keep further away
      if (cur.pf[k].status && n.empty())
        for (auto& q : old[k]) {
          if (q.br >= 0)
            q.R *= 0.98;
          else
            q.lim -= q.sg * 0.004;
        }
      for (auto& q : old[k]) {
        bool in = false;
        for (auto& z : n) in |= same(q, z);
        if (in) continue;
        // not within the margin of its limit in the power flow: the row must not say otherwise
        if (!cur.pf[k].status) {
          const double h = modelled(B, C, y, q) + (q.br >= 0 ? C.margin : C.vmargin);
          if (h > 0) {
            ++moved;
            if (q.br >= 0)
              q.R += h;
            else
              q.lim += q.sg * h;
          }
        }
        n.push_back(q);
      }
      old[k] = n;
      L.insert(L.end(), n.begin(), n.end());
    }
    if (L.empty()) {
      polish("check");
      break;
    }
    t = Clock::now();
    const size_t all_rows = L.size();
    merge(B, y, L);
    if (ism) {
      near_ = N;
      go::refine(near_, y, r ? 1e-3 * std::max(0.05, rho / 0.02) : 4e-3);
      if (r)
        for (int i = 0; i < N.nb; ++i) {
          near_.vlo[i] = std::max(N.vlo[i], y.v[i] - rho);
          near_.vhi[i] = std::min(N.vhi[i], y.v[i] + rho);
        }
    }
    if (ism)
      for (auto& K : N.ctg)
        if (K.dead.size() == 2) go::couple(near_, K, y);
    BaseIpm M(ism ? near_ : N, o, o.threads, &L);
    M.o.verbose = vb - 2;
    M.o.push = 0.02;
    M.start(y, 1e-1);
    st = M.solve();
    it += M.iters;
    if (st) {
      if (vb) std::printf("   master: status %d after %d iterations, again from the best point\n", st, M.iters);
      M.o.push = 0.1;
      M.start(ybest, 1.0);
      st = M.solve();
      it += M.iters;
    }
    tm += since(t);
    double pred = 0;
    for (size_t q = 0; q < M.cc.size(); ++q) pred += M.cc[q] * M.cg[q];
    if (vb)
      std::printf(
          "   master: %zu limits (%zu kept, %zu corrected) in %zu rows, %zu nodes st %d it %d %.2fs, predicts cost "
          "%.2f + ctg %.2f\n",
          all_rows, all_rows - fresh, moved, L.size(), M.node.size(), st, M.iters, since(t), go::cost(N, M.point()),
          pred / M.fs);
    const Point yn = M.point();
    if (st) {  // not converged: only used if it promises a gain all the same
      const double full_ = go::cost(N, yn) + 0.5 * go::score(N, yn, -1, nullptr).pen + pred / M.fs;
      if (ism && lowered < 4 && !(full_ < E.total) &&
          Clock::now() < soft) {  // badly scaled: the same again at a lower price, raised later
        ++lowered;
        price(0.1);
        if (vb) std::printf("   master: failed, price lowered\n");
        y = yc = ybest;
        cur = E;
        last = E.total;
        rho = std::max(rho * 0.5, 1e-3);
        continue;
      }
      if (!(full_ < E.total)) {
        if (vb) std::printf("   master: failed, its point would cost %.2f\n", full_);
        if (!strict) {
          polish("polish");
          strict = true;
        }
        polish("check");
        break;
      }
    }
    y = yn;
  }
  const double all = since(t0);
  if (dir) {  // solution1.txt and solution2.txt, the latter in one part per thread
    if (FILE* f = std::fopen((std::string(dir) + "/solution1.txt").c_str(), "wb")) {
      go::write_state(f, N, ybest, nullptr);
      std::fclose(f);
    }
    t = Clock::now();
    vector<FILE*> f(T);
    for (int i = 0; i < T; ++i) f[i] = std::fopen((std::string(dir) + "/solution2." + std::to_string(i)).c_str(), "wb");
    const double was = E.total;
    {
      Eval z = evaluate(N, C, P, ybest, T, true, old, &f, &E);
      E = std::move(z);
    }
    for (auto q : f) std::fclose(q);
    if (std::fabs(E.total - was) > 1e-7 * was)
      std::printf("   the written solution differs: %.4f, was %.4f\n", E.total, was);
    std::printf("   wrote the solution in %.2f s\n", since(t));
  }
  if (ism) {
    const auto z0 = go::score(N, ybest, -1, nullptr);
    std::printf("   exact cost %.4f (x1e-4: %.5f), solver cost times hard %.4f, penalties %.3g\n",
                go::exact_cost(N, mat, ybest), 1e-4 * go::exact_cost(N, mat, ybest), E.cost * mat.hard, z0.pen + E.ctg);
  }
  const size_t nm = A.in.find("Network_");
  std::string s = nm == A.in.npos ? A.in : A.in.substr(nm + 8);
  const size_t z = s.find("/scenario_");
  if (z != s.npos) s.replace(z, 10, " ");
  std::printf(
      "%s | total %.2f cost %.2f base %.2f ctg %.2f | st %d it %d | K %zu clean %d unconv %d opt %d zero %d nostate %d "
      "worst %.0f hard %.1e | read %.2f base %.2f master %.2f pf %.2f rows %.2f opt %.2f best round %d (base only cost "
      "%.2f) all %.2f\n",
      s.c_str(), E.total, E.cost, E.base, E.ctg, st, it, N.ctg.size(), E.clean, E.unconv, E.opt, E.zero, E.nostate,
      E.worst, E.hard, tr, tb, tm, tpf, trow, topt, rbest, cost0, all);
}
