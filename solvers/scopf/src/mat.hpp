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

// MATPOWER networks with a list of line outages, as in arXiv 2510.13333 (github.com/frapac/pscc-scopf, model scopf.jl
// with droop and PV/PQ switching): apparent power limits rate A in all states, every generator takes an equal share
// after an outage.
//   case.m:K          the first K outages of the list for this network in contingencies.jl next to it
//   case.m:all        every line whose outage leaves the grid in one piece
//   case.m:@file      branch numbers (rows of mpc.branch, from 1) from a file
// Limits are strict there and priced here: costs are divided by `hard` so that the prices act as limits.
#pragma once
#include "go.hpp"

namespace go {
struct MatInfo {
  bool pwl = false;
  double hard = 1;
  vector<double> c2, c1, c0;
};  // per generator, for P in MW: the exact cost
inline double exact_cost(const Net& N, const MatInfo& M, const Point& x) {
  if (M.pwl) return cost(N, x) * M.hard;
  double c = 0;
  for (size_t g = 0; g < N.gen.size(); ++g)
    if (N.gen[g].on) {
      const double p = x.p[g] * N.base;
      c += (M.c2[g] * p + M.c1[g]) * p + M.c0[g];
    }
  return c;
}

// Two generator buses cut off together: no reactive power may circulate between them, its losses would have no source.
// Ties the second voltage to the first one, at the ratio with the least losses.
inline void couple(Net& N, const Ctg& K, const Point& y) {
  const int a = K.dead[0], b = K.dead[1];
  auto loss = [&](double vb) {
    double s = 0;
    for (auto& r : N.br)
      if (r.on && (int)(&r - N.br.data()) != K.br && ((r.i == a && r.j == b) || (r.i == b && r.j == a))) {
        double f[4];
        flow(r, r.i == a ? y.v[a] : vb, r.i == a ? vb : y.v[a], y.th[r.i] - y.th[r.j], f);
        s += f[0] + f[2];
      }
    return s;
  };
  double lo = 0.9 * y.v[a], hi = 1.1 * y.v[a];
  for (int q = 0; q < 60; ++q) {
    const double u = lo + (hi - lo) / 3, w = hi - (hi - lo) / 3;
    if (loss(u) < loss(w))
      hi = w;
    else
      lo = u;
  }
  const double t = std::min(std::max(0.5 * (lo + hi), N.vlo[b]), N.vhi[b]);
  N.vlo[a] = std::max(N.vlo[a], y.v[a] - 2e-6);
  N.vhi[a] = std::min(N.vhi[a], y.v[a] + 2e-6);
  N.vlo[b] = t - 2e-6;
  N.vhi[b] = t + 2e-6;
}

// Pieces of the quadratic costs, fine around the output p and doubling in length away from it.
inline void refine(Net& N, const Point& y, double first) {
  for (size_t k = 0; k < N.gen.size(); ++k) {
    auto& g = N.gen[k];
    if (!g.on || !g.quad || !(g.q2 > 0) || g.ph - g.pl < 1e-6) continue;
    const double p = std::min(std::max(y.p[k], g.pl), g.ph), w = first * (g.ph - g.pl);
    vector<double> x{p};
    for (double s = w, q = p; q > g.pl; s *= 2) {
      q = q - s <= g.pl + 0.3 * s ? g.pl : q - s;
      x.push_back(q);
    }
    std::reverse(x.begin(), x.end());
    for (double s = w, q = p; q < g.ph; s *= 2) {
      q = q + s >= g.ph - 0.3 * s ? g.ph : q + s;
      x.push_back(q);
    }
    g.cx = x;
    g.cy.clear();
    for (double z : x) g.cy.push_back(gen_cost(g, z));
  }
}

// price: of a violation, before the scaling by M.hard
inline bool read_mat(Net& N, const string& spec, MatInfo& M, string& err, double price) {
  const size_t z = spec.rfind(".m:");
  const string fn = spec.substr(0, z + 2), sel = spec.substr(z + 3);
  Lines L;
  if (!L.read(fn)) {
    err = "cannot read " + fn;
    return false;
  }
  std::map<string, vector<vector<double>>> T;
  vector<vector<double>>* cur = nullptr;
  bool vrate = false;  // vrate: ratings are currents, times voltage
  for (char* p : L.ln) {
    if (char* c = std::strchr(p, '%')) *c = 0;
    string s = p;
    const size_t a = s.find("mpc.");
    if (a != s.npos) {
      const size_t e = s.find('=', a);
      if (e == s.npos) continue;
      const string n = clean(s.substr(a + 4, e - a - 4));
      const size_t b = s.find('[', e);
      if (b == s.npos) {
        if (n == "baseMVA") N.base = std::atof(s.c_str() + e + 1);
        if (n == "vrate") vrate = true;
        cur = nullptr;
        continue;
      }
      cur = &T[n];
      s = s.substr(b + 1);
    }
    if (!cur) continue;
    const size_t end = s.find(']');
    const bool last = end != s.npos;
    if (last) s = s.substr(0, end);
    vector<double> r;
    auto put = [&] {
      if (!r.empty()) cur->push_back(r);
      r.clear();
    };
    for (const char* q = s.c_str(); *q;) {
      if (*q == ';') {
        put();
        ++q;
        continue;
      }
      char* t;
      const double v = std::strtod(q, &t);
      if (t == q)
        ++q;
      else {
        r.push_back(v);
        q = t;
      }
    }
    put();
    if (last) cur = nullptr;
  }
  const double S = N.base, D2R = M_PI / 180;
  std::unordered_map<int, int> bm;
  for (auto& r : T["bus"]) {
    if (r[1] == 4) continue;
    bm[(int)r[0]] = N.nb++;
    N.num.push_back((int)r[0]);
    N.area.push_back(1);
    N.v0.push_back(r[7]);
    N.th0.push_back(r[8] * D2R);
    N.vhi.push_back(r[11]);
    N.vlo.push_back(r[12]);
    N.vkhi.push_back(r[11]);
    N.vklo.push_back(r[12]);
    N.pd.push_back(r[2] / S);
    N.qd.push_back(r[3] / S);
    N.gs.push_back(r[4] / S);
    N.bs.push_back(r[5] / S);
    for (auto* v : {&N.b0, &N.blo, &N.bhi}) v->push_back(0);
  }
  for (int i = 0; i < N.nb; ++i)
    if (N.vhi[i] - N.vlo[i] > 2e-3) {
      N.vhi[i] = N.vkhi[i] -= 5e-5;
      N.vlo[i] = N.vklo[i] += 5e-5;
    }
  auto& G = T["gen"];
  auto& C = T["gencost"];
  if (C.size() < G.size()) {
    err = "generator costs missing";
    return false;
  }
  for (size_t k = 0; k < G.size(); ++k) {
    auto& r = G[k];
    Gen g;
    g.num = (int)r[0];
    auto b = bm.find(g.num);
    g.id = std::to_string(k + 1);
    g.on = r[7] > 0 && b != bm.end();
    g.bus = b == bm.end() ? 0 : b->second;
    // no limit: far away
    if (g.on) {
      g.p0 = r[1] / S;
      g.q0 = r[2] / S;
      g.qh = r[3] / S;
      g.ql = r[4] / S;
      g.ph = r[8] / S;
      g.pl = r[9] / S;
      g.alpha = 1;
      const double qc = 50;
      g.qh = std::min(g.qh, std::max(qc, g.ql + 1));
      g.ql = std::max(g.ql, std::min(-qc, g.qh - 1));
    }
    auto& c = C[k];
    const int n = (int)c[3];
    if (c[0] == 1) {
      for (int i = 0; i < n; ++i) {
        g.cx.push_back(c[4 + 2 * i] / S);
        g.cy.push_back(c[5 + 2 * i]);
      }
      M.pwl = true;
      if (T.count("alpha") && g.on) g.alpha = T["alpha"][k][0];
      for (auto* v : {&M.c2, &M.c1, &M.c0}) v->push_back(0);
      N.gen.push_back(g);
      continue;
    }
    if (c[0] != 2 || n > 3) {
      err = "only quadratic or piecewise linear costs";
      return false;
    }
    auto co = [&](int e) { return e < n ? c[4 + n - 1 - e] : 0.0; };
    M.c2.push_back(co(2));
    M.c1.push_back(co(1));
    M.c0.push_back(co(0));
    N.gen.push_back(g);
  }
  for (auto& r : T["branch"]) {
    Branch b;
    b.line = vrate;
    b.ni = (int)r[0];
    b.nj = (int)r[1];
    auto i = bm.find(b.ni), j = bm.find(b.nj);
    b.on = r[10] > 0 && i != bm.end() && j != bm.end();
    b.i = i == bm.end() ? 0 : i->second;
    b.j = j == bm.end() ? 0 : j->second;
    b.ckt = std::to_string(N.br.size() + 1);
    const double R = r[2], X = r[3], den = R * R + X * X, gg = R / den, bb = -X / den, ch = r[4] / 2,
                 t = r[8] == 0 ? 1 : r[8], ph = r[9] * D2R, c = std::cos(ph) / t, s = std::sin(ph) / t;
    const double A[4] = {gg / (t * t), -(bb + ch) / (t * t), gg, -(bb + ch)},
                 Cc[4] = {-gg * c + bb * s, bb * c + gg * s, -gg * c - bb * s, bb * c - gg * s},
                 Sn[4] = {-gg * s - bb * c, bb * s - gg * c, -gg * s + bb * c, bb * s + gg * c};
    std::copy(A, A + 4, b.A);
    std::copy(Cc, Cc + 4, b.C);
    std::copy(Sn, Sn + 4, b.S);
    b.ra = r[5] / S;
    if (b.ra <= 0 && b.on) {  // PowerModels.calc_thermal_limits!, angle limits as it corrects them
      double lo = r.size() > 12 ? r[11] * D2R : 0, hi = r.size() > 12 ? r[12] * D2R : 0;
      if (lo <= -M_PI / 2) lo = -1.0472;
      if (hi >= M_PI / 2) hi = 1.0472;
      if (lo == 0 && hi == 0) {
        lo = -1.0472;
        hi = 1.0472;
      }
      const double vi = N.vhi[b.i], vj = N.vhi[b.j];
      b.ra = std::max(vi, vj) *
             std::sqrt(vi * vi + vj * vj - 2 * vi * vj * std::cos(std::max(std::fabs(lo), std::fabs(hi)))) /
             std::sqrt(den);
    }
    b.rc = b.ra - 4e-6;
    N.br.push_back(b);  // inside the limits by the tolerances of the solver
  }
  vector<int> list;
  const int nl = (int)N.br.size();
  auto numbers = [&](const char* q, char stop) {
    while (*q && *q != stop) {
      char* t;
      const long v = std::strtol(q, &t, 10);
      if (t == q)
        ++q;
      else {
        list.push_back((int)v);
        q = t;
      }
    }
  };
  if (sel == "all") {  // no bridges: lowest point reached from each subtree of a depth-first search
    vector<vector<std::pair<int, int>>> adj(N.nb);
    for (int e = 0; e < nl; ++e)
      if (N.br[e].on) {
        adj[N.br[e].i].push_back({N.br[e].j, e});
        adj[N.br[e].j].push_back({N.br[e].i, e});
      }
    vector<int> in(N.nb, -1), low(N.nb), pe(N.nb, -1);
    vector<size_t> at(N.nb, 0);
    vector<char> bridge(nl, 0);
    int t = 0;
    for (int r = 0; r < N.nb; ++r)
      if (in[r] < 0) {
        vector<int> st{r};
        in[r] = low[r] = t++;
        while (!st.empty()) {
          const int u = st.back();
          if (at[u] < adj[u].size()) {
            const auto [w, e] = adj[u][at[u]++];
            if (e == pe[u]) continue;
            if (in[w] < 0) {
              pe[w] = e;
              in[w] = low[w] = t++;
              st.push_back(w);
            } else
              low[u] = std::min(low[u], in[w]);
          } else {
            st.pop_back();
            if (!st.empty()) {
              const int p = st.back();
              low[p] = std::min(low[p], low[u]);
              if (low[u] > in[p]) bridge[pe[u]] = 1;
            }
          }
        }
      }
    for (int e = 0; e < nl; ++e)
      if (N.br[e].on && !bridge[e]) list.push_back(e + 1);
  } else if (sel[0] == '@') {
    Lines Q;
    const size_t h = sel.find('#');
    const int first = h == sel.npos ? 1 << 30 : std::atoi(sel.c_str() + h + 1);
    if (!Q.read(sel.substr(1, h == sel.npos ? sel.npos : h - 1))) {
      err = "cannot read " + sel;
      return false;
    }
    for (char* p : Q.ln) numbers(p, 0);
    if ((int)list.size() > first) list.resize(first);
  } else {
    const size_t s = fn.rfind('/');
    const string dir = s == fn.npos ? "." : fn.substr(0, s),
                 nm = "\"" + fn.substr(s == fn.npos ? 0 : s + 1, fn.size() - 2 - (s == fn.npos ? 0 : s + 1)) + "\"";
    Lines Q;
    const int k = std::atoi(sel.c_str());
    if (!Q.read(dir + "/contingencies.jl")) {
      err = "cannot read " + dir + "/contingencies.jl";
      return false;
    }
    for (char* p : Q.ln)
      if (char* q = std::strstr(p, nm.c_str())) {
        numbers(std::strchr(q, '['), ']');
        break;
      }
    if ((int)list.size() < k) {
      err = "only " + std::to_string(list.size()) + " outages listed for " + nm;
      return false;
    }
    list.resize(k);
  }
  // An outage may cut off a part of the grid. Without load in it there is a solution only if its generators, which have
  // to follow the common response, produce nothing before and after; anything else has no solution at all and is left
  // out.
  {
    vector<vector<std::pair<int, int>>> adj(N.nb);
    for (int e = 0; e < nl; ++e)
      if (N.br[e].on) {
        adj[N.br[e].i].push_back({N.br[e].j, e});
        adj[N.br[e].j].push_back({N.br[e].i, e});
      }
    vector<int> mark(N.nb, 0);
    int stamp = 0, stub = 0, none = 0;
    for (int e : list) {
      if (e < 1 || e > nl || !N.br[e - 1].on) {
        err = "no branch " + std::to_string(e);
        return false;
      }
      Ctg c;
      c.br = e - 1;
      c.label = "L" + std::to_string(e);
      auto reach = [&](int from, int to) {
        vector<int> st{from};
        mark[from] = ++stamp;
        for (size_t q = 0; q < st.size(); ++q)
          for (auto [w, k] : adj[st[q]])
            if (k != e - 1 && mark[w] != stamp) {
              mark[w] = stamp;
              if (w == to) {
                st.clear();
                return st;
              }
              st.push_back(w);
            }
        return st;
      };
      vector<int> part = reach(N.br[e - 1].i, N.br[e - 1].j);
      if (!part.empty()) {
        if ((int)part.size() > N.nb / 2) part = reach(N.br[e - 1].j, N.br[e - 1].i);
        bool ok = true;
        for (int b : part) ok = ok && N.pd[b] == 0 && N.qd[b] == 0 && N.gs[b] == 0;
        for (auto& g : N.gen)
          if (g.on && std::find(part.begin(), part.end(), g.bus) != part.end()) ok = ok && g.pl <= 0 && g.ph >= 0;
        if (!ok) {
          ++none;
          continue;
        }
        for (auto& g : N.gen)
          if (g.on && std::find(part.begin(), part.end(), g.bus) != part.end()) {
            if (g.cl > g.ch) {
              g.cl = g.pl;
              g.ch = g.ph;
            }
            g.pl = g.ph = 0;
          }
        ++stub;
        c.dead = part;
      }
      N.ctg.push_back(c);
    }
    if (stub || none)
      std::printf(
          "   %d outages cut off buses without load, %d left out: they cut off load or generators that cannot stop\n",
          stub, none);
  }
  {
    PB[0] = 1e-3;
    PB[1] = 1;
    PC[0] = PC[1] = PC[2] = price;
  }
  M.hard = 2.0 * std::max<size_t>(1, N.ctg.size());
  const int np = 50;
  if (M.pwl)
    for (auto& g : N.gen)
      for (double& y : g.cy) y /= M.hard;
  else
    for (size_t k = 0; k < N.gen.size(); ++k)
      if (N.gen[k].on) {
        auto& g = N.gen[k];
        const double lo = g.pl, hi = std::max(g.ph, g.pl + 1e-6);
        const int n = M.c2[k] > 0 && g.ph > g.pl ? np : 1;
        g.quad = true;
        g.q2 = M.c2[k] * S * S / M.hard;
        g.q1 = M.c1[k] * S / M.hard;
        g.qc = M.c0[k] / M.hard;
        for (int i = 0; i <= n; ++i) {
          const double x = lo + (hi - lo) * i / n, p = x * S;
          g.cx.push_back(x);
          g.cy.push_back(((M.c2[k] * p + M.c1[k]) * p + M.c0[k]) / M.hard);
        }
      }
  return true;
}
}  // namespace go
