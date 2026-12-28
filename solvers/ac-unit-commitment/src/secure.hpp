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

// Contingency analysis of the lossless DC model: flows after every single outage, vectorised over the periods.
// Periods with the same branches in service share one factorization.
#pragma once
#include <functional>
#include <map>
#include <numeric>
#include "kkt.hpp"
#include "data.hpp"

namespace uc {
// Sparse LDL' of a symmetric matrix with a given elimination order.
struct Ldl {
  int n = 0;
  vector<int> perm, inv, Lp, Li, par;
  vector<double> Lx, D;
  // pattern: edges (a, b); val: their entries; dia: the diagonal. perm[new] = old.
  void analyze(int n_, const vector<int>& ea, const vector<int>& eb, const vector<int>& pm) {
    n = n_;
    perm = pm;
    inv.resize(n);
    for (int i = 0; i < n; ++i) inv[perm[i]] = i;
    ap.assign(n + 1, 0);
    const size_t m = ea.size();
    for (size_t e = 0; e < m; ++e)
      if (ea[e] != eb[e]) ++ap[std::max(inv[ea[e]], inv[eb[e]]) + 1];
    for (int i = 0; i < n; ++i) ap[i + 1] += ap[i];
    ai.resize(ap[n]);
    ae.resize(ap[n]);
    vector<int> f(ap.begin(), ap.end() - 1);
    for (size_t e = 0; e < m; ++e)
      if (ea[e] != eb[e]) {
        const int a = inv[ea[e]], b = inv[eb[e]], c = std::max(a, b);
        ai[f[c]] = std::min(a, b);
        ae[f[c]++] = (int)e;
      }
    par.assign(n, -1);
    vector<int> fl(n, -1), cnt(n, 0);
    for (int k = 0; k < n; ++k) {
      fl[k] = k;
      for (int p = ap[k]; p < ap[k + 1]; ++p)
        for (int i = ai[p]; fl[i] != k; i = par[i]) {
          if (par[i] < 0) par[i] = k;
          ++cnt[i];
          fl[i] = k;
        }
    }
    Lp.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) Lp[i + 1] = Lp[i] + cnt[i];
    Li.resize(Lp[n]);
    Lx.resize(Lp[n]);
    D.resize(n);
  }
  void factor(const vector<double>& val, const vector<double>& dia) {  // up-looking
    vector<double> Y(n, 0.0);
    vector<int> pat(n), fl(n, -1), nz(n, 0);
    for (int k = 0; k < n; ++k) {
      int top = n;
      fl[k] = k;
      for (int p = ap[k]; p < ap[k + 1]; ++p) {
        int i = ai[p], len = 0;
        Y[i] += val[ae[p]];
        for (; fl[i] != k; i = par[i]) {
          pat[len++] = i;
          fl[i] = k;
        }
        while (len) pat[--top] = pat[--len];
      }
      double d = dia[perm[k]];
      for (; top < n; ++top) {
        const int i = pat[top];
        const double y = Y[i];
        Y[i] = 0;
        const int p2 = Lp[i] + nz[i];
        for (int p = Lp[i]; p < p2; ++p) Y[Li[p]] -= Lx[p] * y;
        const double l = y / D[i];
        d -= l * y;
        Li[p2] = k;
        Lx[p2] = l;
        ++nz[i];
      }
      D[k] = std::fabs(d) < 1e-12 ? 1e12 : d;
    }
  }
  template <int W>
  void solve(double* x) const {  // x[W * new index + column]
    for (int j = 0; j < n; ++j) {
      double* a = x + (size_t)W * j;
      bool any = false;
      for (int c = 0; c < W; ++c) any |= a[c] != 0;
      if (any)
        for (int p = Lp[j]; p < Lp[j + 1]; ++p) {
          double* b = x + (size_t)W * Li[p];
          const double l = Lx[p];
#pragma omp simd
          for (int c = 0; c < W; ++c) b[c] -= l * a[c];
        }
    }
    for (int j = n - 1; j >= 0; --j) {
      double* a = x + (size_t)W * j;
      double y[W];
      const double d = 1 / D[j];
      for (int c = 0; c < W; ++c) y[c] = a[c] * d;
      for (int p = Lp[j]; p < Lp[j + 1]; ++p) {
        const double* b = x + (size_t)W * Li[p];
        const double l = Lx[p];
#pragma omp simd
        for (int c = 0; c < W; ++c) y[c] -= l * b[c];
      }
      for (int c = 0; c < W; ++c) a[c] = y[c];
    }
  }

 private:
  vector<int> ap, ai, ae;
};

struct Hit {
  int t, k, l;
  float over, lodf;
};  // overload of branch l after outage k in period t
struct Collect {         // what the optimizer needs from a screening
  double margin = 0.02;  // overloads are looked at from this far below the limit (relative)
  static constexpr int NB = 6;
  static int bin(double r) { return r < -0.005 ? 0 : r < 0.005 ? 1 : r < 0.02 ? 2 : r < 0.05 ? 3 : r < 0.15 ? 4 : 5; }
  struct Bins {
    double n[NB] = {}, s[NB] = {};
  };  // number of outages and sum of their overloads, by size
  std::unordered_map<int64_t, Bins> bins;  // branch * T + t
  vector<float> price;  // [k * T + t]: sum over overloads of d overload / d (flow on the lost branch)
};
struct Security {
  const Problem& P;
  vector<int> ea, eb, order;
  explicit Security(const Problem& p) : P(p) {
    for (auto& b : P.br) {
      ea.push_back(b.f);
      eb.push_back(b.t);
    }
    std::map<std::pair<int, int>, int> m;
    vector<int> a, b;
    for (size_t e = 0; e < ea.size(); ++e)
      if (ea[e] != eb[e] && m.try_emplace({std::min(ea[e], eb[e]), std::max(ea[e], eb[e])}, 0).second) {
        a.push_back(std::min(ea[e], eb[e]));
        b.push_back(std::max(ea[e], eb[e]));
      }
    kkt::Solver s;
    s.analyze((int)P.bus.size(), a, b, 1);
    order.assign(s.perm.begin(), s.perm.begin() + P.bus.size());
  }
  // Is the grid of the given branches connected, and which branches are bridges?
  bool connected(const signed char* on, int stride, vector<char>* bridge = nullptr) const {
    const int n = (int)P.bus.size(), m = (int)ea.size();
    vector<int> p(n + 1, 0), a;
    for (int e = 0; e < m; ++e)
      if (on[(size_t)e * stride]) {
        ++p[ea[e] + 1];
        ++p[eb[e] + 1];
      }
    for (int i = 0; i < n; ++i) p[i + 1] += p[i];
    a.resize(p[n]);
    {
      vector<int> f(p.begin(), p.end() - 1);
      for (int e = 0; e < m; ++e)
        if (on[(size_t)e * stride]) {
          a[f[ea[e]]++] = e;
          a[f[eb[e]]++] = e;
        }
    }
    if (bridge) bridge->assign(m, 0);
    vector<int> tin(n, -1), low(n), it(p.begin(), p.end() - 1), pe(n, -1), st;
    int c = 0;
    st.push_back(0);
    tin[0] = low[0] = c++;
    while (!st.empty()) {
      const int v = st.back();
      if (it[v] < p[v + 1]) {
        const int e = a[it[v]++];
        if (e == pe[v]) continue;
        const int w = ea[e] ^ eb[e] ^ v;
        if (tin[w] < 0) {
          tin[w] = low[w] = c++;
          pe[w] = e;
          st.push_back(w);
        } else
          low[v] = std::min(low[v], tin[w]);
      } else {
        st.pop_back();
        if (!st.empty()) {
          const int u = st.back();
          low[u] = std::min(low[u], low[v]);
          if (low[v] > tin[u] && bridge) (*bridge)[pe[v]] = 1;
        }
      }
    }
    return c == n;
  }
  struct Out {
    vector<double> worst, mean;
    vector<int> kworst;
    vector<Hit> hits;
    vector<double> pen;
    double island = 0;
  };  // pen: K x T, only if asked for
  // inj: net real injection of every bus [bus * T + t] (generation - load - shunts - dc lines); ta: phase shifts; qm:
  // largest |q| of each branch. Penalties are cost per period (duration included). keep: overloads are listed if above
  // this.
  Out run(const signed char* on, const vector<double>& inj, const vector<double>& ta, const vector<double>& qm,
          bool pen, double keep, vector<double>* flow = nullptr, Collect* col = nullptr) const {
    const double cut = col ? 1 - col->margin : 1;
    if (col) {
      col->bins.clear();
      col->price.assign((size_t)P.ctg.size() * P.T, 0.f);
    }
    const int T = P.T, n = (int)P.bus.size(), m = (int)ea.size(), K = (int)P.ctg.size();
    Out R;
    R.worst.assign(T, 0.0);
    R.mean = R.worst;
    R.kworst.assign(T, -1);
    if (pen) R.pen.assign((size_t)K * T, 0.0);
    if (flow) flow->assign((size_t)m * T, 0.0);
    std::map<std::string, vector<int>> groups;
    for (int t = 0; t < T; ++t) {
      std::string s(m, 0);
      for (int e = 0; e < m; ++e) s[e] = on[(size_t)e * T + t];
      groups[s].push_back(t);
    }
    for (auto& [s, ts] : groups) {
      const int G = (int)ts.size();
      vector<double> be(m), val(m), dia(n, 0.0);
      for (int e = 0; e < m; ++e) {
        be[e] = s[e] ? -P.br[e].b : 0;
        val[e] = -be[e];
        if (ea[e] != eb[e]) {
          dia[ea[e]] += be[e];
          dia[eb[e]] += be[e];
        }
      }
      dia[order[n - 1]] += 1;  // one grounded bus; the injections sum to zero
      Ldl F;
      F.analyze(n, ea, eb, order);
      F.factor(val, dia);
      const vector<int>& nw = F.inv;
      vector<double> f((size_t)m * G);  // flows before the outage
#pragma omp parallel for schedule(dynamic, 1)
      for (int g0 = 0; g0 < G; g0 += 4) {
        vector<double> x((size_t)4 * n, 0.0);
        const int w = std::min(4, G - g0);
        for (int c = 0; c < w; ++c) {
          const int t = ts[g0 + c];
          double sm = 0;
          for (int i = 0; i < n; ++i) sm += inj[(size_t)i * T + t];
          sm /= n;
          for (int i = 0; i < n; ++i) x[(size_t)4 * nw[i] + c] = inj[(size_t)i * T + t] - sm;
          for (int e = P.nac; e < m; ++e)
            if (const double a = ta[(size_t)e * T + t]; a != 0 && s[e]) {
              x[(size_t)4 * nw[ea[e]] + c] += be[e] * a;
              x[(size_t)4 * nw[eb[e]] + c] -= be[e] * a;
            }
        }
        F.solve<4>(x.data());
        for (int e = 0; e < m; ++e)
          for (int c = 0; c < w; ++c) {
            const int t = ts[g0 + c];
            f[(size_t)e * G + g0 + c] = be[e] * (x[(size_t)4 * nw[ea[e]] + c] - x[(size_t)4 * nw[eb[e]] + c] -
                                                 (e >= P.nac ? ta[(size_t)e * T + t] : 0));
          }
      }
      if (flow)
        for (int e = 0; e < m; ++e)
          for (int g = 0; g < G; ++g) (*flow)[(size_t)e * T + ts[g]] = f[(size_t)e * G + g];
      vector<double> lim((size_t)m * G), mar(m, 1e300);
      vector<char> bridge;
      connected(reinterpret_cast<const signed char*>(s.data()), 1, &bridge);
      for (int e = 0; e < m; ++e)
        if (s[e])
          for (int g = 0; g < G; ++g) {
            const double q = qm[(size_t)e * T + ts[g]], c = P.br[e].Sc * cut, r = c > q ? std::sqrt(c * c - q * q) : 0;
            lim[(size_t)e * G + g] = r;
            mar[e] = std::min(mar[e], c >= q ? r - std::fabs(f[(size_t)e * G + g]) : -1);
          }
      vector<double> w0(ts.size());
      for (int g = 0; g < G; ++g) w0[g] = P.dt[ts[g]] * P.cs;
      const int W = 8, nt = omp_get_max_threads();
      vector<vector<double>> mn(nt, vector<double>(G, 0.0)), wo(nt, vector<double>(G, 0.0));
      vector<vector<int>> kw(nt, vector<int>(G, -1));
      vector<vector<Hit>> ht(nt);
      vector<std::unordered_map<int64_t, Collect::Bins>> bn(nt);
      vector<double> isl(nt, 0.0);
      vector<double> none(G, 0.0);
      vector<int> over;
      for (int e = 0; e < m; ++e)
        if (s[e] && mar[e] < 0) over.push_back(e);
#pragma omp parallel for schedule(dynamic, 4)
      for (int k0 = 0; k0 < K; k0 += W) {
        const int me = omp_get_thread_num(), w = std::min(W, K - k0);
        static thread_local vector<double> x;
        x.assign((size_t)W * n, 0.0);
        for (int c = 0; c < w; ++c) {
          const auto& C = P.ctg[k0 + c];
          const int a = C.br >= 0 ? ea[C.br] : P.dc[C.dc].f, b = C.br >= 0 ? eb[C.br] : P.dc[C.dc].t;
          if (C.br >= 0 && (!s[C.br] || bridge[C.br])) {
            if (s[C.br]) isl[me] += 1;
            continue;
          }
          x[(size_t)W * nw[a] + c] += 1;
          x[(size_t)W * nw[b] + c] -= 1;
        }
        F.solve<W>(x.data());
        double fac[W] = {}, fm[W] = {};
        for (int c = 0; c < w; ++c) {
          const int e = P.ctg[k0 + c].br;
          if (e < 0) {
            fac[c] = 1;
            for (int g = 0; g < G; ++g) fm[c] = std::max(fm[c], std::fabs(dcp[(size_t)P.ctg[k0 + c].dc * T + ts[g]]));
            continue;
          }
          if (!s[e] || bridge[e]) continue;
          fac[c] = 1 / (1 - be[e] * (x[(size_t)W * nw[ea[e]] + c] - x[(size_t)W * nw[eb[e]] + c]));
          for (int g = 0; g < G; ++g) fm[c] = std::max(fm[c], std::fabs(f[(size_t)e * G + g]));
        }
        for (int c = 0; c < W; ++c) fm[c] *= std::fabs(fac[c]);
        vector<double> z((size_t)W * G, 0.0);
        for (int l = 0; l < m; ++l) {
          if (!s[l]) continue;
          const double *xa = &x[(size_t)W * nw[ea[l]]], *xb = &x[(size_t)W * nw[eb[l]]], bl = std::fabs(be[l]);
          int any = 0;
#pragma omp simd reduction(+ : any)
          for (int c = 0; c < W; ++c) any += bl * std::fabs(xa[c] - xb[c]) * fm[c] > mar[l];
          if (!any) continue;
          for (int c = 0; c < w; ++c) {
            const auto& C = P.ctg[k0 + c];
            if (C.br == l) continue;
            const double h = be[l] * (xa[c] - xb[c]) * fac[c];
            if (!(std::fabs(h) * fm[c] >= 0)) continue;
            if (std::fabs(be[l] * (xa[c] - xb[c])) * fm[c] <= mar[l]) continue;
            const double *fl = &f[(size_t)l * G], *lm = &lim[(size_t)l * G];
            for (int g = 0; g < G; ++g) {
              const double p =
                  std::fabs(fl[g] + h * (C.br >= 0 ? f[(size_t)C.br * G + g] : dcp[(size_t)C.dc * T + ts[g]]));
              if (p <= lm[g] && lm[g] > 0) continue;
              const double q = qm[(size_t)l * T + ts[g]], sz = std::sqrt(p * p + q * q), o = sz - P.br[l].Sc;
              if (col) {
                const double r = o / P.br[l].Sc;
                if (r > -col->margin) {
                  auto& B = bn[me][(int64_t)l * T + ts[g]];
                  const int b = Collect::bin(r);
                  B.n[b] += 1;
                  B.s[b] += o;
                }
                if (o > 0)
                  col->price[(size_t)(k0 + c) * T + ts[g]] +=
                      (float)(h * (fl[g] + h * (C.br >= 0 ? f[(size_t)C.br * G + g] : 0)) / sz);
              }
              if (o <= 0) continue;
              z[(size_t)W * g + c] += o;
              if (o > keep) ht[me].push_back({ts[g], k0 + c, l, (float)o, (float)h});
            }
          }
        }
        for (int g = 0; g < G; ++g)
          for (int c = 0; c < w; ++c) {
            const double y = z[(size_t)W * g + c] * w0[g];
            mn[me][g] += y;
            if (y > wo[me][g]) {
              wo[me][g] = y;
              kw[me][g] = k0 + c;
            }
            if (pen) R.pen[(size_t)(k0 + c) * T + ts[g]] = y;
          }
      }
      for (int q = 0; q < nt; ++q) {
        R.island += isl[q];
        for (int g = 0; g < G; ++g) {
          R.mean[ts[g]] += mn[q][g] / std::max(K, 1);
          if (wo[q][g] > R.worst[ts[g]]) {
            R.worst[ts[g]] = wo[q][g];
            R.kworst[ts[g]] = kw[q][g];
          }
        }
        R.hits.insert(R.hits.end(), ht[q].begin(), ht[q].end());
        if (col)
          for (auto& [key, B] : bn[q]) {
            auto& D = col->bins[key];
            for (int b = 0; b < Collect::NB; ++b) {
              D.n[b] += B.n[b];
              D.s[b] += B.s[b];
            }
          }
      }
    }
    return R;
  }
  // Linear model of one grid: factors that take injections (slack spread over all buses) to the flow of a branch
  struct Factors {
    const Problem* P = nullptr;
    vector<double> be;
    Ldl F;
    std::unordered_map<int, vector<double>> cache;
    vector<int> shifted;  // shifted: branches with a phase shift that is not always 0
    const vector<double>& of(int e) {
      auto it = cache.find(e);
      if (it != cache.end()) return it->second;
      const int n = (int)P->bus.size();
      vector<double> x((size_t)4 * n, 0.0), h(n);
      x[(size_t)4 * F.inv[P->br[e].f]] = be[e];
      x[(size_t)4 * F.inv[P->br[e].t]] -= be[e];
      F.solve<4>(x.data());
      double s = 0;
      for (int i = 0; i < n; ++i) s += h[i] = x[(size_t)4 * F.inv[i]];
      s /= n;
      for (double& v : h) v -= s;
      return cache.emplace(e, std::move(h)).first->second;
    }
  };
  void factors(const signed char* on, int t, Factors& f) const {
    const int T = P.T, n = (int)P.bus.size(), m = (int)ea.size();
    f.P = &P;
    f.cache.clear();
    f.shifted.clear();
    f.be.resize(m);
    vector<double> val(m), dia(n, 0.0);
    for (int e = 0; e < m; ++e) {
      f.be[e] = on[(size_t)e * T + t] ? -P.br[e].b : 0;
      val[e] = -f.be[e];
      if (ea[e] != eb[e]) {
        dia[ea[e]] += f.be[e];
        dia[eb[e]] += f.be[e];
      }
      if (P.br[e].talo != 0 || P.br[e].tahi != 0 || P.br[e].ta0 != 0) f.shifted.push_back(e);
    }
    dia[order[n - 1]] += 1;
    f.F.analyze(n, ea, eb, order);
    f.F.factor(val, dia);
  }
  // Prices sig on the flows of the linear model, carried to the injections (bus * T + t, sum over the buses is 0) and
  // to the phase shifts (branch * T + t).
  void carry(const signed char* on, const vector<double>& sig, vector<double>& bus, vector<double>& shift) const {
    const int T = P.T, n = (int)P.bus.size(), m = (int)ea.size();
    bus.assign((size_t)n * T, 0.0);
    shift.assign((size_t)m * T, 0.0);
    Ldl F;
    F.analyze(n, ea, eb, order);
    vector<int> grid(T, -1), first;
    for (int t = 0; t < T; ++t) {
      for (size_t g = 0; g < first.size() && grid[t] < 0; ++g) {
        bool same = true;
        for (int e = 0; e < m && same; ++e) same = on[(size_t)e * T + t] == on[(size_t)e * T + first[g]];
        if (same) grid[t] = (int)g;
      }
      if (grid[t] < 0) {
        grid[t] = (int)first.size();
        first.push_back(t);
      }
    }
    for (size_t g = 0; g < first.size(); ++g) {
      vector<double> be(m), val(m), dia(n, 0.0);
      for (int e = 0; e < m; ++e) {
        be[e] = on[(size_t)e * T + first[g]] ? -P.br[e].b : 0;
        val[e] = -be[e];
        if (ea[e] != eb[e]) {
          dia[ea[e]] += be[e];
          dia[eb[e]] += be[e];
        }
      }
      dia[order[n - 1]] += 1;
      F.factor(val, dia);
      vector<int> ts;
      for (int t = 0; t < T; ++t)
        if (grid[t] == (int)g) ts.push_back(t);
      for (size_t q0 = 0; q0 < ts.size(); q0 += 4) {
        const int w = (int)std::min<size_t>(4, ts.size() - q0);
        vector<double> x((size_t)4 * n, 0.0);
        for (int c = 0; c < w; ++c) {
          const int t = ts[q0 + c];
          for (int e = 0; e < m; ++e)
            if (const double y = be[e] * sig[(size_t)e * T + t]; y != 0) {
              x[(size_t)4 * F.inv[ea[e]] + c] += y;
              x[(size_t)4 * F.inv[eb[e]] + c] -= y;
            }
        }
        F.solve<4>(x.data());
        for (int c = 0; c < w; ++c) {
          const int t = ts[q0 + c];
          double s = 0;
          for (int i = 0; i < n; ++i) s += x[(size_t)4 * i + c];
          s /= n;
          for (int i = 0; i < n; ++i) bus[(size_t)i * T + t] = x[(size_t)4 * F.inv[i] + c] - s;
          for (int e = 0; e < m; ++e)
            if (be[e] != 0)
              shift[(size_t)e * T + t] =
                  be[e] * (bus[(size_t)ea[e] * T + t] - bus[(size_t)eb[e] * T + t] - sig[(size_t)e * T + t]);
        }
      }
    }
  }
  // All branches near or over their limit after the given outages. want: outages by period; the grid must be the same
  // in all of them.
  vector<Hit> detail(const signed char* on, const vector<double>& flow, const vector<double>& qm,
                     const vector<vector<int>>& want, double margin) const {
    const int T = P.T, n = (int)P.bus.size(), m = (int)ea.size();
    vector<Hit> out;
    std::map<int, vector<int>> by;
    for (int t = 0; t < T; ++t)
      for (int k : want[t])
        if (P.ctg[k].br >= 0 && on[(size_t)P.ctg[k].br * T + t]) by[k].push_back(t);
    if (by.empty()) return out;
    vector<double> be(m), val(m), dia(n, 0.0);
    for (int e = 0; e < m; ++e) {
      be[e] = on[(size_t)e * T] ? -P.br[e].b : 0;
      val[e] = -be[e];
      if (ea[e] != eb[e]) {
        dia[ea[e]] += be[e];
        dia[eb[e]] += be[e];
      }
    }
    dia[order[n - 1]] += 1;
    Ldl F;
    F.analyze(n, ea, eb, order);
    F.factor(val, dia);
    const vector<int>& nw = F.inv;
    vector<std::pair<int, vector<int>>> L(by.begin(), by.end());
    vector<vector<Hit>> part(L.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int q0 = 0; q0 < (int)L.size(); q0 += 4) {
      const int w = std::min(4, (int)L.size() - q0);
      vector<double> x((size_t)4 * n, 0.0);
      for (int c = 0; c < w; ++c) {
        const int e = P.ctg[L[q0 + c].first].br;
        x[(size_t)4 * nw[ea[e]] + c] += 1;
        x[(size_t)4 * nw[eb[e]] + c] -= 1;
      }
      F.solve<4>(x.data());
      for (int c = 0; c < w; ++c) {
        const int k = L[q0 + c].first, e = P.ctg[k].br;
        const double fac = 1 / (1 - be[e] * (x[(size_t)4 * nw[ea[e]] + c] - x[(size_t)4 * nw[eb[e]] + c]));
        for (int l = 0; l < m; ++l) {
          if (l == e || be[l] == 0) continue;
          const double h = be[l] * (x[(size_t)4 * nw[ea[l]] + c] - x[(size_t)4 * nw[eb[l]] + c]) * fac, S = P.br[l].Sc;
          if (std::fabs(h) < 1e-7) continue;
          for (int t : L[q0 + c].second) {
            const double p = flow[(size_t)l * T + t] + h * flow[(size_t)e * T + t], q = qm[(size_t)l * T + t],
                         o = std::sqrt(p * p + q * q) - S;
            if (o > -margin * S) part[q0 + c].push_back({t, k, l, (float)o, (float)h});
          }
        }
      }
    }
    for (auto& v : part) out.insert(out.end(), v.begin(), v.end());
    return out;
  }
  vector<double> dcp;  // dc line flows [line * T + t]; needed for their outages only
};
}  // namespace uc
