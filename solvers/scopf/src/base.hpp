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

// Interior-point method for one network state with soft constraints:
//   min  generation cost + penalties on bus imbalance and branch overload + contingency rows + linear terms
// Penalties and costs are piecewise linear; every linear piece is a bounded variable ("segment") that is
// eliminated on its own row, so the Newton system keeps one 4x4 tile (th, v, lamP, lamQ) per bus and
// the sparsity of the grid. Contingency rows bound |S_side + (cP, cQ)| - R (v_side + cv) for one branch side.
#pragma once
#include <chrono>
#include <array>
#include <map>
#include <memory>

#include "kkt.hpp"
#include "go.hpp"

namespace scopf {
using go::Net;
using go::Point;
using std::vector;
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

struct IpmOpt {
  int threads = 8, max_iter = 200, verbose = 0;
  Clock::time_point until = Clock::time_point::max();  // give up then
  double mu0 = 0.1, mumin = 1e-7, kmu = 0.2, thmu = 1.5, keps = 10, tau = 0.99;
  double gap = 2e-6;   // stop: barrier gap relative to the objective
  double agap = 0;     // or relative to this many scaled dollars
  double push = 0.1;   // distance of the start from the bounds, relative to the width
  double tol = 1e-5;   // primal residual (p.u.)
  double told = 1e-4;  // dual residual, scaled
  double hmin = 1e-8, stiff = 1e10, dth = 1;
  bool priced = false;  // outages: weigh the primal residual by its price instead of tol
  double done = 0;      // outages: stop once the penalty, with the residual at its price, is below this ($)
  double pushv = -1;    // the same for voltages, if not negative
  double dwmin = 0;     // damping that is always there
  int once = 1000;      // reductions of mu per iteration at most
  double kp = 1e6;      // products stay within this factor of a small mu
};

// Sum of logarithms, taken of products of many terms. Not positive terms give a sum that is not finite.
struct LogSum {
  double p = 1, l = 0;
  void operator()(double x) {
    p *= x;
    if (!(p > 1e-150 && p < 1e150)) {
      l += std::log(p);
      p = 1;
    }
  }
  double value() const { return l + std::log(p); }
};

// One limit after outage k as seen from the base case. u is the flow on the lost branch (from end) or the output of the
// lost unit, held by an extra node of the Newton system; s = m . (u - u0) is what the outage moves onto the limit.
//   branch: |S_side(x) + (cP, cQ) + (dP, dQ) s| - R (v_side + cv) <= sigma     bus: sg (v + cv + s - lim) <= sigma
// Violations sigma cost c[0] over the first w[0], c[1] over the next w[1], c[2] beyond (USD/h per p.u.).
// weak: the shift is small and stays constant; the row then needs no node.
struct Row {
  int k, br, side, bus;
  bool weak;
  double sg, m[2], u0[2], cP, cQ, cv, dP, dQ, R, lim, w[2], c[3], n;
};  // n: number of outages this row stands for

// |S| without its kink at 0: equal to |S| from r0 on, a quartic below, twice differentiable.
// Gradient k S, Hessian k I + e S S'.
struct Abs {
  double a, k, e;
  Abs(double P, double Q, double r0) {
    const double q = P * P + Q * Q, i0 = 1 / r0;
    if (q >= r0 * r0) {
      a = std::sqrt(q);
      k = 1 / a;
      e = -k * k * k;
    } else {
      const double x = q * i0 * i0;
      a = r0 * (0.375 + 0.75 * x - 0.125 * x * x);
      k = (1.5 - 0.5 * x) * i0;
      e = -i0 * i0 * i0;
    }
  }
};

struct BaseIpm {
  const Net& N;
  IpmOpt o;
  int nb, nl = 0, ne = 0, ref = 0;
  kkt::Solver ls;
  vector<int> adj0, adjl;           // incident branch ends of each bus: 2 k + side
  vector<int> bi, bj, be, id, pos;  // branches in service; id: index in the net, pos: its inverse
  vector<char> flip, line;
  vector<double> A[4], C[4], S[4], ra;
  vector<double> pd, qd, gs, bs, blo, bhi, vlo, vhi, linv, lint;
  vector<char> hasb, fixv;
  // iterate
  vector<double> th, v, b, lam, zvl, zvu, zbl, zbu;
  // segments: injection sgn * t with 0 <= t <= w at price m, on balance row 2 i or 2 i + 1
  vector<int> srow, sgen, sbeg;
  vector<double> sgn, t, w, m, zl, zu;
  vector<double> gfix;  // constant part of each balance row's injection
  // rows: 0 .. 2 nl - 1 base limits (2 k + side), sharing the overload segments of branch k
  int NS = 2;                           // penalty blocks: 2 in the base case, 3 after an outage
  vector<double> rs, ry, sg, zsl, zsu;  // slack, multiplier; overload segments and their duals
  double sw[3], sc[3];                  // block widths and prices
  // contingency rows
  vector<Row> cr;
  vector<double> cs, cy, cg, czl, czu, cc, cwd;
  vector<int> cbeg, rnode;  // 3 segments each; cbeg by branch
  // after an outage: real power responds to one system variable D, voltages and reactive power sit on given sides
  struct Unit {
    int bus;
    double p0, alpha, lo, hi;
  };
  bool cm = false;
  vector<Unit> unit;
  vector<double> aD, x2;
  double D = 0, Dv = 0, dD = 0;
  double fs = 1, mu = 1, obj = 0, fconst = 0;  // fconst: cost at minimum output, scaled
  // work
  vector<double> F, G, F1, G1, cb, cb1, rh, rh1, ch, ch1, H3, r3, Wt, rho, dth, dv, db, dlam, dt, dzl, dzu, drs, dry,
      dsg, dzsl, dzsu, dcs, dcy, dcg, dczl, dczu, dzvl, dzvu, dzbl, dzbu, cW, crho, crow;
  vector<double> th1, v1, b1, t1, rs1, sg1, cs1, cg1;
  kkt::AlignedBuf<double> Kd, Ke, rhs, sol, res;
  struct alignas(64) Acc {
    double a[8];
  };
  vector<Acc> acc;
  int iters = 0, status = 1, nfact = 0;
  double tfac = 0, tsol = 0, tall = 0;
  double lastdw = 0;

  int nt() const { return std::max(1, ls.nth); }
  template <class Fn>
  void par(int n, Fn f) {  // f(thread, begin, end)
    const int T = nt();
    auto g = [&](int t_) { f(t_, (int)((int64_t)n * t_ / T), (int)((int64_t)n * (t_ + 1) / T)); };
    ls.pool.run(g);
  }
  double sum(int c) const {
    double r = 0;
    for (int q = 0; q < (int)acc.size(); ++q) r += acc[q].a[c];
    return r;
  }
  double top(int c) const {
    double r = 0;
    for (int q = 0; q < (int)acc.size(); ++q) r = std::max(r, acc[q].a[c]);
    return r;
  }

  // out: branch out of service (or -1); emerg: use emergency ratings and voltage limits
  struct Node {
    int k, tile, br, gen, bus, e0, e1;
    vector<int> rows;
  };
  vector<Node> node;
  vector<int> gnode, bnode, re0, re1;  // node of each unit / branch; edges node - bus of each row
  int nr = 0;                          // thermal rows; bus rows follow
  BaseIpm(const Net& n, const IpmOpt& op, int threads, const vector<Row>* rows = nullptr) : N(n), o(op), nb(n.nb) {
    vector<int> ea, eb, bedge;
    std::unordered_map<int64_t, int> em;
    auto edge = [&](int a, int b) {
      auto [it, isnew] = em.try_emplace((int64_t)std::min(a, b) * (int64_t)(1 << 30) + std::max(a, b), (int)ea.size());
      if (isnew) {
        ea.push_back(std::min(a, b));
        eb.push_back(std::max(a, b));
      }
      return it->second;
    };
    for (size_t k = 0; k < N.br.size(); ++k) {
      const auto& r = N.br[k];
      if (!r.on || r.i == r.j) continue;
      id.push_back((int)k);
      bedge.push_back(edge(r.i, r.j));
    }
    if (rows && !rows->empty()) {
      cr = *rows;
      std::map<int, int> nk;
      std::sort(cr.begin(), cr.end(), [](const Row& x, const Row& y) { return x.k < y.k; });
      for (auto& q : cr)
        if (!q.weak && !nk.count(q.k)) {
          const auto& K = N.ctg[q.k];
          const int j = (int)node.size();
          nk[q.k] = j;
          Node d;
          d.k = q.k;
          d.tile = N.nb + j;
          d.gen = K.gen;
          d.br = K.br;
          d.bus = -1;
          d.e0 = d.e1 = -1;
          if (d.gen >= 0) {
            d.bus = N.gen[d.gen].bus;
            d.e0 = edge(d.tile, d.bus);
          } else {
            d.e0 = edge(d.tile, N.br[d.br].i);
            d.e1 = edge(d.tile, N.br[d.br].j);
          }
          node.push_back(d);
        }
      for (auto& q : cr)
        if (!q.weak) {
          const int t_ = node[nk[q.k]].tile;
          if (q.br >= 0) {
            edge(t_, N.br[q.br].i);
            edge(t_, N.br[q.br].j);
          } else
            edge(t_, q.bus);
        }
      nb += (int)node.size();
    }
    nl = (int)id.size();
    ne = (int)ea.size();
    ls.dmax = (int64_t)1 << 40;  // keep the factor in double precision
    ls.analyze(nb, ea, eb, threads);
    // edges in order of their earlier bus
    vector<int> eo(ne), en(ne);
    vector<int64_t> ep(ne);
    for (int e = 0; e < ne; ++e) eo[e] = e;
    std::sort(eo.begin(), eo.end(), [&](int x, int y) { return ls.epos[x] < ls.epos[y]; });
    for (int e = 0; e < ne; ++e) {
      en[eo[e]] = e;
      ep[e] = ls.epos[eo[e]];
    }
    ls.reindex_edges(ep);
    vector<int> bo(nl);
    for (int k = 0; k < nl; ++k) bo[k] = k;
    std::sort(bo.begin(), bo.end(),
              [&](int x, int y) { return en[bedge[x]] != en[bedge[y]] ? en[bedge[x]] < en[bedge[y]] : x < y; });
    vector<int> id2(nl);
    be.resize(nl);
    for (int k = 0; k < nl; ++k) {
      id2[k] = id[bo[k]];
      be[k] = en[bedge[bo[k]]];
    }
    id = id2;
    pos.assign(N.br.size(), -1);
    eL.resize(ne);
    eH.resize(ne);
    for (int e = 0; e < ne; ++e) {
      const int a = ls.iperm[ea[e]], b_ = ls.iperm[eb[e]];
      eL[en[e]] = std::min(a, b_);
      eH[en[e]] = std::max(a, b_);
    }
    for (int q = 0; q < 4; ++q) {
      A[q].resize(nl);
      C[q].resize(nl);
      S[q].resize(nl);
    }
    bi.resize(nl);
    bj.resize(nl);
    flip.resize(nl);
    line.resize(nl);
    ra.resize(nl);
    for (int k = 0; k < nl; ++k) {
      const auto& r = N.br[id[k]];
      pos[id[k]] = k;
      bi[k] = ls.iperm[r.i];
      bj[k] = ls.iperm[r.j];
      flip[k] = bi[k] > bj[k];
      line[k] = r.line;
      ra[k] = r.ra;
      for (int q = 0; q < 4; ++q) {
        A[q][k] = r.A[q];
        C[q][k] = r.C[q];
        S[q][k] = r.S[q];
      }
    }
    adj0.assign(nb + 1, 0);
    adjl.resize(2 * nl);
    for (int k = 0; k < nl; ++k) {
      ++adj0[bi[k] + 1];
      ++adj0[bj[k] + 1];
    }
    for (int i = 0; i < nb; ++i) adj0[i + 1] += adj0[i];
    {
      vector<int> f(adj0.begin(), adj0.end() - 1);
      for (int k = 0; k < nl; ++k) {
        adjl[f[bi[k]]++] = 2 * k;
        adjl[f[bj[k]]++] = 2 * k + 1;
      }
    }
    for (auto* x : {&pd, &qd, &gs, &bs, &blo, &bhi, &vlo, &vhi, &linv, &lint}) x->assign(nb, 0.0);
    hasb.assign(nb, 0);
    fixv.assign(nb, 0);
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      if (q >= N.nb) {
        fixv[i] = 2;
        continue;
      }  // node of an outage
      pd[i] = N.pd[q];
      qd[i] = N.qd[q];
      gs[i] = N.gs[q];
      bs[i] = N.bs[q];
      blo[i] = N.blo[q];
      bhi[i] = N.bhi[q];
      vlo[i] = N.vlo[q];
      vhi[i] = N.vhi[q];
      hasb[i] = bhi[i] - blo[i] > 1e-7;
      fixv[i] = vhi[i] - vlo[i] < 1e-7;
    }
    double cap = -1;
    for (auto& g : N.gen)
      if (g.on && g.ph > cap) {
        cap = g.ph;
        ref = ls.iperm[g.bus];
      }
    gnode.assign(N.gen.size(), -1);
    bnode.assign(nl, -1);
    for (size_t j = 0; j < node.size(); ++j) {
      Node& d = node[j];
      d.tile = ls.iperm[d.tile];
      d.e0 = en[d.e0];
      if (d.gen >= 0) {
        d.bus = ls.iperm[d.bus];
        gnode[d.gen] = (int)j;
      } else {
        d.e1 = en[d.e1];
        d.br = pos[d.br];
        bnode[d.br] = (int)j;
      }
    }
    if (!cr.empty()) {
      for (auto& q : cr) {
        if (q.br >= 0)
          q.br = pos[q.br];
        else
          q.bus = ls.iperm[q.bus];
      }
      std::stable_sort(cr.begin(), cr.end(), [](const Row& x, const Row& y) {
        return (x.br < 0) != (y.br < 0) ? x.br >= 0
               : x.br >= 0              ? (x.br != y.br ? x.br < y.br : x.side < y.side)
                                        : x.bus < y.bus;
      });
      std::map<int, int> nk;
      for (size_t j = 0; j < node.size(); ++j) nk[node[j].k] = (int)j;
      re0.resize(cr.size());
      re1.assign(cr.size(), -1);
      rnode.assign(cr.size(), -1);
      cbeg.assign(nl + 1, 0);
      nr = 0;
      for (size_t q = 0; q < cr.size(); ++q) {
        auto& z = cr[q];
        if (z.br >= 0) {
          ++cbeg[z.br + 1];
          ++nr;
        }
        if (z.weak) continue;
        const int j = nk[z.k];
        node[j].rows.push_back((int)q);
        rnode[q] = node[j].tile;
        const int t_ = ls.perm[node[j].tile];
        auto fe = [&](int b_) {
          b_ = ls.perm[b_];
          return en[em.at((int64_t)std::min(t_, b_) * (int64_t)(1 << 30) + std::max(t_, b_))];
        };
        if (z.br >= 0) {
          re0[q] = fe(bi[z.br]);
          re1[q] = fe(bj[z.br]);
        } else
          re0[q] = fe(z.bus);
      }
      for (int k = 0; k < nl; ++k) cbeg[k + 1] += cbeg[k];
      const size_t n_ = cr.size();
      cs.resize(n_);
      cy.resize(n_);
      cg.resize(3 * n_);
      czl.resize(3 * n_);
      czu.resize(3 * n_);
      cc.resize(3 * n_);
      cwd.resize(3 * n_);
    }
    acc.resize(nt());
    Kd.resize(16 * (size_t)nb);
    Ke.resize(16 * (size_t)ne);
    rhs.resize(4 * (size_t)nb);
    sol.resize(4 * (size_t)nb);
    res.resize(4 * (size_t)nb);
    build_segments();
  }
  vector<double> q0;            // outage: starting reactive power above the lower limit, by bus
  vector<double> nH, nR, nlam;  // Hessian and gradient of the node variables
  vector<double> gext;          // extra price of each generator's real power
  void build_segments() {
    struct Sg {
      int row, gen;
      double sgn, w, m;
    };
    vector<Sg> L;
    gfix.assign(2 * nb, 0.0);
    double gm = 1;
    auto pieces = [&](const go::Gen& g, auto f) {  // f(length, slope)
      double x = g.pl;
      const int n = (int)g.cx.size();
      double last = -1e300;
      for (int k = 0; k < n - 1 && x < g.ph - 1e-9; ++k) {
        const double e = k == n - 2 ? g.ph : std::min(g.ph, g.cx[k + 1]);
        if (e <= x + 1e-9) continue;
        last = std::max(last, (g.cy[k + 1] - g.cy[k]) / (g.cx[k + 1] - g.cx[k]));
        f(e - x, last);
        x = e;
      }
    };
    for (auto& g : N.gen)
      if (g.on) pieces(g, [&](double, double s) { gm = std::max(gm, std::fabs(s)); });
    fs = 100 / std::min(gm, 1e2 * N.base);
    fconst = 0;  // prices above 100 USD/MWh do not set the scale
    for (size_t q = 0; q < N.gen.size(); ++q) {
      const auto& g = N.gen[q];
      if (!g.on) continue;
      const int i = ls.iperm[g.bus],
                ip = gnode[q] >= 0 ? node[gnode[q]].tile : i;  // a unit with an outage node is bought there
      gfix[2 * ip] += g.pl;
      gfix[2 * i + 1] += g.ql;
      fconst += fs * go::gen_cost(g, g.pl);
      pieces(g, [&](double len, double s) { L.push_back({2 * ip, (int)q, 1, len, fs * s}); });
      if (g.qh - g.ql > 1e-7) L.push_back({2 * i + 1, (int)q, 1, g.qh - g.ql, 0});
    }
    for (int n = 0; n < 3; ++n) {
      sw[n] = n < 2 ? go::PB[n] / N.base : 1e30;
      sc[n] = 0.5 * go::PC[n] * N.base * fs;
    }
    for (int r = 0; r < 2 * nb; ++r)
      if (fixv[r >> 1] != 2)
        for (int s = 0; s < 2; ++s)
          for (int n = 0; n < NS; ++n) L.push_back({r, -1, s ? -1.0 : 1.0, n == NS - 1 ? 1e30 : sw[n], sc[n]});
    std::stable_sort(L.begin(), L.end(), [](const Sg& x, const Sg& y) { return x.row < y.row; });
    const int n = (int)L.size();
    srow.resize(n);
    sgen.resize(n);
    for (auto* x : {&sgn, &t, &w, &m, &zl, &zu}) x->resize(n);
    sbeg.assign(2 * nb + 1, 0);
    for (int j = 0; j < n; ++j) {
      srow[j] = L[j].row;
      sgen[j] = L[j].gen;
      sgn[j] = L[j].sgn;
      w[j] = L[j].w;
      m[j] = L[j].m;
      ++sbeg[srow[j] + 1];
    }
    for (int r = 0; r < 2 * nb; ++r) sbeg[r + 1] += sbeg[r];
  }
  // Outage: q range of every bus holding its voltage (width qw > 0), three penalty blocks; prices in units of the first
  // block / 100.
  void outage_segments(const vector<double>& qw) {
    NS = 3;
    fs = 100 / (go::PC[0] * N.base);
    fconst = 0;
    for (int n = 0; n < 3; ++n) {
      sw[n] = n < 2 ? go::PB[n] / N.base : 1e30;
      sc[n] = go::PC[n] * N.base * fs;
    }
    size_t n = 0;
    sbeg.assign(2 * nb + 1, 0);
    for (int i = 0; i < nb; ++i) {
      sbeg[2 * i + 1] = 6;
      sbeg[2 * i + 2] = 6 + (qw[i] > 0);
    }
    for (int q = 0; q < 2 * nb; ++q) sbeg[q + 1] += sbeg[q];
    n = sbeg[2 * nb];
    srow.resize(n);
    sgen.resize(n);
    for (auto* x : {&sgn, &t, &w, &m, &zl, &zu}) x->resize(n);
    for (int q = 0; q < 2 * nb; ++q) {
      int j = sbeg[q];
      for (int s_ = 0; s_ < 2; ++s_)
        for (int k = 0; k < 3; ++k, ++j) {
          srow[j] = q;
          sgen[j] = -1;
          sgn[j] = s_ ? -1 : 1;
          w[j] = sw[k];
          m[j] = sc[k];
        }
      if (j < sbeg[q + 1]) {
        srow[j] = q;
        sgen[j] = -2;
        sgn[j] = 1;
        w[j] = qw[q >> 1];
        m[j] = 0;
      }
    }
  }
  static double seg0(double c, double w_, double mu_,
                     double y) {  // central value of a segment of price c when its row pays y
    const double d = c - y;       // d = mu / t - mu / (w - t)
    if (w_ > 1e20) return d > 0 ? mu_ / d : 1e30;
    const double D = std::sqrt(d * d * w_ * w_ + 4 * mu_ * mu_);  // d t^2 - (d w + 2 mu) t + mu w = 0
    const double B = d * w_ + 2 * mu_;
    return std::min(std::max(2 * mu_ * w_ / (B + D), 1e-12 * w_), w_ * (1 - 1e-12));
  }
  void init_segment(int j, double y) {
    t[j] = w[j] > 1e20 ? mu / std::max(m[j] - y, 0.1 * m[j] + 1e-3) : seg0(m[j], w[j], mu, y);
    zl[j] = mu / t[j];
    zu[j] = w[j] > 1e20 ? 0 : mu / (w[j] - t[j]);
  }
  // start from a state of the grid
  // Voltages of a start, moved off their bounds. Buses joined by branches of almost no impedance get one common factor:
  // moved one by one, 0.01 p.u. between two of them would be a flow of hundreds of p.u.
  vector<int> stiff;
  double ystiff = 200, near = 1e-3,
         slip = 0.1;    // group of each bus; distance kept from a bound if the group cannot move:
  vector<double> ybus;  // relative to the width, and not more than a flow of slip p.u. in the stiffest branch
  void groups() {
    stiff.resize(nb);
    ybus.assign(nb, 1.0);
    for (int i = 0; i < nb; ++i) stiff[i] = i;
    auto root = [&](int i) {
      while (stiff[i] != i) i = stiff[i] = stiff[stiff[i]];
      return i;
    };
    for (int l = 0; l < nl; ++l)
      if (const double y = std::max(std::hypot(A[1][l], A[2][l]), std::hypot(A[2][l], A[3][l])); y > ystiff) {
        ybus[bi[l]] = std::max(ybus[bi[l]], y);
        ybus[bj[l]] = std::max(ybus[bj[l]], y);
        const int p = root(bi[l]), q = root(bj[l]);
        if (p != q) stiff[std::max(p, q)] = std::min(p, q);
      }
    for (int i = 0; i < nb; ++i) stiff[i] = root(i);
  }
  void start_voltages(const Point& x) {
    if (stiff.empty()) groups();
    vector<double> lo(nb, 0.0), hi(nb, 1e9), sum(nb, 0.0);
    vector<int> fixed(nb, 0);
    const double pv = o.pushv >= 0 ? o.pushv : o.push;
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i], g = stiff[i];
      if (q >= N.nb || !(x.v[q] > 0)) continue;
      const double wv = vhi[i] - vlo[i];
      if (fixv[i]) {
        sum[g] += 0.5 * (vlo[i] + vhi[i]) / x.v[q];
        ++fixed[g];
      } else {
        lo[g] = std::max(lo[g], (vlo[i] + pv * wv) / x.v[q]);
        hi[g] = std::min(hi[g], (vhi[i] - pv * wv) / x.v[q]);
      }
    }
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i], g = stiff[i];
      if (q >= N.nb) continue;
      if (fixv[i]) {
        v[i] = 0.5 * (vlo[i] + vhi[i]);
        continue;
      }
      const double f = fixed[g]         ? sum[g] / fixed[g]
                       : lo[g] <= hi[g] ? std::min(std::max(1.0, lo[g]), hi[g])
                                        : 0.5 * (lo[g] + hi[g]),
                   d = std::min(std::min(near, pv) * (vhi[i] - vlo[i]), slip / ybus[i]);
      v[i] = std::min(std::max(f * x.v[q], vlo[i] + d), vhi[i] - d);
    }
  }
  // paid: buses (own numbering) where the state x leaves reactive power unbalanced; the priced variables take it over
  void start(const Point& x, double mu_, const vector<std::pair<int, double>>* paid = nullptr) {
    mu = mu_;
    for (auto* q : {&th, &v, &b, &zvl, &zvu, &zbl, &zbu}) q->assign(nb, 0.0);
    lam.assign(2 * nb, 0.0);
    start_voltages(x);
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      if (q >= N.nb) continue;
      const double wb = bhi[i] - blo[i];
      th[i] = x.th[q];
      b[i] = hasb[i] ? std::min(std::max(x.b[q], blo[i] + o.push * wb), bhi[i] - o.push * wb) : 0.5 * (blo[i] + bhi[i]);
      if (fixv[i] == 0) {
        zvl[i] = mu / (v[i] - vlo[i]);
        zvu[i] = mu / (vhi[i] - v[i]);
      }
      if (hasb[i]) {
        zbl[i] = mu / (b[i] - blo[i]);
        zbu[i] = mu / (bhi[i] - b[i]);
      }
    }
    const double tr = th[ref];
    for (int i = 0; i < nb; ++i)
      if (fixv[i] != 2) th[i] -= tr;
    // generators: the given output, pushed inside; slacks small
    vector<double> left(N.gen.size());
    for (size_t g = 0; g < N.gen.size(); ++g) left[g] = N.gen[g].on ? x.p[g] - N.gen[g].pl : 0;
    for (size_t j = 0; j < t.size(); ++j) {
      if (sgen[j] == -2) {
        const double a = std::min(std::max(q0[srow[j] >> 1], o.push * w[j]), (1 - o.push) * w[j]);
        t[j] = a;
        zl[j] = mu / a;
        zu[j] = mu / (w[j] - a);
        continue;
      }
      if (sgen[j] < 0) {
        init_segment((int)j, 0);
        continue;
      }
      const auto& g = N.gen[sgen[j]];
      double a;
      if (srow[j] & 1)
        a = x.q[sgen[j]] - g.ql;
      else {
        a = std::min(std::max(left[sgen[j]], 0.0), w[j]);
        left[sgen[j]] -= a;
      }
      t[j] = std::min(std::max(a, 0.1 * w[j]), 0.9 * w[j]);
      zl[j] = mu / t[j];
      zu[j] = mu / (w[j] - t[j]);
    }
    rs.assign(2 * nl, 0.0);
    ry.assign(2 * nl, 0.0);
    for (auto* q : {&sg, &zsl, &zsu}) q->assign(NS * nl, 0.0);
    F.resize(4 * nl);
    G.resize(12 * nl);
    flows(th, v, F, G);
    for (int k = 0; k < nl; ++k) {
      const double h = std::max(std::hypot(F[4 * k], F[4 * k + 1]) - ra[k] * (line[k] ? v[bi[k]] : 1),
                                std::hypot(F[4 * k + 2], F[4 * k + 3]) - ra[k] * (line[k] ? v[bj[k]] : 1));
      for (int s = 0; s < 2; ++s) {
        rs[2 * k + s] = std::max(-h, 0.1 * ra[k] + 1e-2);
        ry[2 * k + s] = mu / rs[2 * k + s];
      }
      for (int n = 0; n < NS; ++n) {
        const double W = n == NS - 1 ? 1e30 : sw[n];
        const double x_ = W > 1e20 ? mu / sc[n] : seg0(sc[n], W, mu, 0);
        sg[NS * k + n] = x_;
        zsl[NS * k + n] = mu / x_;
        zsu[NS * k + n] = W > 1e20 ? 0 : mu / (W - x_);
      }
    }
    for (auto& d : node) {
      if (d.gen >= 0) {
        th[d.tile] = gfix[2 * d.tile];
        for (int j = sbeg[2 * d.tile]; j < sbeg[2 * d.tile + 1]; ++j) th[d.tile] += t[j];
        v[d.tile] = 0;
      } else {
        th[d.tile] = F[4 * d.br];
        v[d.tile] = F[4 * d.br + 1];
      }
    }
    for (int k = 0; k < (int)cr.size(); ++k) init_row(k);
    if (paid && !paid->empty() && cm) {  // the price at which the central values of the segments sum to the imbalance
      acc.resize(nt());
      cb.resize(2 * nb);
      rh.resize(2 * nl);
      ch.resize(cr.size());
      Dv = D;
      residuals(th, v, b, t, rs, sg, cs, cg, F, G, cb, rh, ch);
      for (auto& e : *paid) {
        const int q = 2 * e.first + 1, j = sbeg[q];
        double c = cb[q];
        for (int k = 0; k < 6; ++k) c += sgn[j + k] * t[j + k];
        double lo = -m[j + 2], hi = m[j + 2];
        for (int z = 0; z < 60; ++z) {
          const double y = 0.5 * (lo + hi);
          double g = 0;
          for (int k = 0; k < 3; ++k) g += seg0(m[j + k], w[j + k], mu, y) - seg0(m[j + k], w[j + k], mu, -y);
          (g > c ? hi : lo) = y;
        }
        const double y = 0.5 * (lo + hi);
        lam[q] = y;
        for (int k = 0; k < 6; ++k) {
          t[j + k] = seg0(m[j + k], w[j + k], mu, sgn[j + k] * y);
          zl[j + k] = mu / t[j + k];
          zu[j + k] = w[j + k] > 1e20 ? 0 : mu / (w[j + k] - t[j + k]);
        }
      }
    }
  }
  double shift(const Row& r, int nd, const vector<double>& T, const vector<double>& V) const {
    return nd < 0 ? 0 : r.m[0] * (T[nd] - r.u0[0]) + r.m[1] * (V[nd] - r.u0[1]);
  }
  double row_value(const Row& r, const double* f, double vs, double s, double* u) const {
    const double P = f[2 * r.side] + r.cP + r.dP * s, Q = f[2 * r.side + 1] + r.cQ + r.dQ * s;
    const Abs a(P, Q, 0.5 * r.R);
    if (u) {
      u[0] = P * a.k;
      u[1] = Q * a.k;
      u[2] = a.k;
      u[3] = u[0] * r.dP + u[1] * r.dQ;
      u[4] = a.e;
      u[5] = P;
      u[6] = Q;
    }
    return a.a - r.R * (line[r.br] ? vs + r.cv : 1);
  }
  double row_h(int q, const vector<double>& f, const vector<double>& T, const vector<double>& V) const {
    const Row& r = cr[q];
    const double s = shift(r, rnode[q], T, V);
    return r.br >= 0 ? row_value(r, &f[4 * r.br], V[r.side ? bj[r.br] : bi[r.br]], s, nullptr)
                     : r.sg * (V[r.bus] + r.cv + s - r.lim);
  }
  void init_row(int k) {
    const Row& r = cr[k];
    const double h = row_h(k, F, th, v), wt = 0.5 / std::max<size_t>(N.ctg.size(), 1) * fs;
    for (int n = 0; n < 3; ++n) {
      cc[3 * k + n] = std::max(r.c[n] * wt * r.n, 1e-6);
      cwd[3 * k + n] = n < 2 ? r.w[n] : 1e30;
    }
    double lo = 0, hi = cc[3 * k + 2];  // y with sum sigma(y) - mu / y = h
    for (int q = 0; q < 60; ++q) {
      const double y = 0.5 * (lo + hi);
      double g = -mu / y;
      for (int n = 0; n < 3; ++n) g += seg0(cc[3 * k + n], cwd[3 * k + n], mu, y);
      (g > h ? hi : lo) = y;
    }
    const double y = std::max(0.5 * (lo + hi), 1e-300);
    cy[k] = y;
    cs[k] = mu / y;
    for (int n = 0; n < 3; ++n) {
      const double x = seg0(cc[3 * k + n], cwd[3 * k + n], mu, y);
      cg[3 * k + n] = x;
      czl[3 * k + n] = mu / x;
      czu[3 * k + n] = n == 2 ? 0 : mu / (cwd[3 * k + n] - x);
    }
  }
  void flows(const vector<double>& T, const vector<double>& V, vector<double>& f, vector<double>& g) {
    par(nl, [&](int, int k0, int k1) {
      for (int k = k0; k < k1; ++k) {
        const double vi = V[bi[k]], vj = V[bj[k]], d = T[bi[k]] - T[bj[k]], c = std::cos(d) * vi * vj,
                     s = std::sin(d) * vi * vj;
        for (int q = 0; q < 4; ++q) {
          const double x = C[q][k] * c + S[q][k] * s, va = q < 2 ? vi : vj, a = A[q][k] * va;
          f[4 * k + q] = a * va + x;
          double* e = &g[12 * k + 3 * q];
          e[0] = S[q][k] * c - C[q][k] * s;
          e[1] = x / vi + (q < 2 ? 2 * a : 0);
          e[2] = x / vj + (q < 2 ? 0 : 2 * a);
        }
      }
    });
  }
  // residuals at a point; returns the 1-norm; acc[..].a[1] holds the largest entry
  double residuals(const vector<double>& T, const vector<double>& V, const vector<double>& B, const vector<double>& t_,
                   const vector<double>& rs_, const vector<double>& sg_, const vector<double>& cs_,
                   const vector<double>& cg_, vector<double>& f, vector<double>& g, vector<double>& c,
                   vector<double>& h, vector<double>& hc) {
    flows(T, V, f, g);
    const double rw = std::min(1.0, 10.0 / std::max<size_t>(N.ctg.size(), 1));
    par(nl, [&](int me, int k0, int k1) {
      double s = 0, mx = 0;
      for (int k = k0; k < k1; ++k) {
        double o_ = 0;
        for (int n = 0; n < NS; ++n) o_ += sg_[NS * k + n];
        for (int d = 0; d < 2; ++d) {
          const double x = Abs(f[4 * k + 2 * d], f[4 * k + 2 * d + 1], 0.5 * ra[k]).a -
                           ra[k] * (line[k] ? V[d ? bj[k] : bi[k]] : 1) - o_ + rs_[2 * k + d];
          h[2 * k + d] = x;
          s += std::fabs(x);
          mx = std::max(mx, std::fabs(x));
        }
        if (!cr.empty())
          for (int q = cbeg[k]; q < cbeg[k + 1]; ++q) {
            const double x = row_h(q, f, T, V) - cg_[3 * q] - cg_[3 * q + 1] - cg_[3 * q + 2] + cs_[q];
            hc[q] = x;
            s += std::fabs(x) * rw;
            mx = std::max(mx, std::fabs(x));
          }
      }
      acc[me].a[0] = s;
      acc[me].a[1] = mx;
    });
    double s0 = sum(0), m0 = top(1);
    for (size_t q = nr; q < cr.size(); ++q) {
      const double x = row_h((int)q, f, T, V) - cg_[3 * q] - cg_[3 * q + 1] - cg_[3 * q + 2] + cs_[q];
      hc[q] = x;
      s0 += std::fabs(x) * rw;
      m0 = std::max(m0, std::fabs(x));
    }
    if (!node.empty()) {
      xt.assign(2 * nb, 0.0);
      for (auto& d : node) {
        const int i = d.tile;
        xt[2 * i] += T[i];
        xt[2 * i + 1] += V[i];
        if (d.gen >= 0)
          xt[2 * d.bus] -= T[i];
        else {
          xt[2 * i] -= f[4 * d.br];
          xt[2 * i + 1] -= f[4 * d.br + 1];
        }
      }
    }
    if (cm) {
      pD.assign(nb, 0.0);
      for (auto& u : unit) pD[u.bus] += std::min(std::max(u.p0 + u.alpha * Dv, u.lo), u.hi);
    }
    par(nb, [&](int me, int i0, int i1) {
      double s = 0, mx = 0;
      for (int i = i0; i < i1; ++i) {
        const double v2 = V[i] * V[i];
        double p = pd[i] + gs[i] * v2 - gfix[2 * i] - (cm ? pD[i] : 0),
               q = qd[i] - (bs[i] + B[i]) * v2 - gfix[2 * i + 1];
        for (int a = adj0[i]; a < adj0[i + 1]; ++a) {
          const int e = 2 * adjl[a];
          p += f[e];
          q += f[e + 1];
        }
        if (!node.empty()) {
          p += xt[2 * i];
          q += xt[2 * i + 1];
        }
        for (int j = sbeg[2 * i]; j < sbeg[2 * i + 1]; ++j) p -= sgn[j] * t_[j];
        for (int j = sbeg[2 * i + 1]; j < sbeg[2 * i + 2]; ++j) q -= sgn[j] * t_[j];
        c[2 * i] = p;
        c[2 * i + 1] = q;
        s += std::fabs(p) + std::fabs(q);
        mx = std::max({mx, std::fabs(p), std::fabs(q)});
      }
      acc[me].a[0] = s;
      acc[me].a[1] = mx;
    });
    pr_ = std::max(m0, top(1));
    return s0 + sum(0);
  }
  double pr_ = 0;
  // barrier function and objective
  double bobj = 0, blog = 0;  // objective and sum of logarithms at the last call
  double barrier(const vector<double>& T, const vector<double>& V, const vector<double>& B, const vector<double>& t_,
                 const vector<double>& rs_, const vector<double>& sg_, const vector<double>& cs_,
                 const vector<double>& cg_, double* f_) {
    par((int)t_.size(), [&](int me, int a, int e) {
      double f = 0;
      LogSum lg;
      for (int j = a; j < e; ++j) {
        f += m[j] * t_[j];
        if (sgen[j] >= 0 && !(srow[j] & 1) && !gext.empty()) f += gext[sgen[j]] * t_[j];
        lg(w[j] > 1e20 ? t_[j] : t_[j] * (w[j] - t_[j]));
      }
      acc[me].a[0] = f;
      acc[me].a[1] = lg.value();
    });
    double f = sum(0), l = sum(1);
    par(nl, [&](int me, int a, int e) {
      double f = 0;
      LogSum lg;
      for (int k = a; k < e; ++k) {
        lg(rs_[2 * k] * rs_[2 * k + 1]);
        for (int n = 0; n < NS; ++n) {
          const double x = sg_[NS * k + n];
          f += sc[n] * x;
          lg(n == NS - 1 ? x : x * (sw[n] - x));
        }
        if (!cr.empty())
          for (int q = cbeg[k]; q < cbeg[k + 1]; ++q) {
            lg(cs_[q]);
            for (int n = 0; n < 3; ++n) {
              const double x = cg_[3 * q + n];
              f += cc[3 * q + n] * x;
              lg(n == 2 ? x : x * (cwd[3 * q + n] - x));
            }
          }
      }
      acc[me].a[0] = f;
      acc[me].a[1] = lg.value();
    });
    f += sum(0);
    l += sum(1);
    {
      LogSum lg;
      for (size_t q = nr; q < cr.size(); ++q) {
        lg(cs_[q]);
        for (int n = 0; n < 3; ++n) {
          const double x = cg_[3 * q + n];
          f += cc[3 * q + n] * x;
          lg(n == 2 ? x : x * (cwd[3 * q + n] - x));
        }
      }
      l += lg.value();
    }
    par(nb, [&](int me, int a, int e) {
      double f = 0;
      LogSum lg;
      for (int i = a; i < e; ++i) {
        f += linv[i] * V[i] + lint[i] * T[i];
        if (fixv[i] == 0) lg((V[i] - vlo[i]) * (vhi[i] - V[i]));
        if (hasb[i]) lg((B[i] - blo[i]) * (bhi[i] - B[i]));
      }
      acc[me].a[0] = f;
      acc[me].a[1] = lg.value();
    });
    f += sum(0);
    l += sum(1);
    if (f_) *f_ = f;
    bobj = f;
    blog = l;
    return f - mu * l;
  }
  double price(int j) const { return m[j] + (sgen[j] >= 0 && !(srow[j] & 1) && !gext.empty() ? gext[sgen[j]] : 0); }

  // Newton matrix and right-hand side for the current mu
  // For each priced variable, at the current iterate and mu: the inverse of its curvature, its residual without the
  // price of its row, and the reciprocals of the distances to its bounds (0 if there is no upper one).
  vector<double> iS, rD, i0, i1;
  void prepare_segments() {
    const int n = (int)t.size();
    for (auto* x : {&iS, &rD, &i0, &i1}) x->resize(n);
    const bool ext = !gext.empty();
    par(n, [&](int, int a, int e) {
      const double *T = t.data(), *W_ = w.data(), *L = zl.data(), *U = zu.data(), *M = m.data(), mu_ = mu,
                   hmin = o.hmin;
      double *A_ = i0.data(), *B_ = i1.data(), *S_ = iS.data(), *R_ = rD.data();
#pragma omp simd
      for (int j = a; j < e; ++j) {
        const double p = 1 / T[j], u = W_[j] > 1e20 ? 0.0 : 1 / (W_[j] - T[j]), Sg = L[j] * p + U[j] * u;
        A_[j] = p;
        B_[j] = u;
        S_[j] = 1 / (Sg > hmin ? Sg : hmin);
        R_[j] = M[j] - mu_ * p + mu_ * u;
      }
      if (ext)
        for (int j = a; j < e; ++j)
          if (sgen[j] >= 0 && !(srow[j] & 1)) rD[j] += gext[sgen[j]];
    });
  }
  void assemble(double dw) {
    if (!node.empty()) {
      etaP.assign(nl, 0.0);
      etaQ.assign(nl, 0.0);
      for (auto& d : node)
        if (d.gen < 0) {
          etaP[d.br] = lam[2 * d.tile];
          etaQ[d.br] = lam[2 * d.tile + 1];
        }
    }
    if (!cr.empty()) cb0.assign(2 * cr.size(), 0.0);
    H3.resize(6 * nl);
    r3.resize(3 * nl);
    Wt.resize(3 * nl);
    rho.resize(2 * nl);
    cW.resize(cr.size());
    crho.resize(cr.size());
    crow.resize(3 * cr.size());
    par(ne, [&](int, int a, int e) { std::memset(Ke.p + 16 * (size_t)a, 0, (size_t)(e - a) * 128); });
    par(nl, [&](int, int k0, int k1) {
      for (int k = k0; k < k1; ++k) {
        const int i = bi[k], j = bj[k];
        const double *f = &F[4 * k], *g = &G[12 * k], vi = v[i], vj = v[j];
        double nu[4] = {lam[2 * i], lam[2 * i + 1], lam[2 * j], lam[2 * j + 1]};
        if (!node.empty()) {
          nu[0] -= etaP[k];
          nu[1] -= etaQ[k];
        }
        double* H = &H3[6 * k];
        double* r = &r3[3 * k];  // (th_ij, vi, vj): 00 01 02 11 12 22
        for (int q = 0; q < 6; ++q) H[q] = 0;
        for (int q = 0; q < 3; ++q) r[q] = 0;
        // overload segments of the base limits
        double D = 0, E = 0;
        const double yy = ry[2 * k] + ry[2 * k + 1];
        for (int n = 0; n < NS; ++n) {
          const int s = NS * k + n;
          const double x = sg[s], u = sw[n] - x;
          const bool last = n == NS - 1;
          const double Sg = zsl[s] / x + (last ? 0 : zsu[s] / u), rd = sc[n] - yy - mu / x + (last ? 0 : mu / u);
          D += 1 / Sg;
          E += rd / Sg;
        }
        double a[2][3];
        for (int d = 0; d < 2; ++d) {
          // M: Hessian in (P, Q, v_side), z: gradient
          const double *fd = f + 2 * d, *gp = g + 6 * d, *gq = gp + 3;
          const Abs ab(fd[0], fd[1], 0.5 * ra[k]);
          const double ux = fd[0] * ab.k, uy = fd[1] * ab.k, y = ry[2 * k + d];
          double M[6] = {y * (ab.k + ab.e * fd[0] * fd[0]),
                         y * ab.e * fd[0] * fd[1],
                         0,
                         y * (ab.k + ab.e * fd[1] * fd[1]),
                         0,
                         0};  // PP PQ Pv QQ Qv vv
          double z[3] = {y * ux, y * uy, 0}, q3[3] = {0, 0, 0};
          const double Rv = line[k] ? ra[k] : 0;
          for (int c = 0; c < 3; ++c) a[d][c] = ux * gp[c] + uy * gq[c];
          a[d][1 + d] -= Rv;
          z[2] -= y * Rv;
          rho[2 * k + d] = rh[2 * k + d] + mu / y - rs[2 * k + d] + E;
          if (!cr.empty())
            for (int q = cbeg[k]; q < cbeg[k + 1]; ++q)
              if (cr[q].side == d) {
                const Row& R = cr[q];
                double u[7];
                row_value(R, f, d ? vj : vi, shift(R, rnode[q], th, v), u);
                cb0[2 * q] = u[3] * R.m[0];
                cb0[2 * q + 1] = u[3] * R.m[1];
                double Dc = cs[q] / cy[q], Ec = ch[q] + mu / cy[q] - cs[q];
                for (int n = 0; n < 3; ++n) {
                  const int s = 3 * q + n;
                  const double x = cg[s], uu = cwd[s] - x;
                  const double Sg = czl[s] / x + (n == 2 ? 0 : czu[s] / uu),
                               rd = cc[s] - cy[q] - mu / x + (n == 2 ? 0 : mu / uu);
                  Dc += 1 / Sg;
                  Ec += rd / Sg;
                }
                const double W = 1 / (Dc + 1e-9), rv = line[k] ? R.R : 0, cu = cy[q] * u[2], ce = cy[q] * u[4],
                             W_r = W * Ec;
                cW[q] = W;
                crho[q] = Ec;
                for (int c = 0; c < 3; ++c) crow[3 * q + c] = u[0] * gp[c] + u[1] * gq[c];
                crow[3 * q + 1 + d] -= rv;
                M[0] += cu + ce * u[5] * u[5] + W * u[0] * u[0];
                M[1] += ce * u[5] * u[6] + W * u[0] * u[1];
                M[3] += cu + ce * u[6] * u[6] + W * u[1] * u[1];
                M[2] -= W * u[0] * rv;
                M[4] -= W * u[1] * rv;
                M[5] += W * rv * rv;
                const double yq = cy[q];
                z[0] += yq * u[0];
                z[1] += yq * u[1];
                z[2] -= yq * rv;
                q3[0] += W_r * u[0];
                q3[1] += W_r * u[1];
                q3[2] -= W_r * rv;
              }
          nu[2 * d] += z[0];
          nu[2 * d + 1] += z[1];
          const double vs[3] = {0, d == 0 ? 1.0 : 0.0, d == 1 ? 1.0 : 0.0};
          double MT[3][3];
          for (int c = 0; c < 3; ++c) {
            MT[0][c] = M[0] * gp[c] + M[1] * gq[c] + M[2] * vs[c];
            MT[1][c] = M[1] * gp[c] + M[3] * gq[c] + M[4] * vs[c];
            MT[2][c] = M[2] * gp[c] + M[4] * gq[c] + M[5] * vs[c];
          }
          static constexpr int IX[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
          for (int q = 0; q < 6; ++q) {
            const int x = IX[q][0], y_ = IX[q][1];
            H[q] += gp[x] * MT[0][y_] + gq[x] * MT[1][y_] + vs[x] * MT[2][y_];
          }
          // gradient of L (multiplier part of the flows is added through nu below) and condensed residual
          for (int c = 0; c < 3; ++c) r[c] += vs[c] * z[2] + gp[c] * q3[0] + gq[c] * q3[1] + vs[c] * q3[2];
        }
        // base limits: [D + s/y] is 2x2
        {
          const double n0 = 2 * a[0][0] * a[0][0] + a[0][1] * a[0][1] + a[0][2] * a[0][2],
                       n1 = 2 * a[1][0] * a[1][0] + a[1][1] * a[1][1] + a[1][2] * a[1][2];
          const double d0 = D + rs[2 * k] / ry[2 * k] + n0 / o.stiff + 1e-12,
                       d1 = D + rs[2 * k + 1] / ry[2 * k + 1] + n1 / o.stiff + 1e-12, det = d0 * d1 - D * D;
          const double w0 = d1 / det, w1 = d0 / det, wx = -D / det;
          Wt[3 * k] = w0;
          Wt[3 * k + 1] = wx;
          Wt[3 * k + 2] = w1;
          const double e0 = w0 * rho[2 * k] + wx * rho[2 * k + 1], e1 = wx * rho[2 * k] + w1 * rho[2 * k + 1];
          int q = 0;
          for (int x = 0; x < 3; ++x)
            for (int y = x; y < 3; ++y, ++q)
              H[q] += w0 * a[0][x] * a[0][y] + w1 * a[1][x] * a[1][y] + wx * (a[0][x] * a[1][y] + a[1][x] * a[0][y]);
          for (int x = 0; x < 3; ++x) r[x] += a[0][x] * e0 + a[1][x] * e1;
        }
        const double X = (nu[0] * g[2] + nu[1] * g[5]) * vj + (nu[2] * g[7] + nu[3] * g[10]) * vi;
        const double Y = nu[0] * g[0] + nu[1] * g[3] + nu[2] * g[6] + nu[3] * g[9];
        H[0] -= X;
        H[1] += Y / vi;
        H[2] += Y / vj;
        H[4] += X / (vi * vj);
        H[3] += 2 * (nu[0] * A[0][k] + nu[1] * A[1][k]);
        H[5] += 2 * (nu[2] * A[2][k] + nu[3] * A[3][k]);
        for (int c = 0; c < 3; ++c) r[c] += nu[0] * g[c] + nu[1] * g[3 + c] + nu[2] * g[6 + c] + nu[3] * g[9 + c];
      }
    });
    // off-diagonal tiles: branches of one edge are consecutive
    par(ne, [&](int, int e0, int e1) {
      int k = (int)(std::lower_bound(be.begin(), be.end(), e0) - be.begin());
      for (; k < nl && be[k] < e1; ++k) {
        const double *H = &H3[6 * k], *g = &G[12 * k];
        double M[16] = {-H[0], -H[1], -g[0], -g[3], H[2], H[4],  g[2], g[5],
                        g[6],  g[7],  0,     0,     g[9], g[10], 0,    0};  // rows: from-bus, columns: to-bus
        if (bi[k] == ref) M[0] = M[4] = M[8] = M[12] = 0;
        if (bj[k] == ref) M[0] = M[1] = M[2] = M[3] = 0;
        double* E = Ke.p + 16 * (size_t)be[k];
        if (flip[k])
          for (int q = 0; q < 16; ++q) E[q] += M[q];
        else
          for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) E[c + 4 * r] += M[r + 4 * c];
      }
    });
    if (!cr.empty()) {
      nlam.assign(nb, 0.0);
      for (auto& d : node)
        if (d.gen >= 0) nlam[d.tile] = lam[2 * d.bus];
      vK.assign(nb, 0.0);
      vR.assign(nb, 0.0);
      nH.assign(3 * (size_t)nb, 0.0);
      nR.assign(2 * (size_t)nb, 0.0);
      for (size_t q = nr; q < cr.size(); ++q) {
        const Row& R = cr[q];
        double Dc = cs[q] / cy[q], Ec = ch[q] + mu / cy[q] - cs[q];
        for (int n = 0; n < 3; ++n) {
          const size_t s = 3 * q + n;
          const double x = cg[s], uu = cwd[s] - x, Sg = czl[s] / x + (n == 2 ? 0 : czu[s] / uu),
                       rd = cc[s] - cy[q] - mu / x + (n == 2 ? 0 : mu / uu);
          Dc += 1 / Sg;
          Ec += rd / Sg;
        }
        const double W = 1 / (Dc + 1e-9);
        cW[q] = W;
        crho[q] = Ec;
        cb0[2 * q] = R.sg * R.m[0];
        cb0[2 * q + 1] = R.sg * R.m[1];
        crow[3 * q] = R.sg;
        vK[R.bus] += W;
        vR[R.bus] += R.sg * (cy[q] + W * Ec);
      }
      par((int)node.size(), [&](int, int a, int z) {
        // block of a node's row variable x and a bus' column variable y
        auto put = [&](int e, int nd, int bus, int x, int y, double val) {
          double* E = Ke.p + 16 * (size_t)e;
          if (y == 0 && bus == ref) return;
          E[nd > bus ? x + 4 * y : y + 4 * x] += val;
        };
        for (int j = a; j < z; ++j) {
          const Node& d = node[j];
          const int i = d.tile;
          if (d.gen >= 0)
            put(d.e0, i, d.bus, 0, 2, -1);
          else {
            const double* g = &G[12 * d.br];
            const int p = bi[d.br], q = bj[d.br];
            for (int s = 0; s < 2; ++s) {
              put(d.e0, i, p, 2 + s, 0, -g[3 * s]);
              put(d.e0, i, p, 2 + s, 1, -g[3 * s + 1]);
              put(d.e1, i, q, 2 + s, 0, g[3 * s]);
              put(d.e1, i, q, 2 + s, 1, -g[3 * s + 2]);
            }
          }
          for (int q : d.rows) {
            const double W = cW[q], *be_ = &cb0[2 * q], *c = &crow[3 * q], yy = cy[q] + W * crho[q];
            nH[3 * i] += W * be_[0] * be_[0];
            nH[3 * i + 1] += W * be_[0] * be_[1];
            nH[3 * i + 2] += W * be_[1] * be_[1];
            nR[2 * i] += be_[0] * yy;
            nR[2 * i + 1] += be_[1] * yy;
            if (cr[q].br >= 0) {
              const int b0_ = bi[cr[q].br], b1_ = bj[cr[q].br];
              for (int s = 0; s < 2; ++s) {
                put(re0[q], i, b0_, s, 0, W * be_[s] * c[0]);
                put(re0[q], i, b0_, s, 1, W * be_[s] * c[1]);
                put(re1[q], i, b1_, s, 0, -W * be_[s] * c[0]);
                put(re1[q], i, b1_, s, 1, W * be_[s] * c[2]);
              }
            } else
              for (int s = 0; s < 2; ++s) put(re0[q], i, cr[q].bus, s, 1, W * be_[s] * c[0]);
          }
        }
      });
    }
    par(nb, [&](int me, int i0, int i1) {
      double dual = 0;
      for (int i = i0; i < i1; ++i) {
        double* K = Kd.p + 16 * (size_t)i;
        double* R = rhs.p + 4 * (size_t)i;
        double k00 = dw, k10 = 0, k11 = dw, k20 = 0, k21 = 2 * gs[i] * v[i], k30 = 0, k31 = -2 * (bs[i] + b[i]) * v[i],
               d2 = 0, d3 = 0;
        double r0 = lint[i], r1 = linv[i], r2 = cb[2 * i], r3_ = cb[2 * i + 1];
        const double lp = lam[2 * i], lq = lam[2 * i + 1];
        k11 += 2 * (gs[i] * lp - (bs[i] + b[i]) * lq);
        r1 += 2 * v[i] * (gs[i] * lp - (bs[i] + b[i]) * lq);
        for (int a = adj0[i]; a < adj0[i + 1]; ++a) {
          const int k = adjl[a] >> 1, s = adjl[a] & 1;
          const double *H = &H3[6 * k], *g = &G[12 * k], *r = &r3[3 * k];
          if (!s) {
            k00 += H[0];
            k10 += H[1];
            k11 += H[3];
            k20 += g[0];
            k30 += g[3];
            k21 += g[1];
            k31 += g[4];
            r0 += r[0];
            r1 += r[1];
          } else {
            k00 += H[0];
            k10 -= H[2];
            k11 += H[5];
            k20 -= g[6];
            k30 -= g[9];
            k21 += g[8];
            k31 += g[11];
            r0 -= r[0];
            r1 += r[2];
          }
        }
        if (!cr.empty()) {
          k11 += vK[i];
          r1 += vR[i];
          if (fixv[i] == 2) {
            k00 += nH[3 * i];
            k10 += nH[3 * i + 1];
            k11 += nH[3 * i + 2];
            k20 += 1;
            k31 += 1;
            r0 += lam[2 * i] + nR[2 * i] - nlam[i];
            r1 += lam[2 * i + 1] + nR[2 * i + 1];
          }
        }
        if (fixv[i] == 0) {
          const double a = v[i] - vlo[i], e = vhi[i] - v[i];
          k11 += zvl[i] / a + zvu[i] / e;
          r1 += -mu / a + mu / e;
        } else if (fixv[i] == 1) {
          k11 += 1e12;
        }
        if (hasb[i]) {
          const double a = b[i] - blo[i], e = bhi[i] - b[i], Sg = zbl[i] / a + zbu[i] / e, v2 = v[i] * v[i],
                       rb = -lq * v2 - mu / a + mu / e, q = 2 * v[i] * lq;
          k11 -= q * q / Sg;
          k31 -= v2 * q / Sg;
          d3 += v2 * v2 / Sg;
          r1 += q * rb / Sg;
          r3_ += v2 * rb / Sg;
        }
        for (int s = 0; s < 2; ++s) {
          double D = 0, E = 0;
          const double l = lam[2 * i + s];
          for (int j = sbeg[2 * i + s]; j < sbeg[2 * i + s + 1]; ++j) {
            D += iS[j];
            E += (sgn[j] * rD[j] - l) * iS[j];
          }
          (s ? d3 : d2) += D;
          (s ? r3_ : r2) += E;
        }
        if (i == ref) {
          k00 = 1;
          k10 = k20 = k30 = 0;
          r0 = 0;
        }
        if (fixv[i] == 1) r1 = 0;
        const double T[16] = {k00, k10, k20, k30, k10, k11, k21, k31, k20, k21, -d2, 0, k30, k31, 0, -d3};
        std::copy(T, T + 16, K);
        R[0] = -r0;
        R[1] = -r1;
        R[2] = -r2;
        R[3] = -r3_;
        dual = std::max({dual, std::fabs(r0), std::fabs(r1)});
      }
      acc[me].a[0] = dual;
    });
  }
  // true dual residual (without the condensation), largest entry
  double dual_residual() {
    vector<double>& g = res_g;
    g.assign(2 * nb, 0.0);
    if (!node.empty()) {
      etaP.assign(nl, 0.0);
      etaQ.assign(nl, 0.0);
      for (auto& d : node)
        if (d.gen < 0) {
          etaP[d.br] = lam[2 * d.tile];
          etaQ[d.br] = lam[2 * d.tile + 1];
        }
    }
    if (!cr.empty()) cb0.assign(2 * cr.size(), 0.0);
    par(nl, [&](int me, int k0, int k1) {
      double mx = 0;
      for (int k = k0; k < k1; ++k) {
        const int i = bi[k], j = bj[k];
        const double *f = &F[4 * k], *gg = &G[12 * k];
        double nu[4] = {lam[2 * i], lam[2 * i + 1], lam[2 * j], lam[2 * j + 1]}, zv[2] = {0, 0};
        if (!node.empty()) {
          nu[0] -= etaP[k];
          nu[1] -= etaQ[k];
        }
        for (int d = 0; d < 2; ++d) {
          const double *fd = f + 2 * d, ak = Abs(fd[0], fd[1], 0.5 * ra[k]).k, y = ry[2 * k + d];
          nu[2 * d] += y * fd[0] * ak;
          nu[2 * d + 1] += y * fd[1] * ak;
          if (line[k]) zv[d] -= y * ra[k];
          if (!cr.empty())
            for (int q = cbeg[k]; q < cbeg[k + 1]; ++q)
              if (cr[q].side == d) {
                double u[7];
                row_value(cr[q], f, v[d ? j : i], shift(cr[q], rnode[q], th, v), u);
                cb0[2 * q] = u[3] * cr[q].m[0];
                cb0[2 * q + 1] = u[3] * cr[q].m[1];
                nu[2 * d] += cy[q] * u[0];
                nu[2 * d + 1] += cy[q] * u[1];
                if (line[k]) zv[d] -= cy[q] * cr[q].R;
              }
        }
        for (int c = 0; c < 3; ++c)
          H3g[3 * k + c] = nu[0] * gg[c] + nu[1] * gg[3 + c] + nu[2] * gg[6 + c] + nu[3] * gg[9 + c];
        H3g[3 * k + 1] += zv[0];
        H3g[3 * k + 2] += zv[1];
        const double yy = ry[2 * k] + ry[2 * k + 1];
        for (int n = 0; n < NS; ++n)
          mx = std::max(mx, std::fabs(sc[n] - yy - zsl[NS * k + n] + zsu[NS * k + n]) / std::max(1.0, sc[n] / 100));
      }
      acc[me].a[0] = mx;
    });
    double mx = top(0);
    if (!cr.empty()) {
      vR.assign(nb, 0.0);
      nR.assign(2 * (size_t)nb, 0.0);
      for (size_t q = nr; q < cr.size(); ++q) {
        const Row& R = cr[q];
        vR[R.bus] += R.sg * cy[q];
        cb0[2 * q] = R.sg * R.m[0];
        cb0[2 * q + 1] = R.sg * R.m[1];
      }
      for (size_t q = 0; q < cr.size(); ++q) {
        if (rnode[q] >= 0) {
          nR[2 * rnode[q]] += cb0[2 * q] * cy[q];
          nR[2 * rnode[q] + 1] += cb0[2 * q + 1] * cy[q];
        }
        for (int n = 0; n < 3; ++n)
          mx = std::max(mx, std::fabs(cc[3 * q + n] - cy[q] - czl[3 * q + n] + czu[3 * q + n]) /
                                std::max(1.0, cc[3 * q + n] / 100));
      }
      for (auto& d : node) {
        nR[2 * d.tile] += lam[2 * d.tile] - (d.gen >= 0 ? lam[2 * d.bus] : 0);
        nR[2 * d.tile + 1] += lam[2 * d.tile + 1];
      }
    }
    par(nb, [&](int me, int i0, int i1) {
      double mm = 0;
      for (int i = i0; i < i1; ++i) {
        double a = lint[i],
               c = linv[i] + 2 * v[i] * (gs[i] * lam[2 * i] - (bs[i] + b[i]) * lam[2 * i + 1]) - zvl[i] + zvu[i];
        if (!cr.empty()) {
          c += vR[i];
          if (fixv[i] == 2) {
            a = nR[2 * i];
            c = nR[2 * i + 1];
          }
        }
        for (int q = adj0[i]; q < adj0[i + 1]; ++q) {
          const int k = adjl[q] >> 1, s = adjl[q] & 1;
          a += s ? -H3g[3 * k] : H3g[3 * k];
          c += H3g[3 * k + 1 + s];
        }
        res_g[2 * i] = a;
        res_g[2 * i + 1] = c;
        if (i == ref) a = 0;
        if (fixv[i] == 1) c = 0;
        mm = std::max({mm, std::fabs(a), std::fabs(c)});
        for (int j = sbeg[2 * i]; j < sbeg[2 * i + 2]; ++j)
          mm = std::max(mm, std::fabs(price(j) - sgn[j] * lam[srow[j]] - zl[j] + zu[j]) / std::max(1.0, m[j] / 100));
        if (hasb[i]) mm = std::max(mm, std::fabs(-lam[2 * i + 1] * v[i] * v[i] - zbl[i] + zbu[i]));
      }
      acc[me].a[0] = mm;
    });
    mx = std::max(mx, top(0));
    if (cm) {
      slopes();
      double q = 0;
      for (int i = 0; i < nb; ++i) q += aD[i] * lam[2 * i];
      mx = std::max(mx, std::fabs(q) / std::max(1.0, asum));
    }
    return mx;
  }
  double asum = 0;
  void slopes() {
    aD.assign(nb, 0.0);
    asum = 0;
    for (auto& u : unit) {
      const double x = u.p0 + u.alpha * D;
      if (x > u.lo && x < u.hi) {
        aD[u.bus] += u.alpha;
        asum += u.alpha;
      }
    }
  }
  vector<double> res_g, H3g, pD, xt, etaP, etaQ, vK, vR, cb0;
  void kmul(const double* x, const double* bb, double* r) {  // r = bb - K x
    if ((int)kadj0.size() != nb + 1) {
      kadj0.assign(nb + 1, 0);
      for (int e = 0; e < ne; ++e) {
        ++kadj0[eL[e] + 1];
        ++kadj0[eH[e] + 1];
      }
      for (int i = 0; i < nb; ++i) kadj0[i + 1] += kadj0[i];
      kadj.resize(2 * ne);
      vector<int> f(kadj0.begin(), kadj0.end() - 1);
      for (int e = 0; e < ne; ++e) {
        kadj[f[eL[e]]++] = 2 * e;
        kadj[f[eH[e]]++] = 2 * e + 1;
      }
    }
    par(nb, [&](int, int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        const double* K = Kd.p + 16 * (size_t)i;
        double y[4] = {bb[4 * i], bb[4 * i + 1], bb[4 * i + 2], bb[4 * i + 3]};
        for (int c = 0; c < 4; ++c)
          for (int q = 0; q < 4; ++q) y[q] -= K[q + 4 * c] * x[4 * i + c];
        for (int a = kadj0[i]; a < kadj0[i + 1]; ++a) {
          const int e = kadj[a] >> 1;
          const double* E = Ke.p + 16 * (size_t)e;
          if (kadj[a] & 1) {
            const double* z = x + 4 * (size_t)eL[e];
            for (int c = 0; c < 4; ++c)
              for (int q = 0; q < 4; ++q) y[q] -= E[q + 4 * c] * z[c];
          } else {
            const double* z = x + 4 * (size_t)eH[e];
            for (int c = 0; c < 4; ++c)
              for (int q = 0; q < 4; ++q) y[q] -= E[c + 4 * q] * z[c];
          }
        }
        for (int q = 0; q < 4; ++q) r[4 * i + q] = y[q];
      }
    });
  }
  vector<int> kadj0, kadj, eL, eH;
  void solve_system() {
    dD = 0;
    if (cm && asum > 0) {
      x2.assign(4 * (size_t)nb, 0.0);
      for (int i = 0; i < nb; ++i) x2[4 * i + 2] = aD[i];
      ls.solve(x2.data());
      double d = 0;
      for (int i = 0; i < nb; ++i) d += aD[i] * x2[4 * i + 2];
      solve_one();
      double e = 0;
      for (int i = 0; i < nb; ++i) e += aD[i] * (lam[2 * i] + sol[4 * i + 2]);
      if (d < -1e-14 * asum * asum) {
        dD = -e / d;
        for (size_t i = 0; i < 4 * (size_t)nb; ++i) sol[i] += dD * x2[i];
      }
      return;
    }
    solve_one();
  }
  void solve_one() {
    const auto t0 = Clock::now();
    const size_t n = 4 * (size_t)nb;
    std::copy(rhs.p, rhs.p + n, sol.p);
    ls.solve(sol.p);
    double last = 1e300;
    for (int q = 0; q < 6; ++q) {
      kmul(sol.p, rhs.p, res.p);
      double rn = 0;
      for (size_t i = 0; i < n; ++i) rn = std::max(rn, std::fabs(res[i]) * ((i & 3) < 2 ? 1e-3 : 1));
      relres = rn;
      if (rn < 1e-10 || rn > 0.5 * last) break;
      last = rn;
      ls.solve(res.p);
      for (size_t i = 0; i < n; ++i) sol[i] += res[i];
    }
    tsol += since(t0);
  }
  double relres = 0;
  void row_dir(int q, double dy) {
    dcy[q] = dy;
    dcs[q] = mu / cy[q] - cs[q] - cs[q] / cy[q] * dy;
    for (int n = 0; n < 3; ++n) {
      const int z = 3 * q + n;
      const double x = cg[z], uu = cwd[z] - x, Sg = czl[z] / x + (n == 2 ? 0 : czu[z] / uu),
                   rd = cc[z] - cy[q] - mu / x + (n == 2 ? 0 : mu / uu);
      dcg[z] = (dy - rd) / Sg;
      dczl[z] = mu / x - czl[z] - czl[z] / x * dcg[z];
      dczu[z] = n == 2 ? 0 : mu / uu - czu[z] + czu[z] / uu * dcg[z];
    }
  }
  // all directions from (dth, dv, dlam)
  void expand() {
    par(nb, [&](int, int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        const double* x = sol.p + 4 * (size_t)i;
        dth[i] = i == ref ? 0 : x[0];
        dv[i] = fixv[i] == 1 ? 0 : x[1];
        dlam[2 * i] = x[2];
        dlam[2 * i + 1] = x[3];
        if (fixv[i] == 0) {
          const double a = v[i] - vlo[i], e = vhi[i] - v[i];
          dzvl[i] = mu / a - zvl[i] - zvl[i] / a * dv[i];
          dzvu[i] = mu / e - zvu[i] + zvu[i] / e * dv[i];
        }
        if (hasb[i]) {
          const double a = b[i] - blo[i], e = bhi[i] - b[i], Sg = zbl[i] / a + zbu[i] / e, v2 = v[i] * v[i],
                       lq = lam[2 * i + 1], rb = -lq * v2 - mu / a + mu / e;
          db[i] = (-rb + v2 * x[3] + 2 * v[i] * lq * dv[i]) / Sg;
          dzbl[i] = mu / a - zbl[i] - zbl[i] / a * db[i];
          dzbu[i] = mu / e - zbu[i] + zbu[i] / e * db[i];
        }
      }
    });
    par((int)t.size(), [&](int, int a, int e) {
      const double *Y = lam.data(), *DY = dlam.data(), *G_ = sgn.data(), *L = zl.data(), *U = zu.data(),
                   *A_ = i0.data(), *B_ = i1.data(), *S_ = iS.data(), *R_ = rD.data(), mu_ = mu;
      double *X = dt.data(), *DL = dzl.data(), *DU = dzu.data();
      const int* r_ = srow.data();
#pragma omp simd
      for (int j = a; j < e; ++j) {
        const double d = (G_[j] * (Y[r_[j]] + DY[r_[j]]) - R_[j]) * S_[j];
        X[j] = d;
        DL[j] = mu_ * A_[j] - L[j] - L[j] * A_[j] * d;
        DU[j] = mu_ * B_[j] - U[j] + U[j] * B_[j] * d;
      }
    });
    for (size_t q = nr; q < cr.size(); ++q) {
      const int nd = rnode[q];
      row_dir((int)q, cW[q] * (crow[3 * q] * dv[cr[q].bus] +
                               (nd < 0 ? 0 : cb0[2 * q] * dth[nd] + cb0[2 * q + 1] * dv[nd]) + crho[q]));
    }
    par(nl, [&](int, int k0, int k1) {
      for (int k = k0; k < k1; ++k) {
        const int i = bi[k], j = bj[k];
        const double d[3] = {dth[i] - dth[j], dv[i], dv[j]}, *f = &F[4 * k], *g = &G[12 * k];
        double e[2];
        for (int s = 0; s < 2; ++s) {
          const double *gp = g + 6 * s, *gq = gp + 3, *fd = f + 2 * s, ak = Abs(fd[0], fd[1], 0.5 * ra[k]).k;
          const double dP = gp[0] * d[0] + gp[1] * d[1] + gp[2] * d[2], dQ = gq[0] * d[0] + gq[1] * d[1] + gq[2] * d[2];
          e[s] = (fd[0] * dP + fd[1] * dQ) * ak - (line[k] ? ra[k] * d[1 + s] : 0) + rho[2 * k + s];
          if (!cr.empty())
            for (int q = cbeg[k]; q < cbeg[k + 1]; ++q)
              if (cr[q].side == s) {
                const double* c_ = &crow[3 * q];
                const int nd = rnode[q];
                const double dy = cW[q] * (c_[0] * d[0] + c_[1] * d[1] + c_[2] * d[2] +
                                           (nd < 0 ? 0 : cb0[2 * q] * dth[nd] + cb0[2 * q + 1] * dv[nd]) + crho[q]);
                row_dir(q, dy);
              }
        }
        const double y0 = Wt[3 * k] * e[0] + Wt[3 * k + 1] * e[1], y1 = Wt[3 * k + 1] * e[0] + Wt[3 * k + 2] * e[1];
        dry[2 * k] = y0;
        dry[2 * k + 1] = y1;
        for (int s = 0; s < 2; ++s) {
          const int z = 2 * k + s;
          drs[z] = mu / ry[z] - rs[z] - rs[z] / ry[z] * dry[z];
        }
        const double yy = ry[2 * k] + ry[2 * k + 1];
        for (int n = 0; n < NS; ++n) {
          const int z = NS * k + n;
          const double x = sg[z], u = sw[n] - x;
          const bool last = n == NS - 1;
          const double Sg = zsl[z] / x + (last ? 0 : zsu[z] / u), rd = sc[n] - yy - mu / x + (last ? 0 : mu / u);
          dsg[z] = (y0 + y1 - rd) / Sg;
          dzsl[z] = mu / x - zsl[z] - zsl[z] / x * dsg[z];
          dzsu[z] = last ? 0 : mu / u - zsu[z] + zsu[z] / u * dsg[z];
        }
      }
    });
  }
  template <class Fn>
  void pairs_all(Fn f) {  // f(accumulators, x, dx, z, dz), all but the priced variables
    par(nb, [&](int me, int a, int e) {
      Acc A = acc[me];
      for (int i = a; i < e; ++i) {
        if (fixv[i] == 0) {
          f(A.a, v[i] - vlo[i], dv[i], zvl[i], dzvl[i]);
          f(A.a, vhi[i] - v[i], -dv[i], zvu[i], dzvu[i]);
        }
        if (hasb[i]) {
          f(A.a, b[i] - blo[i], db[i], zbl[i], dzbl[i]);
          f(A.a, bhi[i] - b[i], -db[i], zbu[i], dzbu[i]);
        }
      }
      acc[me] = A;
    });
    par(nl, [&](int me, int a, int e) {
      Acc A = acc[me];
      for (int k = a; k < e; ++k) {
        for (int s = 0; s < 2; ++s) f(A.a, rs[2 * k + s], drs[2 * k + s], ry[2 * k + s], dry[2 * k + s]);
        for (int n = 0; n < NS; ++n) {
          const int z = NS * k + n;
          f(A.a, sg[z], dsg[z], zsl[z], dzsl[z]);
          if (n < NS - 1) f(A.a, sw[n] - sg[z], -dsg[z], zsu[z], dzsu[z]);
        }
        if (!cr.empty())
          for (int q = cbeg[k]; q < cbeg[k + 1]; ++q) {
            f(A.a, cs[q], dcs[q], cy[q], dcy[q]);
            for (int n = 0; n < 3; ++n) {
              const int z = 3 * q + n;
              f(A.a, cg[z], dcg[z], czl[z], dczl[z]);
              if (n < 2) f(A.a, cwd[z] - cg[z], -dcg[z], czu[z], dczu[z]);
            }
          }
      }
      acc[me] = A;
    });
    for (int q = nr; q < (int)cr.size(); ++q) {
      f(acc[0].a, cs[q], dcs[q], cy[q], dcy[q]);
      for (int n = 0; n < 3; ++n) {
        const int z = 3 * q + n;
        f(acc[0].a, cg[z], dcg[z], czl[z], dczl[z]);
        if (n < 2) f(acc[0].a, cwd[z] - cg[z], -dcg[z], czu[z], dczu[z]);
      }
    }
  }
  void max_step(double tau, double& ap, double& ad) {
    for (auto& a : acc) a.a[0] = a.a[1] = 1;
    pairs_all([&](double* a, double x, double dx, double z, double dz) {
      if (dx < 0 && -tau * x > a[0] * dx) a[0] = -tau * x / dx;
      if (dz < 0 && -tau * z > a[1] * dz) a[1] = -tau * z / dz;
    });
    par((int)t.size(), [&](int me, int a, int e) {
      const double *X = dt.data(), *L = zl.data(), *U = zu.data(), *DL = dzl.data(), *DU = dzu.data(), *A_ = i0.data(),
                   *B_ = i1.data();
      double p = 0, d = 0;
#pragma omp simd reduction(max : p, d)
      for (int j = a; j < e; ++j) {
        const double p0 = -X[j] * A_[j], p1 = X[j] * B_[j], d0 = -DL[j] / L[j], d1 = B_[j] > 0 ? -DU[j] / U[j] : 0.0,
                     pm = p0 > p1 ? p0 : p1, dm = d0 > d1 ? d0 : d1;
        p = p > pm ? p : pm;
        d = d > dm ? d : dm;
      }
      if (p * acc[me].a[0] > tau) acc[me].a[0] = tau / p;
      if (d * acc[me].a[1] > tau) acc[me].a[1] = tau / d;
    });
    ap = ad = 1;
    for (auto& a : acc) {
      ap = std::min(ap, a.a[0]);
      ad = std::min(ad, a.a[1]);
    }
  }
  // snapshot of an iterate, for warm starts
  struct Iterate {
    double mu = 0;
    vector<double> x[20];
  };
  vector<vector<double>*> all() {
    return {&th, &v, &b, &lam, &zvl, &zvu, &zbl, &zbu, &t, &zl, &zu, &rs, &ry, &sg, &zsl, &zsu};
  }
  Iterate keep() {
    Iterate s;
    s.mu = mu;
    auto a = all();
    for (size_t q = 0; q < a.size(); ++q) s.x[q] = *a[q];
    return s;
  }
  void restore(const Iterate& s) {
    mu = s.mu;
    auto a = all();
    for (size_t q = 0; q < a.size(); ++q) *a[q] = s.x[q];
  }
  vector<Iterate> trail;
  double keep_from = 0, keep_to = 0;  // iterates kept when mu passes this range

  int solve() {
    int r = 0;
    ls.pool.region(nt(), [&] { r = run(); });
    return r;
  }
  int run() {
    const auto t0 = Clock::now();
    const size_t ns = t.size(), nc = cr.size();
    dth.resize(nb);
    dv.resize(nb);
    db.assign(nb, 0.0);
    dlam.resize(2 * nb);
    for (auto* x : {&dzvl, &dzvu, &dzbl, &dzbu}) x->assign(nb, 0.0);
    dt.resize(ns);
    dzl.resize(ns);
    dzu.resize(ns);
    drs.resize(2 * nl);
    dry.resize(2 * nl);
    for (auto* x : {&dsg, &dzsl, &dzsu}) x->resize(NS * nl);
    dcs.resize(nc);
    dcy.resize(nc);
    for (auto* x : {&dcg, &dczl, &dczu}) x->resize(3 * nc);
    F.resize(4 * nl);
    G.resize(12 * nl);
    F1.resize(4 * nl);
    G1.resize(12 * nl);
    cb.resize(2 * nb);
    cb1.resize(2 * nb);
    rh.resize(2 * nl);
    rh1.resize(2 * nl);
    ch.resize(nc);
    ch1.resize(nc);
    th1.resize(nb);
    v1.resize(nb);
    b1.resize(nb);
    t1.resize(ns);
    rs1.resize(2 * nl);
    sg1.resize(NS * nl);
    cs1.resize(nc);
    cg1.resize(3 * nc);
    H3g.resize(3 * nl);
    Dv = D;
    double th0 = residuals(th, v, b, t, rs, sg, cs, cg, F, G, cb, rh, ch), pr = pr_;
    vector<std::pair<double, double>> filt;
    const double thmax = 1e4 * std::max(1.0, th0), thmin = 1e-4 * std::max(1.0, th0);
    int it = 0, fails = 0, small = 0;
    status = 1;
    nfact = 0;
    lastdw = 0;
    size_t ncomp = 0;
    for (size_t j = 0; j < ns; ++j) ncomp += w[j] < 1e20 ? 2 : 1;
    for (int i = 0; i < nb; ++i) ncomp += (fixv[i] ? 0 : 2) + (hasb[i] ? 2 : 0);
    ncomp += (size_t)nl * (2 + 2 * NS - 1) + 6 * nc;
    for (;; ++it) {
      double cmax = 0, cmin = 1e300, csum = 0;
      for (auto& a : acc) {
        a.a[0] = 0;
        a.a[1] = 1e300;
        a.a[2] = 0;
      }
      pairs_all([&](double* a, double x, double, double z, double) {
        const double c = x * z;
        if (c > a[0]) a[0] = c;
        if (c < a[1]) a[1] = c;
        a[2] += c;
      });
      par((int)ns, [&](int me, int a, int e) {
        const double *T = t.data(), *W_ = w.data(), *L = zl.data(), *U = zu.data();
        double hi = acc[me].a[0], lo = acc[me].a[1], su = 0;
#pragma omp simd reduction(max : hi) reduction(min : lo) reduction(+ : su)
        for (int j = a; j < e; ++j) {
          const double c = T[j] * L[j], c1 = W_[j] < 1e20 ? (W_[j] - T[j]) * U[j] : c, x = c > c1 ? c : c1,
                       n = c < c1 ? c : c1;
          hi = hi > x ? hi : x;
          lo = lo < n ? lo : n;
          su += W_[j] < 1e20 ? c + c1 : c;
        }
        acc[me].a[0] = hi;
        acc[me].a[1] = lo;
        acc[me].a[2] += su;
      });
      for (auto& a : acc) {
        cmax = std::max(cmax, a.a[0]);
        cmin = std::min(cmin, a.a[1]);
        csum += a.a[2];
      }
      const double du = dual_residual() / 100;
      if (it == 0) barrier(th, v, b, t, rs, sg, cs, cg, nullptr);  // later: known from the line search
      obj = bobj;
      const double lsum = blog;
      const double fo = std::max(std::fabs(obj + fconst), 1.0);
      if (!std::isfinite(du + obj + th0)) {
        status = 3;
        break;
      }
      const double rprice = 1e3 * N.base * th0 * fs;  // scaled dollars, at the price of the first block
      if (o.done > 0 && obj + fconst + rprice < o.done * fs && pr * N.base < go::PB[0]) {
        status = 0;
        break;
      }
      if ((pr <= o.tol || (o.priced && rprice <= std::max(o.gap * fo, o.agap))) && du <= o.told &&
          csum <= std::max(o.gap * fo, o.agap)) {
        status = 0;
        break;
      }
      if (it >= o.max_iter || Clock::now() > o.until) break;
      const double mumin = std::max(o.mumin * 1e-3, 0.3 * std::max(o.gap * fo, o.agap) / ncomp);
      const double mu_old = mu;
      for (int red = 0; mu > mumin && red < o.once; ++red) {
        const double e = std::max(std::max(o.priced ? std::min(pr, 3 * rprice / ncomp) : pr, du),
                                  std::max(cmax - mu, mu - cmin) / 10);
        if (e > o.keps * mu) break;
        mu = std::max(mumin, std::min(o.kmu * mu, std::pow(mu, o.thmu)));
      }
      if (mu < mu_old) {
        if (mu_old <= keep_from && mu_old >= keep_to) {
          const double m_ = mu;
          mu = mu_old;
          trail.push_back(keep());
          mu = m_;
        }
        filt.clear();
      }
      if (o.verbose > 1)
        std::printf("%3d f=%.8e pr=%.1e du=%.1e mu=%.1e c=[%.0e,%.0e]", it, obj / fs, pr, du, mu, cmin, cmax);
      double dw = std::max(o.dwmin, lastdw > 1e-3 ? lastdw / 3 : 0);
      bool ok = false;
      prepare_segments();
      for (int tr = 0; tr < 40; ++tr) {
        assemble(dw);
        const auto tf = Clock::now();
        ls.factor(Kd.p, Ke.p, 1e-10);
        ++nfact;
        tfac += since(tf);
        if (ls.neg <= 2 * nb) {
          ok = true;
          break;
        }
        dw = dw == 0 ? (lastdw == 0 ? 1e-2 : std::max(1e-6, lastdw / 3)) : dw * (lastdw == 0 ? 30 : 8);
      }
      if (!ok) {
        status = 4;
        break;
      }
      lastdw = dw;
      solve_system();
      expand();
      const double tau = std::max(o.tau, 1 - mu);
      double ap, ad;
      max_step(tau, ap, ad);
      {
        double q = 0;
        for (int k = 0; k < nl; ++k) q = std::max(q, std::fabs(dth[bi[k]] - dth[bj[k]]));
        if (q > o.dth) ap = std::min(ap, o.dth / q);
      }
      const double ph0 = obj - mu * lsum;
      double dphi = 0;
      for (auto& a : acc) a.a[3] = 0;
      pairs_all([&](double* a, double x, double dx, double, double) { a[3] -= mu * dx / x; });
      par((int)ns, [&](int me, int a, int e) {
        const double *X = dt.data(), *M = m.data(), *A_ = i0.data(), *B_ = i1.data(), mu_ = mu;
        double q = 0;
#pragma omp simd reduction(+ : q)
        for (int j = a; j < e; ++j) q += X[j] * (M[j] - mu_ * (A_[j] - B_[j]));
        if (!gext.empty())
          for (int j = a; j < e; ++j)
            if (sgen[j] >= 0 && !(srow[j] & 1)) q += gext[sgen[j]] * X[j];
        acc[me].a[3] += q;
      });
      dphi = sum(3);
      for (int k = 0; k < nl; ++k)
        for (int n = 0; n < NS; ++n) dphi += sc[n] * dsg[NS * k + n];
      for (size_t q = 0; q < 3 * nc; ++q) dphi += cc[q] * dcg[q];
      for (int i = 0; i < nb; ++i) dphi += linv[i] * dv[i] + lint[i] * dth[i];
      double a = ap, tn = 0, ph = 0;
      bool acc_ = false, ft = false;
      int nls = 0;
      for (; nls < 25; ++nls, a *= 0.5) {
        auto mv = [&](vector<double>& y, const vector<double>& x, const vector<double>& d) {
          par((int)x.size(), [&](int, int p, int e) {
            for (int i = p; i < e; ++i) y[i] = x[i] + a * d[i];
          });
        };
        mv(th1, th, dth);
        mv(v1, v, dv);
        mv(b1, b, db);
        mv(t1, t, dt);
        mv(rs1, rs, drs);
        mv(sg1, sg, dsg);
        mv(cs1, cs, dcs);
        mv(cg1, cg, dcg);
        Dv = D + a * dD;
        tn = residuals(th1, v1, b1, t1, rs1, sg1, cs1, cg1, F1, G1, cb1, rh1, ch1);
        ph = barrier(th1, v1, b1, t1, rs1, sg1, cs1, cg1, nullptr);
        if (!std::isfinite(tn + ph) || tn > thmax) continue;
        bool dom = false;
        for (auto& f : filt)
          if (tn >= f.first && ph >= f.second) {
            dom = true;
            break;
          }
        if (dom) continue;
        const double sl = 1e-13 * std::fabs(ph0);
        ft = th0 <= thmin && dphi < 0 && a * std::pow(-dphi, 2.3) > std::pow(th0, 1.1);
        if (ft ? ph - ph0 - sl <= 1e-8 * a * dphi : (tn <= (1 - 1e-5) * th0 || ph - ph0 - sl <= -1e-8 * th0)) {
          acc_ = true;
          break;
        }
        if (th0 < 1e-9 * nb && nls > 3) {
          acc_ = true;
          break;
        }
      }
      if (o.verbose > 1)
        std::printf(" dw=%.0e rr=%.0e ap=%.1e ad=%.1e a=%.1e ls=%d%s\n", dw, relres, ap, ad, a, nls,
                    acc_ ? (ft ? "f" : "h") : "FAIL");
      if (!acc_) {
        if (++fails > 5) {
          status = 5;
          break;
        }
        filt.clear();
      } else if (!ft)
        filt.push_back({(1 - 1e-5) * th0, ph0 - 1e-8 * th0});
      small = a < 1e-3 ? small + 1 : 0;
      th.swap(th1);
      v.swap(v1);
      b.swap(b1);
      t.swap(t1);
      rs.swap(rs1);
      sg.swap(sg1);
      cs.swap(cs1);
      cg.swap(cg1);
      D = Dv;
      F.swap(F1);
      G.swap(G1);
      cb.swap(cb1);
      rh.swap(rh1);
      ch.swap(ch1);
      th0 = tn;
      pr = pr_;
      auto mvi = [&](vector<double>& x, const vector<double>& d, double s) {
        par((int)x.size(), [&](int, int p, int e) {
          for (int i = p; i < e; ++i) x[i] += s * d[i];
        });
      };
      mvi(lam, dlam, a);
      for (auto [x, d] : {std::pair{&zvl, &dzvl},
                          {&zvu, &dzvu},
                          {&zbl, &dzbl},
                          {&zbu, &dzbu},
                          {&zl, &dzl},
                          {&zu, &dzu},
                          {&ry, &dry},
                          {&zsl, &dzsl},
                          {&zsu, &dzsu},
                          {&cy, &dcy},
                          {&czl, &dczl},
                          {&czu, &dczu}})
        mvi(*x, *d, ad);
      // keep every product within a factor of mu
      const double kp = mu < 1e-4 ? o.kp : 1e3;
      auto cl = [&](double& z, double x) {
        const double q = mu / x;
        z = std::min(std::max(z, q / kp), q * kp);
      };
      par((int)ns, [&](int, int p, int e) {
        const double *T = t.data(), *W_ = w.data(), a_ = mu / kp, b_ = mu * kp;
        double *L = zl.data(), *U = zu.data();
#pragma omp simd
        for (int j = p; j < e; ++j) {
          const double q = 1 / T[j], u = W_[j] < 1e20 ? 1 / (W_[j] - T[j]) : 0.0, lo = q * a_, hi = q * b_,
                       lo1 = u * a_, hi1 = u * b_;
          double z = L[j] > lo ? L[j] : lo;
          L[j] = z < hi ? z : hi;
          z = U[j] > lo1 ? U[j] : lo1;
          U[j] = z < hi1 ? z : hi1;
        }
      });
      for (int i = 0; i < nb; ++i) {
        if (fixv[i] == 0) {
          cl(zvl[i], v[i] - vlo[i]);
          cl(zvu[i], vhi[i] - v[i]);
        }
        if (hasb[i]) {
          cl(zbl[i], b[i] - blo[i]);
          cl(zbu[i], bhi[i] - b[i]);
        }
      }
      for (int k = 0; k < nl; ++k) {
        for (int s = 0; s < 2; ++s) cl(ry[2 * k + s], rs[2 * k + s]);
        for (int n = 0; n < NS; ++n) {
          const int z = NS * k + n;
          cl(zsl[z], sg[z]);
          if (n < NS - 1) cl(zsu[z], sw[n] - sg[z]);
        }
      }
      for (size_t q = 0; q < nc; ++q) {
        cl(cy[q], cs[q]);
        for (int n = 0; n < 3; ++n) {
          const size_t z = 3 * q + n;
          cl(czl[z], cg[z]);
          if (n < 2) cl(czu[z], cwd[z] - cg[z]);
        }
      }
      if (small > 8) {
        status = 6;
        break;
      }
    }
    if (o.verbose > 1) std::printf("\n");
    iters = it;
    tall += since(t0);
    return status;
  }
  // the grid state in the numbering of the net
  Point point() const {
    Point x;
    x.th.resize(N.nb);
    x.v.resize(N.nb);
    x.b.resize(N.nb);
    x.p.assign(N.gen.size(), 0.0);
    x.q.assign(N.gen.size(), 0.0);
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      if (q >= N.nb) continue;
      x.th[q] = th[i];
      x.v[q] = v[i];
      x.b[q] = b[i];
    }
    for (size_t g = 0; g < N.gen.size(); ++g)
      if (N.gen[g].on) {
        x.p[g] = N.gen[g].pl;
        x.q[g] = N.gen[g].ql;
      }
    for (size_t j = 0; j < t.size(); ++j)
      if (sgen[j] >= 0) (srow[j] & 1 ? x.q : x.p)[sgen[j]] += t[j];
    return x;
  }
};
}  // namespace scopf
