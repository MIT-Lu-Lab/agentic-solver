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

// Interior-point method for the grid of one period with all its soft limits:
// max  value of consumption - cost of generation - penalties (bus imbalance, branch overload, reserve shortage,
//      outages)
// for a given on/off status of the devices. It keeps the Newton system of the solver in ../../acopf: one 4x4 tile
// (th, v, lamP, lamQ) per bus on the graph of the grid. Everything else is eliminated on its own row:
//   segments   pieces of piecewise linear costs, bounded variables on one balance row
//   items      devices whose variables are linked (reserves, reactive cones, proximal terms): a small dense system each
//   controls   transformer ratio or phase shift, one variable per branch
//   overloads  priced segments shared by both ends of a branch
// What is left are few dense columns, handled as a border: prices of the reserve zones, the largest output of each
// zone, prices of post-outage flows (linear in all injections), and the weights of the outages that compete for the
// worst one.
#pragma once
#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include "kkt.hpp"
#include "data.hpp"
#include "secure.hpp"

namespace uc {
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

// Flow of branch l after an outage (group g): |(p, Q at a side of l)| - lim, where p is linear in the injections and
// the phase shifts: p = c0 + h . injections + sum of phi . shift
struct CtgRow {
  int g, l, side;
  double lim, c0;
  vector<double> h;
  vector<std::pair<int, double>> phi;
};
struct Curve {
  double from = 0;
  int n = 0, base = 0;
  double w[4], c[4];
};  // price of |S| beyond `from`: c[q] over the next w[q]; the plain overload price starts with piece `base`

// What one period asks for. Devices, buses and branches in the numbering of the problem; costs per hour.
struct Spec {
  int t = 0;
  // 0: off, 1: on, 2: relaxed, with status p / pstar up to pstar; 3: relaxed, with a status between 0 and 1 of its own
  vector<signed char> mode;
  vector<double> ucost;  // cost of the status (mode 3)
  vector<double> lo, hi, fix, pstar;
  vector<int> act;  // range of p when on; power of a start-up or shut-down when off; multiple of the reactive range
  vector<int> bp;
  vector<Block> blk;                // pieces of the cost above lo (consumers: minus the value)
  vector<double> pc, pq, pz;        // extra cost pc p + pq / 2 (p - pz)^2; empty if there is none
  vector<double> blo, bhi, pd, qd;  // shunt susceptance of every bus; fixed demand (dc lines)
  vector<Curve> curve;              // empty: the plain overload price
  vector<double> flowcost;          // price of (Pf - Pt) / 2 of every branch; empty if there is none
  vector<double> dccost, tacost;    // price of the flow of the dc lines and of the phase shifts; empty if there is none
  vector<CtgRow> rows;
  vector<int> gk;
  double cmean = 0;  // outage of each group; weight of the mean
  bool reserves = true;
  vector<unsigned char> zone;  // reserve rows to model, one bit each; empty: all
};
struct State {
  bool ok = false;
  double mu = 0;
  vector<double> ld;  // price of an injection by a device: lp without what the outage rows charge
  vector<double> th, v, b, tm, ta, lp, lq, p, q, r[8], pi, M, pdc, qdf, qdt;  // pi: 6 per zone, per hour and p.u.
  vector<double> sur;                                                         // surplus of the reserve rows, 6 per zone
  vector<double> us;       // status of the devices with one of their own
  vector<double> mp, own;  // price that the largest output of the zones puts on a producer
  vector<double> sig;      // marginal cost of (Pf - Pt) / 2 of every branch in the outage part of the curves
  vector<double> gpi;      // weight of each group (per hour and p.u.)
};
struct IpmOpt {
  int verbose = 0, max_iter = 150;
  Clock::time_point until = Clock::time_point::max();
  double gap = 1e-6, tol = 1e-7, told = 1e-3;  // relative gap, primal residual (p.u.), dual residual (scaled)
  // barrier
  double mu0 = 1, kmu = 0.2, thmu = 1.5, tau = 0.99;
  double klow = 1e-6;           // bound multipliers stay above this share of mu / slack
  double push = 1e-2;           // distance of the start from the bounds, relative to the width
  int giveup = 1 << 30;         // iterations after which a run that is still far from feasible ends
  int small = 25;               // tiny steps in a row before giving up
  double grow = 5, room = 0.3;  // a step may raise the primal residual to grow times its value, or to room
  double close = 0.1;  // reserve rows: part of the distance to the bound that stays in the row for the next step
  // start
  double angle = 0.8;  // largest angle difference of a cold start (rad)
  int pre = 40;        // iterations of the dispatch without the grid
  double mupre = 50;   // its barrier parameter
  int always = 0;      // 1: dispatch first also in a warm start
  double cap = 1e300;  // price of a reserve shortage at most
  double mrho = 0.1;   // units below this share of the largest one do not set the largest output of a zone
  // linear algebra
  double reg = 1e-6;  // curvature added to segments and offers
  double regd = 1e-12;
  double tight = 1e12;  // rows with weights this far above the smallest stay as unknowns of their block
  double weak = 0.001;  // border columns that react less than this through the grid are left out of the solves
};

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
struct Abs {  // |S| without its kink at 0: gradient k S, Hessian k I + e S S'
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

// Several right-hand sides at once with the factor of kkt::Solver (one thread). x[(4 node + component) * W + column]
template <int W, class R>
void solve_block_t(const kkt::Solver& s, double* x) {
  static_assert(W % 4 == 0);
  constexpr int V = W / 4;
  auto mul = [](const R* l, const double* a, double* y) {  // y -= L a
    __m256d A[4][V], Y[V];
    for (int c = 0; c < 4; ++c)
      for (int q = 0; q < V; ++q) A[c][q] = _mm256_loadu_pd(a + c * W + 4 * q);
    for (int r = 0; r < 4; ++r) {
      for (int q = 0; q < V; ++q) Y[q] = _mm256_loadu_pd(y + r * W + 4 * q);
      for (int c = 0; c < 4; ++c) {
        const __m256d k = _mm256_set1_pd((double)l[r + 4 * c]);
        for (int q = 0; q < V; ++q) Y[q] = _mm256_fnmadd_pd(k, A[c][q], Y[q]);
      }
      for (int q = 0; q < V; ++q) _mm256_storeu_pd(y + r * W + 4 * q, Y[q]);
    }
  };
  auto mult = [](const R* l, const double* a, double* y) {  // y -= L' a
    __m256d A[4][V], Y[V];
    for (int c = 0; c < 4; ++c)
      for (int q = 0; q < V; ++q) A[c][q] = _mm256_loadu_pd(a + c * W + 4 * q);
    for (int r = 0; r < 4; ++r) {
      for (int q = 0; q < V; ++q) Y[q] = _mm256_loadu_pd(y + r * W + 4 * q);
      for (int c = 0; c < 4; ++c) {
        const __m256d k = _mm256_set1_pd((double)l[c + 4 * r]);
        for (int q = 0; q < V; ++q) Y[q] = _mm256_fnmadd_pd(k, A[c][q], Y[q]);
      }
      for (int q = 0; q < V; ++q) _mm256_storeu_pd(y + r * W + 4 * q, Y[q]);
    }
  };
  for (int n = 0; n < s.ns; ++n) {
    const int c0 = s.sc[n], w = s.sc[n + 1] - c0;
    const R* l = s.template lptr<R>(n);
    for (int k = 1; k < w; ++k)
      for (int p = 0; p < k; ++p, l += 16) mul(l, x + (size_t)(c0 + p) * 4 * W, x + (size_t)(c0 + k) * 4 * W);
    for (int64_t i = s.rp[n]; i < s.rp[n + 1]; ++i)
      for (int p = 0; p < w; ++p, l += 16) mul(l, x + (size_t)(c0 + p) * 4 * W, x + (size_t)s.rows[i] * 4 * W);
  }
  for (int n = s.ns - 1; n >= 0; --n) {
    const int c0 = s.sc[n], w = s.sc[n + 1] - c0;
    const R* l0 = s.template lptr<R>(n);
    const R* lb = l0 + (size_t)w * (w - 1) / 2 * 16;
    for (int k = 0; k < w; ++k) {
      double* a = x + (size_t)(c0 + k) * 4 * W;
      const double* d = s.Dinv.p + (size_t)(c0 + k) * 16;
      double y[4 * W];
      for (int r = 0; r < 4; ++r)
        for (int q = 0; q < W; ++q)
          y[r * W + q] = d[r] * a[q] + d[r + 4] * a[W + q] + d[r + 8] * a[2 * W + q] + d[r + 12] * a[3 * W + q];
      std::memcpy(a, y, sizeof y);
    }
    for (int64_t i = s.rp[n]; i < s.rp[n + 1]; ++i) {
      const double* a = x + (size_t)s.rows[i] * 4 * W;
      for (int p = 0; p < w; ++p, lb += 16) mult(lb, a, x + (size_t)(c0 + p) * 4 * W);
    }
    for (int k = w - 1; k >= 1; --k) {
      const R* lk = l0 + (size_t)k * (k - 1) / 2 * 16;
      for (int q = 0; q < k; ++q) mult(lk + q * 16, x + (size_t)(c0 + k) * 4 * W, x + (size_t)(c0 + q) * 4 * W);
    }
  }
}

struct Opf {
  const Problem& P;
  IpmOpt o;
  const Spec* sp = nullptr;
  double fs = 1;
  // ---- the grid, in the elimination order
  int nb, nl = 0, ne = 0, nn = 0, ref = 0;
  kkt::Solver ls;
  vector<char> onkey;
  vector<int> id, bi, bj, be, eL, eH, adj0, adjl, ctl;
  vector<char> flip;
  vector<double> A[4], C[4], S[4], ra;  // ctl: control of a branch, its index or -1
  vector<char> ctype;
  vector<int> cbr;
  vector<int> pos;  // controls: 1 ratio, 2 phase; their branch
  std::unordered_map<int64_t, int> emap;
  explicit Opf(const Problem& p) : P(p), nb((int)p.bus.size()) {
    double c = 0, w = 0;
    for (size_t j = 0; j < P.dev.size(); ++j)
      if (P.dev[j].pr)
        for (int t = 0; t < P.T; t += std::max(1, P.T / 4)) {
          double left = std::max(P.pmin[P.at(j, t)], 0.7 * P.pmax[P.at(j, t)]);
          for (int k = P.bp[P.at(j, t)]; k < P.bp[P.at(j, t) + 1] && left > 0; ++k) {
            const double x = std::min(left, P.blk[k].w);
            c += std::fabs(P.blk[k].c) * x;
            w += x;
            left -= x;
          }
        }
    fs = 100 / std::min(std::max(w > 0 ? c / w : 2000, 500.0), 2e4);
  }
  static int64_t key(int a, int b) { return (int64_t)std::min(a, b) * ((int64_t)1 << 30) + std::max(a, b); }
  void network(const vector<char>& on) {  // branches in service
    if (on == onkey && nl) return;
    onkey = on;
    vector<int> ea, eb, bedge;
    emap.clear();
    id.clear();
    auto edge = [&](int a, int b) {
      auto [it, isnew] = emap.try_emplace(key(a, b), (int)ea.size());
      if (isnew) {
        ea.push_back(std::min(a, b));
        eb.push_back(std::max(a, b));
      }
      return it->second;
    };
    for (size_t k = 0; k < P.br.size(); ++k)
      if (on[k] && P.br[k].f != P.br[k].t) {
        id.push_back((int)k);
        bedge.push_back(edge(P.br[k].f, P.br[k].t));
      }
    for (auto& h : P.dc) edge(h.f, h.t);
    nl = (int)id.size();
    ne = (int)ea.size();
    ls.dmax = (int64_t)1 << 40;
    ls.analyze(nb, ea, eb, 1);
    vector<int> eo(ne), en(ne);
    vector<int64_t> ep(ne);
    for (int e = 0; e < ne; ++e) eo[e] = e;
    std::sort(eo.begin(), eo.end(), [&](int x, int y) { return ls.epos[x] < ls.epos[y]; });
    for (int e = 0; e < ne; ++e) {
      en[eo[e]] = e;
      ep[e] = ls.epos[eo[e]];
    }
    ls.reindex_edges(ep);
    for (auto& q : emap) q.second = en[q.second];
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
    pos.assign(P.br.size(), -1);
    eL.resize(ne);
    eH.resize(ne);
    for (int e = 0; e < ne; ++e) {
      const int a = ls.iperm[ea[e]], b = ls.iperm[eb[e]];
      eL[en[e]] = std::min(a, b);
      eH[en[e]] = std::max(a, b);
    }
    for (int q = 0; q < 4; ++q) {
      A[q].resize(nl);
      C[q].resize(nl);
      S[q].resize(nl);
    }
    bi.resize(nl);
    bj.resize(nl);
    flip.resize(nl);
    ra.resize(nl);
    ctl.assign(nl, -1);
    ctype.clear();
    cbr.clear();
    for (int k = 0; k < nl; ++k) {
      const Branch& r = P.br[id[k]];
      pos[id[k]] = k;
      bi[k] = ls.iperm[r.f];
      bj[k] = ls.iperm[r.t];
      flip[k] = bi[k] > bj[k];
      ra[k] = r.S;
      A[0][k] = r.g + r.gf;
      C[0][k] = -r.g;
      S[0][k] = -r.b;
      A[1][k] = -(r.b + r.bf);
      C[1][k] = r.b;
      S[1][k] = -r.g;
      A[2][k] = r.g + r.gt;
      C[2][k] = -r.g;
      S[2][k] = r.b;
      A[3][k] = -(r.b + r.bt);
      C[3][k] = r.b;
      S[3][k] = r.g;
      if (r.tahi - r.talo > 1e-6) {
        ctl[k] = (int)cbr.size();
        cbr.push_back(k);
        ctype.push_back(2);
      } else if (r.tmhi - r.tmlo > 1e-6) {
        ctl[k] = (int)cbr.size();
        cbr.push_back(k);
        ctype.push_back(1);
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
    int best = 0;
    for (int i = 0; i < nb; ++i)
      if (adj0[i + 1] - adj0[i] > adj0[best + 1] - adj0[best]) best = i;
    ref = best;
    Kd.resize(16 * (size_t)nb);
    Ke.resize(16 * (size_t)ne);
    rhs.resize(4 * (size_t)nb);
    sol.resize(4 * (size_t)nb);
    res.resize(4 * (size_t)nb);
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
  // ---- variables: one vector with bounds and their duals. A variable whose lower dual is itself a multiplier of a row
  // (slack of an overload row, surplus of a reserve row, ...) uses the same arrays.
  static constexpr double INF = 1e20;
  int n = 0;
  vector<double> x, x1, dx, lo, hi, zl, zu, dzl, dzu, cost, Sg, gb, il, iu;
  vector<int> boxed;                                                         // boxed: variables with a finite bound
  int oD, oT, oV, oB, oC, oS, oRs, oSg, oI, oE, oH, oM, oP, oO, oZ, oG, oW;  // offsets
  int add(double l, double h, double c = 0) {
    lo.push_back(l);
    hi.push_back(h);
    cost.push_back(c);
    return n++;
  }
  vector<double> lam, dlam, pd, qd;  // balance rows: 2 per bus
  vector<int> srow, sdev;
  vector<double> sgn;
  vector<int> sbeg;
  int ns = 0;  // segments (S): by balance row
  static constexpr int NQ = 4;
  vector<signed char> nsg;
  vector<double> lim0;           // overload blocks per branch, limit of the row
  static constexpr int NV = 10;  // largest number of variables of a device
  struct Item {
    int j, bus, m, nr, p, y0, s0, b0, b1, next, kind[NV], iu;
    double sg, base, a[14][NV], rhs[14];
    signed char mrow;
    int zc;
    double ql, qh;
    double G[NV][16];
    int ext[16];
  };  // y0: first local variable (p first if p >= 0), s0: first row slack
  struct Tight {
    int r;
    double g, G[16];
  };
  vector<Tight> tight;
  vector<int> tight0;
  vector<Item> items;
  vector<double> IL, IY, IG;  // per item: factor, reduced gradient, reduced coupling
  // border: per zone 6 prices and the largest output, per group its weight, the worst outage
  int nB = 0, nz = 0, ng = 0;
  vector<int> zcol, mcol;
  vector<double> zrow;
  vector<double> zreq;  // column of each (zone, product) or -1
  vector<double> mfix;
  struct Row {
    int l, side, g;
    double lim, c0;
    vector<std::pair<int, double>> phi;
  };
  vector<Row> cr;
  // outage rows: injection factors, prices of the flows; inj: prices the devices see
  vector<double> HH, sig, dsig, lamd, dlamd, cs, cs1, rP, inj;
  int nzb = 0, cS = 0, cG = 0, cWm = 0;  // columns: zones, flows of the rows, groups, worst
  vector<double> Bm, Br, db;             // border matrix, its right side, coupling columns, their solutions
  double mu = 1, obj = 0, objc = 0;      // objc: constant cost
  kkt::AlignedBuf<double> Kd, Ke, rhs, sol, res;
  vector<int> kadj0, kadj;
  vector<double> F, Gd, F1, G1, cb, cb1, rh, rh1, zr, zr1, cf, cf1, gr, gr1, H3, r3, GG, cE, cg, cH, Wt, rho;
  vector<double> zcost;
  int iters = 0, nfact = 0, status = 1;
  double tfac = 0, tsol = 0, tall = 0, tasm = 0, tset = 0, lastdw = 0, pr_ = 0;

  static double seg0(double d, double w, double mu_) {  // central value of a variable in [0, w] with reduced cost d
    if (w > 0.5 * INF) return d > 0 ? mu_ / d : 1e30;
    const double D = std::sqrt(d * d * w * w + 4 * mu_ * mu_), B = d * w + 2 * mu_;
    return std::min(std::max(2 * mu_ * w / (B + D), 1e-9 * w), w * (1 - 1e-9));
  }
  static double interior(double v, double d, double w,
                         double mu_) {  // a start v moved to a sensible distance from its bounds for reduced cost d
    if (w > 0.5 * INF) return std::max(v, mu_ / std::max(d, 1e-2 * mu_));
    const double c = seg0(d, w, mu_), a = std::min(c, 0.05 * w), b = std::min(w - c, 0.05 * w);
    return std::min(std::max(v, a), w - b);
  }
  static constexpr int PROD[6] = {0, 2, 3, 4, 1, 5};  // product (order of Zone::c) of each reserve row
  bool haszone(int z, int k) const { return zcol[7 * z + k] >= 0; }
  // Start without a state: one price at which supply meets demand, outputs that follow from it, angles of the linear
  // flow.
  void cold(const Spec& s, State& st) {
    const int nd = (int)P.dev.size();
    const double m0 = o.mu0;
    double load = 0;
    for (int i = 0; i < nb; ++i) load += s.pd[i];
    vector<double> base(nd);
    for (int j = 0; j < nd; ++j) {
      base[j] = s.mode[j] ? s.lo[j] : s.fix[j];
      load -= P.dev[j].pr ? base[j] : -base[j];
    }
    auto supply = [&](double l, bool put) {
      double sum = 0;
      for (int j = 0; j < nd; ++j) {
        if (put) st.p[j] = base[j];
        if (!s.mode[j]) continue;
        const double sg = P.dev[j].pr ? 1 : -1, wd = s.hi[j] - s.lo[j];
        if (wd <= 1e-7) continue;
        pieces(s, j, [&](double c_, double w_) {
          const double v = seg0(((c_ + (s.pc.empty() ? 0 : s.pc[j])) - sg * l) * fs, w_, m0);
          sum += sg * v;
          if (put) st.p[j] += v;
        });
      }
      return sum;
    };
    double a = -2e4, b = 2e5;
    const double want = load + 0.01 * std::fabs(load);
    for (int q = 0; q < 34; ++q) {
      const double c = 0.5 * (a + b);
      (supply(c, false) < want ? a : b) = c;
    }
    const double l = 0.5 * (a + b);
    supply(l, true);
    st.lp.assign(nb, l);
    st.lq.assign(nb, 0.0);
    st.ld = st.lp;
    for (int j = 0; j < nd; ++j) {
      const size_t at = P.at(j, s.t);
      st.q[j] = 0.5 * (P.qmin[at] + P.qmax[at]) * s.act[j];
    }
    vector<double> r(nb, 0.0), th(nb), w(nl), dia(nb, 0.0);
    vector<int> id_(nb);
    std::iota(id_.begin(), id_.end(), 0);
    for (int i = 0; i < nb; ++i) r[i] = -s.pd[ls.perm[i]];
    for (int j = 0; j < nd; ++j) r[ls.iperm[P.dev[j].bus]] += (P.dev[j].pr ? 1 : -1) * st.p[j];
    double sum = 0;
    for (double v : r) sum += v;
    for (double& v : r) v -= sum / nb;
    for (int k = 0; k < nl; ++k) {
      const Branch& B = P.br[id[k]];
      const double y = -B.b / st.tm[id[k]];
      w[k] = -y;
      dia[bi[k]] += y;
      dia[bj[k]] += y;
      r[bi[k]] += y * st.ta[id[k]];
      r[bj[k]] -= y * st.ta[id[k]];
    }
    dia[ref] += 1e4;
    Ldl L;
    L.analyze(nb, bi, bj, id_);
    L.factor(w, dia);
    th = r;
    L.solve<1>(th.data());
    double mx = 0;
    for (int k = 0; k < nl; ++k) mx = std::max(mx, std::fabs(th[bi[k]] - th[bj[k]]));
    const double c = mx > this->o.angle ? this->o.angle / mx : 1;
    for (int i = 0; i < nb; ++i) st.th[ls.perm[i]] = c * th[i];
    st.pdc.assign(P.dc.size(), 0.0);
    st.qdf = st.qdt = st.pdc;
    for (size_t h = 0; h < P.dc.size(); ++h) {
      st.qdf[h] = 0.5 * (P.dc[h].qfl + P.dc[h].qfh);
      st.qdt[h] = 0.5 * (P.dc[h].qtl + P.dc[h].qth);
    }
    st.pi.clear();
    st.ok = true;
    st.mu = m0;
    if (o.verbose > 1) std::printf("cold: price %.1f, load %.2f, largest angle %.2f\n", l, load, mx);
  }
  // Pieces of the cost of a device: put(price, width). Pieces too narrow to matter go to a neighbor, they would only
  // spoil the conditioning.
  template <class F>
  static void pieces(const Spec& s, int j, F put) {
    double w = 0, c = 0, big = 0;
    bool have = false;
    for (int k = s.bp[j]; k < s.bp[j + 1]; ++k) big += s.blk[k].w;
    const double tiny = std::min(1e-6, 0.2 * big);
    double pw = 0, pc_ = 0;
    for (int k = s.bp[j]; k < s.bp[j + 1]; ++k) {
      w += s.blk[k].w;
      c = s.blk[k].c;
      if (w < tiny) continue;
      if (have) put(pc_, pw);
      pw = w;
      pc_ = c;
      have = true;
      w = 0;
    }
    if (have) put(pc_, pw + w);
  }
  // Build variables and constants from the specification, and the start from a state.
  void load(const Spec& s, const State& st) {
    const auto t0 = Clock::now();
    sp = &s;
    const int t = s.t, nd = (int)P.dev.size();
    mu = o.mu0;
    objc = 0;
    n = 0;
    lo.clear();
    hi.clear();
    cost.clear();
    oT = 0;
    for (int i = 0; i < nb; ++i) add(-INF, INF);
    oV = n;
    vfix.assign(nb, 0);
    for (int i = 0; i < nb; ++i) {
      const Bus& b = P.bus[ls.perm[i]];
      vfix[i] = b.hi - b.lo < 1e-6;
      if (vfix[i])
        add(-INF, INF);
      else
        add(b.lo, b.hi);
    }
    oB = n;
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      add(s.blo[q], s.bhi[q]);
    }
    oC = n;
    for (size_t c = 0; c < cbr.size(); ++c) {
      const Branch& b = P.br[id[cbr[c]]];
      if (ctype[c] == 1)
        add(b.tmlo, b.tmhi);
      else
        add(b.talo, b.tahi, s.tacost.empty() ? 0 : fs * s.tacost[id[cbr[c]]]);
    }
    const int ndc = (int)P.dc.size();
    oD = n;
    for (int h = 0; h < ndc; ++h) add(-P.dc[h].P - 1e-9, P.dc[h].P + 1e-9, s.dccost.empty() ? 0 : fs * s.dccost[h]);
    pd.assign(nb, 0.0);
    qd = pd;
    for (int i = 0; i < nb; ++i) {
      pd[i] = s.pd[ls.perm[i]];
      qd[i] = s.qd[ls.perm[i]];
    }
    // zones
    nz = (int)P.pz.size();
    zcol.assign(7 * nz, -1);
    mcol.assign(nz, -1);
    zrow.assign(6 * nz, 0.0);
    zreq.assign(6 * nz, 0.0);
    mfix.assign(nz, 0.0);
    nB = 0;
    if (s.reserves)
      for (int z = 0; z < nz; ++z) {
        const unsigned bits = s.zone.empty() ? 63u : s.zone[z];
        if (!bits) continue;
        auto on_ = [&](int k) { return (bits >> k & 1) != 0; };
        const Zone& Z = P.pz[z];
        const bool a = Z.s[0] > 0, c = Z.s[3] > 0;
        if (on_(0) && a && Z.c[0] > 0) zcol[7 * z] = nB++;
        if (on_(1) && Z.s[2] > 0 && Z.c[2] > 0) zcol[7 * z + 1] = nB++;
        if (on_(2) && c && Z.c[3] > 0) zcol[7 * z + 2] = nB++;
        if (on_(3) && Z.c[4] > 0 && Z.req[0][t] > 1e-6) zcol[7 * z + 3] = nB++;
        if (on_(4) && Z.s[1] > 0 && Z.c[1] > 0) zcol[7 * z + 4] = nB++;
        if (on_(5) && Z.c[5] > 0 && Z.req[1][t] > 1e-6) zcol[7 * z + 5] = nB++;
        if (haszone(z, 1) || haszone(z, 2)) zcol[7 * z + 6] = nB++;
        zreq[6 * z + 3] = Z.req[0][t];
        zreq[6 * z + 5] = Z.req[1][t];
      }
    p0.assign(nd, 0.0);
    for (int j = 0; j < nd; ++j)
      if (s.mode[j] && s.hi[j] - s.lo[j] > 1e-7)
        p0[j] = st.ok ? std::min(std::max(st.p[j], s.lo[j]), s.hi[j]) - s.lo[j] : 0.5 * (s.hi[j] - s.lo[j]);
    // a row that was not there before: its price is exactly zero
    bool newz = nB && (o.always || (int)st.pi.size() != 6 * nz);
    if (nB && !newz)
      for (int z = 0; z < 6 * nz; ++z) newz |= haszone(z / 6, z % 6) && st.pi[z] == 0;
    // devices
    struct Sg_ {
      int row, dev;
      double sgn, w, c, x;
    };
    vector<Sg_> L;
    items.clear();
    vector<double> bx;
    vector<Block> bk;
    vector<double> y0;
    double cmax = P.cp * fs;
    const double cq = P.cq * fs;
    for (int i = 0; i < nb; ++i)
      for (int d = 0; d < 4; ++d) L.push_back({2 * i + (d >> 1), -1, d & 1 ? -1.0 : 1.0, INF, d < 2 ? cmax : cq, 0});
    for (int h = 0; h < ndc; ++h) {
      const Dc& c = P.dc[h];
      for (int s_ = 0; s_ < 2; ++s_) {
        const double l = s_ ? c.qtl : c.qfl, u = s_ ? c.qth : c.qfh;
        const int i = ls.iperm[s_ ? c.t : c.f];
        qd[i] += l;
        if (u - l > 1e-9)
          L.push_back(
              {2 * i + 1, -2 - 2 * h - s_, -1, u - l, 0, (st.ok ? (s_ ? st.qdt : st.qdf)[h] : 0.5 * (l + u)) - l});
      }
    }
    auto price = [&](int bus, int k) { return st.ok ? (k ? st.lq : st.lp)[ls.perm[bus]] * fs : 0.0; };
    vector<double> zmax(nz, 0.0);
    for (int z = 0; z < nz; ++z)
      for (int j : P.pz[z].dev)
        if (P.dev[j].pr) zmax[z] = std::max(zmax[z], s.mode[j] ? s.hi[j] : 0.0);
    // the largest output of a zone: only units that can exceed its lower bound need a row; the small ones that have
    // none are part of the bound
    for (int z = 0; z < nz; ++z) {
      for (int j : P.pz[z].dev)
        if (P.dev[j].pr) mfix[z] = std::max(mfix[z], s.mode[j] ? s.lo[j] : s.fix[j]);
      double m = mfix[z];
      for (int j : P.pz[z].dev)
        if (P.dev[j].pr && s.mode[j] && s.mode[j] != 3 && s.hi[j] <= o.mrho * zmax[z]) m = std::max(m, s.hi[j]);
      mfix[z] = m;
    }
    zcost.assign(nb, 0.0);
    for (int j = 0; j < nd; ++j) {
      const Dev& d = P.dev[j];
      const size_t at = P.at(j, t);
      const int i = ls.iperm[d.bus];
      const double sg = d.pr ? 1 : -1;
      const auto& Zs = P.bus[d.bus].pz;
      const int md = s.mode[j];
      const double A_ = s.act[j];
      double ql = P.qmin[at] * A_, qh = P.qmax[at] * A_;
      const double base = md ? s.lo[j] : s.fix[j], wd = md ? std::max(0.0, s.hi[j] - s.lo[j]) : 0;
      const bool var = wd > 1e-7, cone = d.cone_hi && A_ > 0 && !d.lin;
      pd[i] -= sg * base;
      if (d.lin && A_ > 0) {
        ql = qh = d.q0h * A_ + d.bh * base;
      }  // reactive power tied to p: p varies through an item
      if (cone && !var) {
        qh = std::min(qh, d.q0h * A_ + d.bh * base);
        ql = std::max(ql, d.q0l * A_ + d.bl * base);
        if (qh < ql) qh = ql = 0.5 * (ql + qh);
      }
      bool want[8] = {};
      const double c4 = d.cap[4], c5 = d.cap[5], c6 = d.cap[6], c2 = std::min(d.cap[2], c4),
                   c[8] = {std::min(d.cap[0], c2),
                           std::min(d.cap[1], c5),
                           c2,
                           std::min(d.cap[3], c6),
                           c4,
                           c5,
                           c6,
                           d.cap[7]};  // sums of products are capped, so a product alone is too
      const double pm = P.pmax[at], pn = P.pmin[at];
      int nex = 2;
      bool mr = false;
      for (int z : Zs) {
        nex += 7;
        for (int k = 0; k < 7 && nB; ++k)
          if (zcol[7 * z + k] >= 0) {
            if (md) {
              if (k == 0) want[RGU] |= c[0] > 1e-5 && c[2] > 1e-5;
              if (k == 1 || k == 2) want[SCR] |= c[2] > 1e-5;
              if (k == 3) want[RRU] |= c[4] > 1e-5;
              if (k == 4) want[RGD] |= c[1] > 1e-5;
              if (k == 5) want[RRD] |= c[5] > 1e-5;
              if (k == 6 && d.pr && s.hi[j] > o.mrho * zmax[z] && s.hi[j] > mfix[z] + 1e-9) mr = true;
            }
            if (md != 1 && d.pr) {
              if (k == 2) want[NSC] |= c[3] > 1e-5;
              if (k == 3) want[RUF] |= c[6] > 1e-5;
            }
            if (md != 1 && !d.pr && k == 5) want[RDF] |= c[7] > 1e-5;
          }
        if (d.pr) mfix[z] = std::max(mfix[z], base);
      }
      const bool relax = md == 2, own = md == 3;
      const double ps = relax ? s.pstar[j] : 0;
      const bool prox = !s.pq.empty() && s.pq[j] > 0;
      bool any = false;
      for (int k = 0; k < 8; ++k) any |= want[k];
      const double pr0 = st.ok ? st.p[j] : base + 0.5 * wd;
      double left = pr0 - base;
      if (!own && !((any || mr || cone || d.lin || prox) && (var || any))) {  // segments only
        double ec = s.pc.empty() ? 0 : s.pc[j];
        objc += ec * base * fs;
        if (var)
          pieces(s, j, [&](double c_, double w_) {
            const double xx = std::min(std::max(left, 0.0), w_);
            left -= xx;
            L.push_back({2 * i, j, sg, w_, (c_ + ec) * fs, xx});
          });
        if (qh - ql > 1e-7) {
          L.push_back({2 * i + 1, j + nd, sg, qh - ql, 0, (st.ok ? st.q[j] : 0.5 * (ql + qh)) - ql});
          qd[i] -= sg * ql;
        } else
          qd[i] -= sg * 0.5 * (ql + qh);
        continue;
      }
      Item I;
      std::memset(I.a, 0, sizeof I.a);
      std::memset(I.G, 0, sizeof I.G);
      I.j = j;
      I.bus = i;
      I.sg = sg;
      I.base = base;
      I.iu = -1;
      I.m = 0;
      I.nr = 0;
      I.p = var ? 0 : -1;
      I.mrow = mr && var;
      I.ql = ql;
      I.qh = qh;
      I.next = 2 + 7 * (int)Zs.size();
      I.ext[0] = I.ext[1] = -1;
      for (size_t q = 0; q < Zs.size(); ++q)
        for (int k = 0; k < 7; ++k) I.ext[2 + 7 * q + k] = nB ? zcol[7 * Zs[q] + k] : -1;
      I.b0 = (int)bk.size();
      if (var) {
        I.kind[I.m++] = -1;
        pieces(s, j, [&](double c_, double w_) {
          const double xx = std::min(std::max(left, 0.0), w_);
          left -= xx;
          bk.push_back({(c_ + (s.pc.empty() ? 0 : s.pc[j])) * fs, w_});
          bx.push_back(xx);
        });
      }
      I.b1 = (int)bk.size();
      const double pmv = md ? pm : pm, up0 = md ? (d.pr ? pmv - base : base - pn) : pm - base,
                   dn0 = md ? (d.pr ? base - pn : pmv - base) : pm - base;  // headroom at p = lo
      auto row = [&](double b) {
        I.rhs[I.nr] = b;
        return I.nr++;
      };
      int vi[8];
      std::fill(vi, vi + 8, -1);
      vector<double> yhi;
      auto local = [&](int k, double cap) {
        vi[k] = I.m;
        I.kind[I.m] = k;
        ++I.m;
        y0.push_back(0);
        yhi.push_back(cap);
      };
      const size_t ys = y0.size();
      if (var) {
        y0.push_back(0);
        yhi.push_back(INF);
      }
      // status u: outputs between pn u and pm u, reserves within the capacities times u, off-line reserves within those
      // times 1 - u
      if (own) {
        I.iu = I.m;
        I.kind[I.m++] = 9;
        y0.push_back(0);
        yhi.push_back(1);
        const bool room = pm - pn > 1e-6;
        if (!room) want[RGU] = want[SCR] = want[RRU] = want[RGD] = want[RRD] = false;
        if (want[RGU]) local(RGU, c[0]);
        if (want[SCR]) local(SCR, c[2]);
        if (want[RRU]) local(RRU, c[4]);
        if (want[RGD]) local(RGD, c[1]);
        if (want[RRD]) local(RRD, c[5]);
        if (want[NSC]) local(NSC, INF);
        if (want[RUF]) local(RUF, INF);
        auto sum = [&](std::initializer_list<int> ks, double cap) {
          if (vi[*(ks.end() - 1)] < 0) return;
          const int r = row(0);
          for (int k : ks)
            if (vi[k] >= 0) I.a[r][vi[k]] = 1;
          I.a[r][I.iu] = -cap;
        };
        sum({RGU}, c[0]);
        sum({RGU, SCR}, c[2]);
        sum({RGU, SCR, RRU}, c[4]);
        sum({RGD}, c[1]);
        sum({RGD, RRD}, c[5]);
        {
          const int r = row(0);
          for (int k : {RGU, SCR, RRU})
            if (vi[k] >= 0) I.a[r][vi[k]] = 1;
          I.a[r][0] = 1;
          I.a[r][I.iu] = -pm;
        }
        {
          const int r = row(0);
          for (int k : {RGD, RRD})
            if (vi[k] >= 0) I.a[r][vi[k]] = 1;
          I.a[r][0] = -1;
          I.a[r][I.iu] = pn;
        }
        if (vi[NSC] >= 0) {
          const double q = std::min(c[3], pm);
          const int r = row(q);
          I.a[r][vi[NSC]] = 1;
          I.a[r][I.iu] = q;
        }
        if (vi[RUF] >= 0) {
          const double q = std::min(c[6], pm);
          const int r = row(q);
          I.a[r][vi[RUF]] = 1;
          if (vi[NSC] >= 0) I.a[r][vi[NSC]] = 1;
          I.a[r][I.iu] = q;
        }
      } else if (md) {
        const double wdth = var ? wd : 0, sup = d.pr ? up0 : up0 + wdth,
                     sdn = d.pr ? dn0 + wdth : dn0;  // largest headroom over the range of p
        const bool u = sup > 1e-6 && !(relax && d.pr && pm / ps - 1 < 1e-4),
                   dn = sdn > 1e-6 && !(relax && 1 - pn / ps < 1e-4);
        if (!u) want[RGU] = want[SCR] = want[RRU] = false;
        if (!dn) want[RGD] = want[RRD] = false;
        if (want[RGU]) local(RGU, c[0]);
        if (want[SCR]) local(SCR, c[2]);
        if (want[RRU]) local(RRU, c[4]);
        if (want[RGD]) local(RGD, c[1]);
        if (want[RRD]) local(RRD, c[5]);
        // rows on sums; status of a relaxed device: (base + p) / pstar
        auto sum = [&](std::initializer_list<int> ks, double cap, bool force) {
          int cnt = 0;
          for (int k : ks) cnt += vi[k] >= 0;
          if (!cnt || (cnt == 1 && !force)) return;
          const int r = row(relax ? cap * std::min(1.0, base / ps) : cap);
          for (int k : ks)
            if (vi[k] >= 0) I.a[r][vi[k]] = 1;
          if (relax && var) I.a[r][0] = -cap / ps;
        };
        sum({RGU}, c[0], relax);
        if (vi[SCR] >= 0 && (vi[RGU] >= 0 || relax)) sum({RGU, SCR}, c[2], true);
        if (vi[RRU] >= 0 && (vi[RGU] >= 0 || vi[SCR] >= 0 || relax)) sum({RGU, SCR, RRU}, c[4], true);
        sum({RGD}, c[1], relax);
        if (vi[RRD] >= 0 && (vi[RGD] >= 0 || relax)) sum({RGD, RRD}, c[5], true);
        if (vi[RGU] >= 0 || vi[SCR] >= 0 || vi[RRU] >= 0) {
          const int r = row(up0);
          for (int k : {RGU, SCR, RRU})
            if (vi[k] >= 0) I.a[r][vi[k]] = 1;
          if (var) I.a[r][0] = sg;
          if (relax && d.pr) {
            const int r2 = row(base * (pm / ps - 1));
            for (int k : {RGU, SCR, RRU})
              if (vi[k] >= 0) I.a[r2][vi[k]] = 1;
            if (var) I.a[r2][0] = -(pm / ps - 1);
          }
        }
        if (vi[RGD] >= 0 || vi[RRD] >= 0) {
          const double q = relax ? base * (1 - pn / ps) : dn0;
          const int r = row(q);
          for (int k : {RGD, RRD})
            if (vi[k] >= 0) I.a[r][vi[k]] = 1;
          if (var) I.a[r][0] = relax ? -(1 - pn / ps) : -sg;
        }
      }
      if (md != 1 && !own) {
        const double room = std::max(0.0, pm - base);
        if (md == 0 && room < 1e-6) want[NSC] = want[RUF] = want[RDF] = false;
        if (want[NSC]) local(NSC, relax ? INF : std::min(c[3], room));
        if (want[RUF]) local(RUF, relax ? INF : std::min(c[6], room));
        if (want[RDF]) local(RDF, relax ? INF : std::min(c[7], room));
        if (relax) {
          const double off = std::max(0.0, 1 - base / ps);
          if (vi[NSC] >= 0) {
            const int r = row(std::min(c[3], pm) * off);
            I.a[r][vi[NSC]] = 1;
            if (var) I.a[r][0] = std::min(c[3], pm) / ps;
          }
          if (vi[RUF] >= 0) {
            const int r = row(std::min(c[6], pm) * off);
            I.a[r][vi[RUF]] = 1;
            if (vi[NSC] >= 0) I.a[r][vi[NSC]] = 1;
            if (var) I.a[r][0] = std::min(c[6], pm) / ps;
          }
          if (vi[RDF] >= 0) {
            const int r = row(std::min(c[7], pm) * off);
            I.a[r][vi[RDF]] = 1;
            if (var) I.a[r][0] = std::min(c[7], pm) / ps;
          }
        } else if (vi[NSC] >= 0 && vi[RUF] >= 0) {
          const int r = row(std::min(c[6], room));
          I.a[r][vi[NSC]] = I.a[r][vi[RUF]] = 1;
        }
      }
      int iq = -1;
      if (qh - ql > 1e-7) {
        iq = I.m;
        I.kind[I.m++] = 8;
        y0.push_back(0);
        yhi.push_back(INF);
        if (cone && var) {
          int r = row(d.q0h * A_ + d.bh * base - 0);
          I.a[r][iq] = 1;
          I.a[r][0] = -d.bh;
          r = row(-(d.q0l * A_ + d.bl * base));
          I.a[r][iq] = -1;
          I.a[r][0] = d.bl;
        }
      } else
        qd[i] -= sg * 0.5 * (ql + qh);
      if (I.m == 0) {
        continue;
      }
      // coupling with the prices: d(gradient) / d(price)
      if (var) {
        I.G[0][0] = -sg;
        if (d.lin) I.G[0][1] = -sg * d.bh;
      }
      if (iq >= 0) I.G[iq][1] = -sg;
      for (size_t q = 0; q < Zs.size(); ++q) {
        double* g[NV];
        for (int k = 0; k < I.m; ++k) g[k] = &I.G[k][2 + 7 * q];
        const Zone& Z = P.pz[Zs[q]];
        auto on_ = [&](int k) { return I.ext[2 + 7 * q + k] >= 0; };
        for (int k = 0; k < 3; ++k)
          if (on_(k)) {
            if (vi[RGU] >= 0) g[vi[RGU]][k] = -1;
            if (k >= 1 && vi[SCR] >= 0) g[vi[SCR]][k] = -1;
            if (k == 2 && vi[NSC] >= 0) g[vi[NSC]][k] = -1;
            if (!d.pr && var) g[0][k] = Z.s[0];
          }
        if (on_(3)) {
          if (vi[RRU] >= 0) g[vi[RRU]][3] = -1;
          if (vi[RUF] >= 0) g[vi[RUF]][3] = -1;
        }
        if (on_(4)) {
          if (vi[RGD] >= 0) g[vi[RGD]][4] = -1;
          if (!d.pr && var) g[0][4] = Z.s[1];
        }
        if (on_(5)) {
          if (vi[RRD] >= 0) g[vi[RRD]][5] = -1;
          if (vi[RDF] >= 0) g[vi[RDF]][5] = -1;
        }
      }
      // positions: local variables, slacks of the rows; bounds are set below when offsets are known
      I.y0 = (int)ys;
      I.s0 = 0;
      I.zc = iq;
      for (int k = 0; k < I.m; ++k) y0[ys + k] = yhi[k] > 0.5 * INF ? INF : yhi[k];
      if (iq >= 0) y0[ys + iq] = INF;
      items.push_back(I);
    }
    std::stable_sort(L.begin(), L.end(), [](const Sg_& a, const Sg_& b) { return a.row < b.row; });
    ns = (int)L.size();
    oS = n;
    srow.resize(ns);
    sdev.resize(ns);
    sgn.resize(ns);
    sbeg.assign(2 * nb + 1, 0);
    for (int q = 0; q < ns; ++q) {
      add(0, L[q].w, L[q].c);
      srow[q] = L[q].row;
      sdev[q] = L[q].dev;
      sgn[q] = L[q].sgn;
      ++sbeg[srow[q] + 1];
    }
    for (int r = 0; r < 2 * nb; ++r) sbeg[r + 1] += sbeg[r];
    oRs = n;
    for (int k = 0; k < 2 * nl; ++k) add(0, INF);
    oSg = n;
    nsg.resize(nl);
    lim0.resize(nl);
    for (int k = 0; k < nl; ++k) {
      const Curve* c = s.curve.empty() ? nullptr : &s.curve[id[k]];
      if (c && c->n == 0) c = nullptr;
      nsg[k] = c ? (signed char)c->n : 1;
      lim0[k] = c ? c->from : ra[k];
      for (int q = 0; q < NQ; ++q) {
        if (q < nsg[k])
          add(0, c && q + 1 < c->n ? c->w[q] : INF, (c ? c->c[q] : P.cs) * fs);
        else
          add(-INF, INF);
      }
    }
    oI = n;
    vector<int> yb;
    const double pushv = o.push;
    for (auto& I : items) {
      const Dev& d = P.dev[I.j];
      const size_t at = P.at(I.j, t);
      const int ys = I.y0;
      I.y0 = n;
      for (int k = 0; k < I.m; ++k) {
        const int kd = I.kind[k];
        if (kd == -1)
          add(-INF, INF);
        else if (kd == 8)
          add(I.ql, I.qh);
        else if (kd == 9)
          add(0, 1, s.ucost[I.j] * fs);
        else
          add(0, y0[ys + k], P.rc[kd][at] * fs);
      }
      I.s0 = n;
      for (int r = 0; r < I.nr + I.mrow * (int)P.bus[d.bus].pz.size(); ++r) add(0, INF);
      const int b = n;
      for (int k = I.b0; k < I.b1; ++k) add(0, bk[k].w, bk[k].c);
      yb.push_back(I.b0);
      I.b0 = b;
      I.b1 = n;
    }
    // border variables: surplus and shortage of the reserve rows, largest outputs, outage rows and groups
    oE = n;
    for (int z = 0; z < nz; ++z)
      for (int k = 0; k < 6; ++k) add(zcol[7 * z + k] >= 0 ? 0 : -INF, INF);
    oH = n;
    for (int z = 0; z < nz; ++z)
      for (int k = 0; k < 6; ++k)
        add(zcol[7 * z + k] >= 0 ? 0 : -INF, INF, zcol[7 * z + k] >= 0 ? std::min(P.pz[z].c[PROD[k]] * fs, o.cap) : 0);
    oM = n;
    for (int z = 0; z < nz; ++z) add(zcol[7 * z + 6] >= 0 ? mfix[z] : -INF, INF);
    ng = (int)s.gk.size();
    cr.clear();
    HH.clear();
    for (auto& r : s.rows) {
      Row q;
      q.l = pos[r.l];
      if (q.l < 0) continue;
      q.side = r.side;
      q.g = r.g;
      q.lim = r.lim;
      q.c0 = r.c0;
      for (auto& e : r.phi)
        if (pos[e.first] >= 0 && ctl[pos[e.first]] >= 0 && ctype[ctl[pos[e.first]]] == 2)
          q.phi.push_back({ctl[pos[e.first]], e.second});
      const size_t at = HH.size();
      HH.resize(at + nb);
      for (int i = 0; i < nb; ++i) {
        HH[at + i] = r.h[ls.perm[i]];
        q.c0 -= HH[at + i] * pd[i];
      }
      cr.push_back(q);
    }
    const int nr = (int)cr.size();
    oP = n;
    for (int r = 0; r < nr; ++r) add(-INF, INF);
    oO = n;
    for (int r = 0; r < nr; ++r) add(0, INF, s.cmean * fs);
    oZ = n;
    for (int r = 0; r < nr; ++r) add(0, INF);
    oG = n;
    for (int g = 0; g < ng; ++g) add(0, INF);
    oW = n;
    if (ng) add(0, INF, P.cs * fs);
    nzb = cS = nB;
    cG = cS + nr;
    cWm = cG + ng;
    nB += nr + ng + (ng > 0);
    // start
    x.assign(n, 0.0);
    zl = zu = x;
    lam.assign(2 * nb, 0.0);
    vector<double>& X = x;
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      X[i] = st.th[q];
      const double w = hi[oV + i] - lo[oV + i], pv = std::min(pushv, 0.5) * w;
      X[oV + i] =
          vfix[i] ? 0.5 * (P.bus[q].lo + P.bus[q].hi) : std::min(std::max(st.v[q], lo[oV + i] + pv), hi[oV + i] - pv);
      const double wb = s.bhi[q] - s.blo[q];
      if (wb > 1e-9)
        X[oB + i] = std::min(std::max(st.b[q], s.blo[q] + pushv * wb), s.bhi[q] - pushv * wb);
      else {
        X[oB + i] = 0.5 * (s.blo[q] + s.bhi[q]);
        lo[oB + i] = -INF;
        hi[oB + i] = INF;
      }
      lam[2 * i] = price(i, 0);
      lam[2 * i + 1] = price(i, 1);
    }
    const double tr = X[ref];
    for (int i = 0; i < nb; ++i) X[i] -= tr;
    bfree.assign(nb, 0);
    for (int i = 0; i < nb; ++i) bfree[i] = hi[oB + i] < 0.5 * INF;
    tauv.resize(nl);
    phiv.resize(nl);
    for (int k = 0; k < nl; ++k) {
      tauv[k] = st.tm[id[k]];
      phiv[k] = st.ta[id[k]];
    }
    for (size_t c = 0; c < cbr.size(); ++c) {
      const double v = ctype[c] == 1 ? tauv[cbr[c]] : phiv[cbr[c]], w = hi[oC + c] - lo[oC + c];
      X[oC + c] = std::min(std::max(v, lo[oC + c] + pushv * w), hi[oC + c] - pushv * w);
    }
    for (int h = 0; h < ndc; ++h) {
      const double w = P.dc[h].P;
      X[oD + h] = st.ok ? std::min(std::max(st.pdc[h], -(1 - pushv) * w), (1 - pushv) * w) : 0;
    }
    for (int q = 0; q < ns; ++q) {
      const int i = oS + q;
      const double d = cost[i] - sgn[q] * lam[srow[q]];
      X[i] =
          sdev[q] == -1 ? mu / std::max(d, 0.05 * cost[i]) : interior(L[q].x, st.ok ? d : 0, hi[i], st.ok ? mu : 1e30);
      if ((!st.ok || (newz && o.pre)) && sdev[q] != -1) X[i] = std::min(std::max(L[q].x, 0.1 * hi[i]), 0.9 * hi[i]);
    }
    // items: p from its pieces, reserves scaled into the interior
    vector<double> zp(6 * nz, 0.0);
    if (st.ok && (int)st.pi.size() == 6 * nz)
      for (int z = 0; z < 6 * nz; ++z) zp[z] = st.pi[z] * fs;
    vector<double> fill_(nz, 0.25);
    for (int pass = 0; pass < (newz ? 2 : 1); ++pass) {
      if (pass) {  // offers large enough for the requirements, where that is possible
        vector<double> has(6 * nz, 0.0), need(6 * nz, 0.0), top(mfix), cons(nz, 0.0);
        for (int z = 0; z < nz; ++z)
          for (int j : P.pz[z].dev)
            if (!P.dev[j].pr) cons[z] += st.ok && !st.p.empty() ? st.p[j] : s.lo[j];
        for (auto& I : items) {
          int q = 0;
          for (int z : P.bus[P.dev[I.j].bus].pz) {
            if (I.mrow) top[z] = std::max(top[z], I.base + X[I.y0]);
            for (int k = 0; k < 6; ++k)
              if (I.ext[2 + 7 * q + k] >= 0)
                for (int e = I.p + 1; e < I.m; ++e) has[6 * z + k] -= I.G[e][2 + 7 * q + k] * X[I.y0 + e];
            ++q;
          }
        }
        for (int z = 0; z < nz; ++z) {
          const Zone& Z = P.pz[z];
          const double a = Z.s[0] * cons[z], b = a + Z.s[2] * top[z];
          const double n_[6] = {a, b, b + Z.s[3] * top[z], zreq[6 * z + 3], Z.s[1] * cons[z], zreq[6 * z + 5]};
          double f = 0.25;
          for (int k = 0; k < 6; ++k)
            if (haszone(z, k) && has[6 * z + k] > 0)
              f = std::max(f, std::min(0.95, 0.25 * 1.05 * n_[k] / has[6 * z + k]));
          fill_[z] = f;
        }
      }
      for (size_t e = 0; e < items.size(); ++e) {
        Item& I = items[e];
        double p = 0;
        const auto& Zi = P.bus[P.dev[I.j].bus].pz;
        double part = 0.25;
        for (int z : Zi) part = std::max(part, fill_[z]);
        for (int b = I.b0; b < I.b1; ++b) {
          const double v = bx[yb[e] + b - I.b0];
          X[b] = st.ok && !(newz && o.pre) ? interior(v, cost[b] - I.sg * lam[2 * I.bus], hi[b], mu)
                                           : std::min(std::max(v, 0.1 * hi[b]), 0.9 * hi[b]);
          p += X[b];
        }
        if (I.p == 0) X[I.y0] = p;
        double f[NV];
        if (I.iu >= 0) {
          const double pm = P.pmax[P.at(I.j, t)], pn = P.pmin[P.at(I.j, t)], a = p / pm,
                       b = pn > 1e-9 ? std::min(1.0, p / pn) : 1.0;
          f[I.iu] = std::min(std::max(0.5 * (a + b), 1e-6), 1 - 1e-6);
        }
        for (int k = I.p + 1; k < I.m; ++k) {
          const int kd = I.kind[k], i = I.y0 + k;
          if (kd == 9) continue;
          if (kd == 8) {
            const double w = hi[i] - lo[i];
            f[k] = st.ok ? st.q[I.j] : 0.5 * (lo[i] + hi[i]);
            f[k] = std::min(std::max(f[k], lo[i] + pushv * w), hi[i] - pushv * w);
          } else {
            double cap = hi[i];
            for (int r = 0; r < I.nr; ++r)
              if (I.a[r][k] > 0) {
                double b = I.rhs[r];
                if (I.p == 0) b -= I.a[r][0] * p;
                if (I.iu >= 0) b -= I.a[r][I.iu] * f[I.iu];
                cap = std::min(cap, b);
              }
            f[k] = std::max(cap, 1e-9) * part;
            if (st.ok && !st.pi.empty())
              f[k] = std::min(std::max(st.r[kd][I.j], (newz ? part : 0.02) * std::max(cap, 1e-9)),
                              0.98 * std::max(cap, 1e-9));
          }
        }
        if (I.zc >= 0 && I.p == 0)
          for (int r = 0; r < I.nr; ++r)
            if (I.a[r][I.zc] != 0) {
              const double a = I.a[r][I.zc], b = I.rhs[r] - I.a[r][0] * p;
              if (a > 0)
                f[I.zc] = std::min(f[I.zc], b - 1e-4 * (1 + std::fabs(b)));
              else
                f[I.zc] = std::max(f[I.zc], -b + 1e-4 * (1 + std::fabs(b)));
            }
        double sc = 1;
        for (int r = 0; r < I.nr; ++r) {
          double b = I.rhs[r], u = 0;
          if (I.p == 0) b -= I.a[r][0] * p;
          if (I.iu >= 0) b -= I.a[r][I.iu] * f[I.iu];
          bool isq = false;
          for (int k = I.p + 1; k < I.m; ++k) {
            if (k == I.iu) continue;
            isq |= k == I.zc && I.a[r][k] != 0;
            if (k != I.zc) u += I.a[r][k] * f[k];
          }
          if (!isq && u > 0.98 * b) sc = std::min(sc, 0.98 * std::max(b, 1e-9) / u);
        }
        for (int k = I.p + 1; k < I.m; ++k) X[I.y0 + k] = k == I.zc || k == I.iu ? f[k] : f[k] * sc;
        for (int r = 0; r < I.nr; ++r) {
          double b = I.rhs[r];
          for (int k = 0; k < I.m; ++k) b -= I.a[r][k] * X[I.y0 + k];
          if (b < 1e-9) {
            I.rhs[r] += 1e-9 - b;
            b = 1e-9;
          }
          X[I.s0 + r] = b;
        }
      }
    }
    for (int z = 0; z < nz; ++z)
      if (zcol[7 * z + 6] >= 0) {
        double mx = mfix[z];
        for (auto& I : items)
          if (I.mrow) {
            int q = 0;
            for (int y : P.bus[P.dev[I.j].bus].pz) {
              if (y == z) mx = std::max(mx, I.base + X[I.y0]);
              ++q;
            }
          }
        X[oM + z] = mx * 1.002 + 1e-3;
      }
    for (auto& I : items)
      if (I.mrow) {
        int q = 0;
        for (int y : P.bus[P.dev[I.j].bus].pz) {
          if (zcol[7 * y + 6] >= 0)
            X[I.s0 + I.nr + q] = X[oM + y] - I.base - X[I.y0];
          else {
            X[I.s0 + I.nr + q] = 1;
            lo[I.s0 + I.nr + q] = -INF;
          }
          ++q;
        }
      }
    for (int z = 0; z < nz; ++z)
      for (int k = 0; k < 6; ++k)
        if (haszone(z, k)) {
          const double c = cost[oH + 6 * z + k], pi = std::min(std::max(zp[6 * z + k], 1e-9 * c), c * (1 - 1e-6));
          X[oE + 6 * z + k] = std::max(mu / std::max(pi, 1e-3 * mu), 1e-6);
          X[oH + 6 * z + k] = mu / (c - pi);
        }
    F.resize(4 * nl);
    Gd.resize(12 * nl);
    F1 = F;
    G1 = Gd;
    flows(X.data(), F, Gd);
    for (int k = 0; k < nl; ++k) {
      const double h = std::max(std::hypot(F[4 * k], F[4 * k + 1]), std::hypot(F[4 * k + 2], F[4 * k + 3])) - lim0[k];
      double over = std::max(h, 0.0);
      for (int q = 0; q < nsg[k]; ++q) {
        const int i = oSg + NQ * k + q;
        const double v = std::min(over, hi[i]);
        over -= v;
        X[i] = interior(v, cost[i], hi[i], mu);
      }
      for (int s_ = 0; s_ < 2; ++s_)
        X[oRs + 2 * k + s_] = std::max(
            -h, st.ok ? std::max(1e-3 * ra[k], std::min(mu / (0.5 * P.cs * fs), 0.1 * ra[k])) : 0.1 * ra[k] + 1e-2);
    }
    sig.assign(nr, 0.0);
    dsig = sig;
    injections(X.data());
    for (int r = 0; r < nr; ++r) X[oP + r] = linear_flow(X.data(), r);
    if (ng) {
      double wmax = 0;
      vector<double> sum(ng, 0.0);
      for (int r = 0; r < nr; ++r) {
        const double f = row_value(cr[r], X.data(), r, F, nullptr) - cr[r].lim;
        X[oO + r] = std::max(f, mu / (0.3 * P.cs * fs));
        X[oZ + r] = std::max(X[oO + r] - f, mu / (0.3 * P.cs * fs));
        sum[cr[r].g] += X[oO + r];
      }
      for (double v : sum) wmax = std::max(wmax, v);
      X[oW] = wmax * 1.01 + mu * ng / (P.cs * fs);
      for (int g = 0; g < ng; ++g) X[oG + g] = X[oW] - sum[g];
    }
    boxed.clear();
    for (int i = 0; i < n; ++i) {
      if (lo[i] > -0.5 * INF) zl[i] = mu / (X[i] - lo[i]);
      if (hi[i] < 0.5 * INF) zu[i] = mu / (hi[i] - X[i]);
      if (lo[i] > -0.5 * INF || hi[i] < 0.5 * INF) boxed.push_back(i);
    }
    coldz = nzb && newz;
    tset += since(t0);
  }
  vector<char> bfree;
  vector<double> tauv, phiv;
  double tau(const double* X, int k) const { return ctl[k] >= 0 && ctype[ctl[k]] == 1 ? X[oC + ctl[k]] : tauv[k]; }
  double phi(const double* X, int k) const { return ctl[k] >= 0 && ctype[ctl[k]] == 2 ? X[oC + ctl[k]] : phiv[k]; }
  // flows and their derivatives in (angle difference d, v_i / tau, v_j)
  void flows(const double* X, vector<double>& f, vector<double>& g) const {
    for (int k = 0; k < nl; ++k) {
      const double u = X[oV + bi[k]] / tau(X, k), w = X[oV + bj[k]], d = X[bi[k]] - X[bj[k]] - phi(X, k), uw = u * w,
                   c = std::cos(d) * uw, s = std::sin(d) * uw;
      for (int q = 0; q < 4; ++q) {
        const double y = C[q][k] * c + S[q][k] * s, va = q < 2 ? u : w, a = A[q][k] * va;
        f[4 * k + q] = a * va + y;
        double* e = &g[12 * k + 3 * q];
        e[0] = S[q][k] * c - C[q][k] * s;
        e[1] = y / u + (q < 2 ? 2 * a : 0);
        e[2] = y / w + (q < 2 ? 0 : 2 * a);
      }
    }
  }
  double row_value(const Row& r, const double* X, int at, const vector<double>& f, double* u) const {
    const double p = X[oP + at], q = f[4 * r.l + 1 + 2 * r.side];
    const Abs a(p, q, 0.5 * r.lim);
    if (u) {
      u[0] = p * a.k;
      u[1] = q * a.k;
      u[2] = a.k;
      u[3] = a.e;
      u[4] = p;
      u[5] = q;
    }
    return a.a;
  }
  // variable part of the injections of the devices, and the flows of the outage rows that follow from them
  void injections(const double* X) {
    inj.assign(nb, 0.0);
    if (cr.empty()) return;
    const int nd = (int)P.dev.size();
    for (int i = 0; i < nb; ++i)
      for (int q = sbeg[2 * i]; q < sbeg[2 * i + 1]; ++q)
        if (sdev[q] >= 0 && sdev[q] < nd) inj[i] += sgn[q] * X[oS + q];
    for (auto& I : items)
      if (I.p == 0) inj[I.bus] += I.sg * X[I.y0];
    for (size_t h = 0; h < P.dc.size(); ++h) {
      inj[ls.iperm[P.dc[h].f]] -= X[oD + h];
      inj[ls.iperm[P.dc[h].t]] += X[oD + h];
    }
  }
  double linear_flow(const double* X, int r) const {
    const double* H = &HH[(size_t)r * nb];
    double s = cr[r].c0;
    for (int i = 0; i < nb; ++i) s += H[i] * inj[i];
    for (auto& e : cr[r].phi) s += e.second * X[oC + e.first];
    return s;
  }
  void device_prices() {
    lamd.resize(nb);
    for (int i = 0; i < nb; ++i) lamd[i] = lam[2 * i];
    for (size_t r = 0; r < cr.size(); ++r) {
      const double s = sig[r], *H = &HH[r * nb];
      if (s != 0)
        for (int i = 0; i < nb; ++i) lamd[i] -= s * H[i];
    }
  }
  // residuals of all rows; returns their 1-norm
  double residuals(const double* X, vector<double>& f, vector<double>& g, vector<double>& c, vector<double>& h,
                   vector<double>& zq, vector<double>& cq, vector<double>& gq, vector<double>& csq) {
    flows(X, f, g);
    double s = 0, mx = 0;
    auto acc = [&](double r) {
      s += std::fabs(r);
      mx = std::max(mx, std::fabs(r));
    };
    c.resize(2 * nb);
    h.resize(2 * nl);
    zq.assign(6 * nz, 0.0);
    cq.resize(cr.size());
    gq.assign(ng, 0.0);
    for (int i = 0; i < nb; ++i) {
      const double v2 = X[oV + i] * X[oV + i];
      c[2 * i] = pd[i];
      c[2 * i + 1] = qd[i] - X[oB + i] * v2;
    }
    for (int k = 0; k < nl; ++k) {
      const int i = bi[k], j = bj[k];
      c[2 * i] += f[4 * k];
      c[2 * i + 1] += f[4 * k + 1];
      c[2 * j] += f[4 * k + 2];
      c[2 * j + 1] += f[4 * k + 3];
      double o_ = 0;
      for (int q = 0; q < nsg[k]; ++q) o_ += X[oSg + NQ * k + q];
      for (int d = 0; d < 2; ++d) {
        const double r = Abs(f[4 * k + 2 * d], f[4 * k + 2 * d + 1], 0.5 * ra[k]).a - lim0[k] - o_ + X[oRs + 2 * k + d];
        h[2 * k + d] = r;
        acc(r);
      }
    }
    for (int q = 0; q < ns; ++q) c[srow[q]] -= sgn[q] * X[oS + q];
    for (size_t q = 0; q < P.dc.size(); ++q) {
      c[2 * ls.iperm[P.dc[q].f]] += X[oD + q];
      c[2 * ls.iperm[P.dc[q].t]] -= X[oD + q];
    }
    for (auto& I : items) {
      const double* y = X + I.y0;
      for (int k = 0; k < I.m; ++k) {
        if (I.G[k][0] != 0) c[2 * I.bus] += I.G[k][0] * y[k];
        if (I.G[k][1] != 0) c[2 * I.bus + 1] += I.G[k][1] * y[k];
      }
      if (nz) {
        int q = 0;
        for (int z : P.bus[P.dev[I.j].bus].pz) {
          for (int k = 0; k < 6; ++k)
            if (I.ext[2 + 7 * q + k] >= 0) {
              double a = 0;
              for (int e = 0; e < I.m; ++e) a -= I.G[e][2 + 7 * q + k] * y[e];
              if (P.dev[I.j].pr == false && k != 3 && k != 5) a -= P.pz[z].s[k == 4 ? 1 : 0] * I.base;
              zq[6 * z + k] += a;
            }
          ++q;
        }
      }
    }
    if (nzb) {
      for (int z = 0; z < nz; ++z) {
        zq[6 * z] -= scons[z] * P.pz[z].s[0];
        zq[6 * z + 1] -= scons[z] * P.pz[z].s[0];
        zq[6 * z + 2] -= scons[z] * P.pz[z].s[0];
        zq[6 * z + 4] -= scons[z] * P.pz[z].s[1];
      }
      for (auto& q : szone)
        for (int k = 0; k < 5; ++k)
          if (k != 3) zq[6 * q.second + k] -= P.pz[q.second].s[k == 4 ? 1 : 0] * X[oS + q.first];
      for (int z = 0; z < nz; ++z)
        for (int k = 0; k < 6; ++k) {
          double& r = zq[6 * z + k];
          if (!haszone(z, k)) {
            r = 0;
            continue;
          }
          if (k == 1) r -= P.pz[z].s[2] * X[oM + z];
          if (k == 2) r -= (P.pz[z].s[2] + P.pz[z].s[3]) * X[oM + z];
          if (k == 3 || k == 5) r -= zreq[6 * z + k];
          r += X[oH + 6 * z + k] - X[oE + 6 * z + k];
          acc(r * 0.01);
        }
    }
    for (int i = 0; i < 2 * nb; ++i) acc(c[i]);
    csq.resize(cr.size());
    if (ng) {
      injections(X);
      for (int g_ = 0; g_ < ng; ++g_) gq[g_] = X[oW] - X[oG + g_];
      for (size_t r = 0; r < cr.size(); ++r) {
        cq[r] = row_value(cr[r], X, (int)r, f, nullptr) - cr[r].lim - X[oO + r] + X[oZ + r];
        acc(cq[r]);
        csq[r] = linear_flow(X, (int)r) - X[oP + r];
        acc(csq[r]);
        gq[cr[r].g] -= X[oO + r];
      }
      for (double r : gq) acc(r);
    }
    pr_ = mx;
    return s;
  }
  vector<double> scons;
  vector<std::pair<int, int>> szone;  // consumption of the zones outside the items: constant part, segments
  void zone_consumers() {
    scons.assign(nz, 0.0);
    szone.clear();
    if (!nzb) return;
    vector<char> it(P.dev.size(), 0);
    for (auto& I : items) it[I.j] = 1;
    for (int z = 0; z < nz; ++z)
      if (P.pz[z].s[0] > 0 || P.pz[z].s[1] > 0)
        for (int j : P.pz[z].dev)
          if (!P.dev[j].pr && !it[j]) scons[z] += sp->mode[j] ? sp->lo[j] : sp->fix[j];
    const int nd = (int)P.dev.size();
    for (int q = 0; q < ns; ++q)
      if (sdev[q] >= 0 && sdev[q] < nd && !P.dev[sdev[q]].pr)
        for (int z : P.bus[P.dev[sdev[q]].bus].pz)
          if (P.pz[z].s[0] > 0 || P.pz[z].s[1] > 0) szone.push_back({q, z});
  }
  double barrier(const double* X, const vector<double>& f) {
    double s = 0;
    for (int i = oV; i < n; ++i) s += cost[i] * X[i];
    if (!sp->pq.empty())
      for (auto& I : items)
        if (I.p == 0) {
          const double q = sp->pq[I.j];
          if (q > 0) {
            const double e = I.base + X[I.y0] - sp->pz[I.j];
            s += 0.5 * q * fs * e * e;
          }
        }
    if (!sp->flowcost.empty())
      for (int k = 0; k < nl; ++k) s += fs * sp->flowcost[id[k]] * 0.5 * (f[4 * k] - f[4 * k + 2]);
    LogSum l;
    for (int i : boxed) {
      if (lo[i] > -0.5 * INF) l(X[i] - lo[i]);
      if (hi[i] < 0.5 * INF) l(hi[i] - X[i]);
    }
    blog = l.value();
    bobj = s;
    return s - mu * blog;
  }
  double bobj = 0, blog = 0;
  // extra price that the reserve requirement puts on consumption of a zone's segment
  void prices_on_consumers() {
    sext.assign(ns, 0.0);
    for (auto& q : szone) {
      const int z = q.second;
      const Zone& Z = P.pz[z];
      double a = 0;
      for (int k = 0; k < 3; ++k)
        if (haszone(z, k)) a += Z.s[0] * zl[oE + 6 * z + k];
      if (haszone(z, 4)) a += Z.s[1] * zl[oE + 6 * z + 4];
      sext[q.first] += a;
    }
  }
  vector<double> sext;
  static constexpr int IX[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double rho_c = 0;  // share of the negative curvature of single branches that is taken out
  static void clip(
      const double* H,
      double* N) {  // N = minus the negative part of the symmetric 3x3 matrix H (packed as IX), by Jacobi rotations
    double A[3][3] = {{H[0], H[1], H[2]}, {H[1], H[3], H[4]}, {H[2], H[4], H[5]}},
           V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sw = 0; sw < 12; ++sw) {
      const double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]),
                   dg = std::fabs(A[0][0]) + std::fabs(A[1][1]) + std::fabs(A[2][2]);
      if (off <= 1e-12 * dg) break;
      for (int p = 0; p < 2; ++p)
        for (int q = p + 1; q < 3; ++q) {
          if (A[p][q] == 0) continue;
          const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]),
                       t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1),
                       s = t * c;
          for (int k = 0; k < 3; ++k) {
            const double a = A[k][p], b = A[k][q];
            A[k][p] = c * a - s * b;
            A[k][q] = s * a + c * b;
          }
          for (int k = 0; k < 3; ++k) {
            const double a = A[p][k], b = A[q][k];
            A[p][k] = c * a - s * b;
            A[q][k] = s * a + c * b;
          }
          for (int k = 0; k < 3; ++k) {
            const double a = V[k][p], b = V[k][q];
            V[k][p] = c * a - s * b;
            V[k][q] = s * a + c * b;
          }
        }
    }
    for (int q = 0; q < 6; ++q) N[q] = 0;
    for (int e = 0; e < 3; ++e)
      if (A[e][e] < 0)
        for (int q = 0; q < 6; ++q) N[q] -= A[e][e] * V[IX[q][0]][e] * V[IX[q][1]][e];
  }
  double smooth =
      0;  // > 0: pieces of the cost curves get the curvature of a supply curve averaged over this price range
  void assemble(double dw) {
    for (int i = 0; i < n; ++i) {
      il[i] = lo[i] > -0.5 * INF ? 1 / (x[i] - lo[i]) : 0;
      iu[i] = hi[i] < 0.5 * INF ? 1 / (hi[i] - x[i]) : 0;
      Sg[i] = zl[i] * il[i] + zu[i] * iu[i];
      gb[i] = mh[i] * iu[i] - ml[i] * il[i];
    }
    // offers far from their bounds have next to no curvature: a proximal term keeps their elimination accurate
    if (o.reg > 0) {
      for (int q = 0; q < ns; ++q)
        if (sdev[q] != -1) Sg[oS + q] += o.reg;
      for (int i = oI; i < oE; ++i) Sg[i] += o.reg;
    }
    // reduced cost of the piece: it includes what the rows of the device cost (headroom for reserves, largest output)
    if (smooth > 0) {
      auto bend = [&](int c, double d) {
        const double z = std::fabs(d) / smooth;
        Sg[c] = 1 / ((z < 2 ? hi[c] * (2 - z) / (4 * smooth) : 0) + 1e-7);
      };
      for (int q = 0; q < ns; ++q)
        if (sdev[q] >= 0 && sdev[q] < (int)P.dev.size())
          bend(oS + q, cost[oS + q] + sext[q] - sgn[q] * lamd[srow[q] >> 1]);
      for (auto& I : items)
        for (int b = I.b0; b < I.b1; ++b) bend(b, zl[b] - zu[b]);
    }
    const int nr = (int)cr.size();
    device_prices();
    Bm.assign((size_t)nB * nB, 0.0);
    Br.assign(nB, 0.0);
    clear_border();
    hneg = 0;
    H3.assign(6 * nl, 0.0);
    r3.assign(3 * nl, 0.0);
    rtrue.assign(3 * nl, 0.0);
    nuv.resize(4 * nl);
    Wt.resize(3 * nl);
    rho.resize(2 * nl);
    aa.resize(6 * nl);
    cW.resize(nr);
    crho.resize(nr);
    cB.resize(nr);
    ca.assign(6 * nr, 0.0);
    cX.assign(9 * nr, 0.0);
    for (int k = 0; k < nl; ++k) {
      const int i = bi[k], j = bj[k];
      double* nu = &nuv[4 * k];
      nu[0] = lam[2 * i];
      nu[1] = lam[2 * i + 1];
      nu[2] = lam[2 * j];
      nu[3] = lam[2 * j + 1];
      if (!sp->flowcost.empty()) {
        const double c = 0.5 * fs * sp->flowcost[id[k]];
        nu[0] += c;
        nu[2] -= c;
      }
    }
    // outage rows: overload, slack and the flow itself are eliminated, the price of the flow stays
    rP.assign(5 * nr, 0.0);
    for (int r = 0; r < nr; ++r) {
      const Row& R = cr[r];
      double u[6];
      row_value(R, x.data(), r, F, u);
      const double y = zl[oZ + r], z = zl[oO + r], Ar = x[oZ + r] / y, Bz = x[oO + r] / z, W = 1 / (Ar + Bz + 1e-12),
                   ey = cost[oO + r] + zl[oG + R.g] - y;  // ey: price left for the overload
      const double rr = cf[r] + ml[oZ + r] / y - x[oZ + r] - (ml[oO + r] / z - x[oO + r]) + Bz * (ey - z);
      cW[r] = W;
      crho[r] = rr;
      cB[r] = Bz;
      const double* gq = &Gd[12 * R.l + 3 + 6 * R.side];
      const double Mpp = y * (u[2] + u[3] * u[4] * u[4]) + W * u[0] * u[0] + 1e-7,
                   Mpq = y * u[3] * u[4] * u[5] + W * u[0] * u[1],
                   Mqq = y * (u[2] + u[3] * u[5] * u[5]) + W * u[1] * u[1], im = 1 / Mpp,
                   gp = y * u[0] + W * rr * u[0] - sig[r], wb = W * Bz;
      const double hq = Mqq - Mpq * Mpq * im, qs = Mpq * im, qg = wb * (u[1] - u[0] * qs);
      double *Hl = &H3[6 * R.l], *a = &ca[6 * r];
      for (int q = 0; q < 6; ++q) Hl[q] += hq * gq[IX[q][0]] * gq[IX[q][1]];
      for (int c = 0; c < 3; ++c) {
        a[c] = gq[c];
        r3[3 * R.l + c] += (W * rr * u[1] - qs * gp) * gq[c];
      }
      nuv[4 * R.l + 1 + 2 * R.side] += y * u[1];
      double* p = &rP[5 * r];
      p[0] = im;
      p[1] = Mpq;
      p[2] = wb * u[0];
      p[3] = gp;
      p[4] = u[1] * W;
      a[3] = u[0];
      a[4] = qs;
      a[5] = qg;
      const int col = cG + R.g, cs_ = cS + r;
      Bm[(size_t)cs_ * nB + cs_] -= im;
      Bm[(size_t)cs_ * nB + col] += p[2] * im;
      Bm[(size_t)col * nB + cs_] += p[2] * im;
      Br[cs_] += cs[r] + gp * im;
      Bm[(size_t)col * nB + col] += -Bz + Bz * Bz * W - p[2] * p[2] * im;
      Br[col] +=
          (ml[oO + r] / z - x[oO + r]) - Bz * (ey - z) + Bz * W * rr - p[2] * gp * im;  // residual form: rhs = -Br
    }
    if (ng) {
      const int cw = cWm;
      for (int g = 0; g < ng; ++g) {
        const int c = cG + g;
        const double pi = zl[oG + g], t = x[oG + g];
        Bm[(size_t)c * nB + c] -= t / pi;
        Bm[(size_t)c * nB + cw] = Bm[(size_t)cw * nB + c] = -1;
        Br[c] += -(gr[g]) + (ml[oG + g] / pi - t);
      }
      double s = cost[oW] + gb[oW];
      for (int g = 0; g < ng; ++g) s -= zl[oG + g];
      Bm[(size_t)cw * nB + cw] = Sg[oW];
      Br[cw] = s;
    }
    std::memset(Ke.p, 0, sizeof(double) * 16 * (size_t)ne);
    std::memset(Kd.p, 0, sizeof(double) * 16 * (size_t)nb);
    std::memset(rhs.p, 0, sizeof(double) * 4 * (size_t)nb);
    // branches
    const int nc = (int)cbr.size();
    ccol.assign(nc, {});
    vector<double> cphi(nc, 0.0);
    for (int r = 0; r < nr; ++r)
      for (auto& e : cr[r].phi) cphi[e.first] += sig[r] * e.second;
    cE.resize(7 * nc);
    cg.resize(nc);
    cH.resize(nc);
    jac.resize(nl);
    for (int k = 0; k < nl; ++k) {
      const int i = bi[k], j = bj[k];
      const double *f = &F[4 * k], *g = &Gd[12 * k], *nu = &nuv[4 * k];
      double *H = &H3[6 * k], *r = &r3[3 * k], *rt = &rtrue[3 * k];
      const double ta_ = tau(x.data(), k), it = 1 / ta_, u = x[oV + i] * it, w = x[oV + j];
      double n4[4] = {nu[0], nu[1], nu[2], nu[3]};
      double D = 0, E = 0;
      const double yy = zl[oRs + 2 * k] + zl[oRs + 2 * k + 1];
      for (int q = 0; q < nsg[k]; ++q) {
        const int s = oSg + NQ * k + q;
        D += 1 / Sg[s];
        E += (cost[s] - yy + gb[s]) / Sg[s];
      }
      double a[2][3];
      for (int d = 0; d < 2; ++d) {
        const double *fd = f + 2 * d, *gp = g + 6 * d, *gq = gp + 3;
        const Abs ab(fd[0], fd[1], 0.5 * ra[k]);
        const double ux = fd[0] * ab.k, uy = fd[1] * ab.k, y = zl[oRs + 2 * k + d],
                     M0 = y * (ab.k + ab.e * fd[0] * fd[0]), M1 = y * ab.e * fd[0] * fd[1],
                     M3 = y * (ab.k + ab.e * fd[1] * fd[1]);
        for (int c = 0; c < 3; ++c) a[d][c] = ux * gp[c] + uy * gq[c];
        n4[2 * d] += y * ux;
        n4[2 * d + 1] += y * uy;
        rho[2 * k + d] = rh[2 * k + d] + ml[oRs + 2 * k + d] / y - x[oRs + 2 * k + d] + E;
        for (int q = 0; q < 6; ++q) {
          const int c = IX[q][0], e = IX[q][1];
          H[q] += gp[c] * (M0 * gp[e] + M1 * gq[e]) + gq[c] * (M1 * gp[e] + M3 * gq[e]);
        }
      }
      {
        const double b0 = x[oRs + 2 * k] / zl[oRs + 2 * k] + 1e-12,
                     b1 = x[oRs + 2 * k + 1] / zl[oRs + 2 * k + 1] + 1e-12, det = D * (b0 + b1) + b0 * b1, wd = D / det,
                     w0 = b1 / det, w1 = b0 / det;
        Wt[3 * k] = wd;
        Wt[3 * k + 1] = w0;
        Wt[3 * k + 2] = w1;
        const double r0 = rho[2 * k], r1_ = rho[2 * k + 1], e0 = wd * (r0 - r1_) + w0 * r0,
                     e1 = wd * (r1_ - r0) +
                          w1 * r1_;  // both ends share the overload: written without the difference of large numbers
        double ad_[3];
        for (int c = 0; c < 3; ++c) ad_[c] = a[0][c] - a[1][c];
        for (int q = 0; q < 6; ++q) {
          const int c = IX[q][0], e = IX[q][1];
          H[q] += w0 * a[0][c] * a[0][e] + w1 * a[1][c] * a[1][e] + wd * ad_[c] * ad_[e];
        }
        for (int c = 0; c < 3; ++c) r[c] += a[0][c] * e0 + a[1][c] * e1;
        std::memcpy(&aa[6 * k], a, sizeof a);
      }
      const double X = (n4[0] * (g[2]) + n4[1] * g[5]) * w + (n4[2] * g[7] + n4[3] * g[10]) * u,
                   Y = n4[0] * g[0] + n4[1] * g[3] + n4[2] * g[6] +
                       n4[3] * g[9];  // g[2], g[5]: y / w for the from side
      H[0] -= X;
      H[1] += Y / u;
      H[2] += Y / w;
      H[4] += X / (u * w);
      H[3] += 2 * (n4[0] * A[0][k] + n4[1] * A[1][k]);
      H[5] += 2 * (n4[2] * A[2][k] + n4[3] * A[3][k]);
      for (int c = 0; c < 3; ++c) {
        rt[c] = n4[0] * g[c] + n4[1] * g[3 + c] + n4[2] * g[6 + c] + n4[3] * g[9 + c];
        r[c] += rt[c];
      }
      if (rho_c > 0) {
        double N[6];
        clip(H, N);
        for (int q = 0; q < 6; ++q) H[q] += rho_c * N[q];
      }
      double h[6] = {H[0], H[1] * it, H[2], H[3] * it * it, H[4] * it, H[5]}, rr[3] = {r[0], r[1] * it, r[2]}, G[4][3],
             Lm[10] = {}, rl[4] = {};
      for (int q = 0; q < 4; ++q) {
        G[q][0] = g[3 * q];
        G[q][1] = g[3 * q + 1] * it;
        G[q][2] = g[3 * q + 2];
      }
      if (const int c = ctl[k]; c >= 0) {
        double* e = &cE[7 * c];
        double hc, gc;
        const double du = -u * it;
        if (ctype[c] == 1) {
          e[0] = H[1] * du;
          const double rk = rt[1] * it * it * (1 - rho_c);
          e[1] = H[3] * du * it - rk;
          e[2] = H[4] * du;
          hc = H[3] * du * du + rk * 2 * u;
          gc = r[1] * du;
          for (int q = 0; q < 4; ++q) e[3 + q] = g[3 * q + 1] * du;
        } else {
          e[0] = -H[0];
          e[1] = -H[1] * it;
          e[2] = -H[2];
          hc = H[0];
          gc = -r[0];
          for (int q = 0; q < 4; ++q) e[3 + q] = -g[3 * q];
        }
        // a negative pivot is as good as a positive one if it is counted
        hc += Sg[oC + c];
        gc += gb[oC + c] + cost[oC + c] + cphi[c];
        hc += dw;
        if (const double q = 1e-3 * std::fabs(hc) + 1e-6; hc < q) {
          if (hc < -1e-2)
            ++hneg;
          else
            hc = q;
        }
        cH[c] = hc;
        cg[c] = gc;
        const double ih = 1 / hc;
        for (int q = 0; q < 6; ++q) h[q] -= e[IX[q][0]] * e[IX[q][1]] * ih;
        for (int q = 0; q < 4; ++q) {
          for (int v = 0; v < 3; ++v) G[q][v] -= e[3 + q] * e[v] * ih;
          rl[q] -= e[3 + q] * gc * ih;
        }
        int z = 0;
        for (int p = 0; p < 4; ++p)
          for (int q = p; q < 4; ++q, ++z) Lm[z] = -e[3 + p] * e[3 + q] * ih;
        for (int v = 0; v < 3; ++v) rr[v] -= e[v] * gc * ih;
      }
      double *Ki = Kd.p + 16 * (size_t)i, *Kj = Kd.p + 16 * (size_t)j, *Ri = rhs.p + 4 * (size_t)i,
             *Rj = rhs.p + 4 * (size_t)j;  // lower triangles only: (r, c) at r + 4 c
      Ki[0] += h[0];
      Ki[1] += h[1];
      Ki[5] += h[3];
      Ki[2] += G[0][0];
      Ki[3] += G[1][0];
      Ki[6] += G[0][1];
      Ki[7] += G[1][1];
      Ki[10] += Lm[0];
      Ki[11] += Lm[1];
      Ki[15] += Lm[4];
      Kj[0] += h[0];
      Kj[1] -= h[2];
      Kj[5] += h[5];
      Kj[2] -= G[2][0];
      Kj[3] -= G[3][0];
      Kj[6] += G[2][2];
      Kj[7] += G[3][2];
      Kj[10] += Lm[7];
      Kj[11] += Lm[8];
      Kj[15] += Lm[9];
      Ri[0] += rr[0];
      Ri[1] += rr[1];
      Ri[2] += rl[0];
      Ri[3] += rl[1];
      Rj[0] -= rr[0];
      Rj[1] += rr[2];
      Rj[2] += rl[2];
      Rj[3] += rl[3];
      const double M[16] = {-h[0],   -h[1],   -G[0][0], -G[1][0], h[2],    h[4],    G[0][2], G[1][2],
                            G[2][0], G[2][1], Lm[2],    Lm[5],    G[3][0], G[3][1], Lm[3],   Lm[6]};
      double* T = Ke.p + 16 * (size_t)be[k];
      if (flip[k])
        for (int q = 0; q < 16; ++q) T[q] += M[q];
      else
        for (int c = 0; c < 4; ++c)
          for (int q = 0; q < 4; ++q) T[c + 4 * q] += M[q + 4 * c];
    }
    for (int r = 0; r < nr; ++r) {  // reactive part of the rows, in their own column and that of the group
      const Row& R = cr[r];
      const double it = 1 / tau(x.data(), R.l), *a = &ca[6 * r];
      const int i = bi[R.l], j = bj[R.l];
      for (int w = 0; w < 2; ++w) {
        const int E = w ? cG + R.g : cS + r;
        const double f = a[4 + w];
        put(E, 4 * i, f * a[0]);
        put(E, 4 * j, -f * a[0]);
        put(E, 4 * i + 1, f * a[1] * it);
        put(E, 4 * j + 1, f * a[2]);
        if (const int c = ctl[R.l]; c >= 0)
          control_column(c, w ? cG + R.g : cS + r, f * (ctype[c] == 1 ? -a[1] * x[oV + i] * it * it : -a[0]));
      }
      for (auto& e : R.phi) control_column(e.first, cS + r, e.second);
    }
    for (int c = 0; c < nc; ++c)
      if (ccol[c].size()) {
        const int k = cbr[c], i = bi[k], j = bj[k];
        const double* e = &cE[7 * c];
        const double ih = 1 / cH[c];
        for (auto& p : ccol[c]) {
          const double f = -p.second * ih;
          const int E = p.first;
          put(E, 4 * i, f * e[0]);
          put(E, 4 * j, -f * e[0]);
          put(E, 4 * i + 1, f * e[1]);
          put(E, 4 * j + 1, f * e[2]);
          put(E, 4 * i + 2, f * e[3]);
          put(E, 4 * i + 3, f * e[4]);
          put(E, 4 * j + 2, f * e[5]);
          put(E, 4 * j + 3, f * e[6]);
          Br[p.first] += f * cg[c];
          for (auto& q : ccol[c]) Bm[(size_t)p.first * nB + q.first] += f * q.second;
        }
      }
    // buses and segments
    prices_on_consumers();
    if (nr || frozen)
      Dd.assign(3 * nb,
                0.0);  // Dd: what the devices add at the balance rows of a bus: (P, P), (Q, P), right-hand side of P
    for (int i = 0; i < nb; ++i) {
      double* K = Kd.p + 16 * (size_t)i;
      double* R = rhs.p + 4 * (size_t)i;
      const double v = x[oV + i], lq = lam[2 * i + 1], b = x[oB + i];
      K[0] += dw;
      K[5] += dw + Sg[oV + i] - 2 * b * lq + (vfix[i] ? 1e13 : 0);
      if (rho_c > 0 && !bfree[i]) K[5] += rho_c * std::max(0.0, 2 * b * lq - Sg[oV + i]);
      K[7] -= 2 * b * v;
      R[1] += gb[oV + i] - 2 * v * b * lq;
      R[2] += cb[2 * i];
      R[3] += cb[2 * i + 1];
      if (bfree[i]) {
        const double sg = Sg[oB + i], v2 = v * v, rb = -lq * v2 + gb[oB + i], q = 2 * v * lq;
        K[5] -= q * q / sg;
        if (rho_c > 0) K[5] += rho_c * std::max(0.0, q * q / sg + 2 * b * lq - Sg[oV + i]);
        K[7] -= v2 * q / sg;
        K[15] -= v2 * v2 / sg;
        R[1] += q * rb / sg;
        R[3] += v2 * rb / sg;
      }
      for (int s = 0; s < 2; ++s) {
        double D = 0, E = 0;
        for (int q = sbeg[2 * i + s]; q < sbeg[2 * i + s + 1]; ++q) {
          const int c = oS + q;
          const bool dev = !s && sdev[q] != -1;
          const double is = 1 / Sg[c],
                       e = (sgn[q] * (cost[c] + sext[q] + gb[c]) - (dev ? lamd[i] : lam[2 * i + s])) * is;
          D += is;
          E += e;
          if (dev && (nr || frozen)) {
            Dd[3 * i] -= is;
            Dd[3 * i + 2] += e;
          }
        }
        K[s ? 15 : 10] -= D;
        R[2 + s] += E;
      }
    }
    for (size_t h = 0; h < P.dc.size(); ++h) {
      const int a = ls.iperm[P.dc[h].f], b = ls.iperm[P.dc[h].t];
      const double D = 1 / Sg[oD + h], g = (lamd[a] - lamd[b] + cost[oD + h] + gb[oD + h]) * D;
      for (int r = 0; r < nr; ++r) {
        const double hr = HH[(size_t)r * nb + a] - HH[(size_t)r * nb + b];
        put(cS + r, 4 * a + 2, D * hr);
        put(cS + r, 4 * b + 2, -D * hr);
        Br[cS + r] += hr * g;
        for (int q = 0; q < nr; ++q)
          Bm[(size_t)(cS + r) * nB + cS + q] -= D * hr * (HH[(size_t)q * nb + a] - HH[(size_t)q * nb + b]);
      }
      Kd[16 * (size_t)a + 10] -= D;
      Kd[16 * (size_t)b + 10] -= D;
      Ke[16 * (size_t)emap.at(key(P.dc[h].f, P.dc[h].t)) + 10] += D;
      rhs[4 * (size_t)a + 2] -= g;
      rhs[4 * (size_t)b + 2] += g;
    }
    // consumption outside the items counts in the reserve rows
    for (size_t e = 0; e < szone.size();) {
      const int q = szone[e].first, c = oS + q, i = srow[q] >> 1;
      int nc = 0, col[32];
      double co[32];
      for (; e < szone.size() && szone[e].first == q; ++e)
        for (int k = 0; k < 5; ++k)
          if (k != 3 && nc < 32)
            if (const int a = zcol[7 * szone[e].second + k]; a >= 0) {
              col[nc] = a;
              co[nc++] = P.pz[szone[e].second].s[k == 4 ? 1 : 0];
            }
      const double is = 1 / Sg[c], g = cost[c] + sext[q] + gb[c] - sgn[q] * lamd[i];
      for (int a = 0; a < nc; ++a) {
        ep[col[a]].push_back({i, sgn[q] * co[a] * is, 0});
        Br[col[a]] -= co[a] * g * is;
        for (int b = 0; b < nc; ++b) Bm[(size_t)col[a] * nB + col[b]] -= co[a] * co[b] * is;
      }
    }
    // items
    tight.clear();
    tight0.assign(items.size() + 1, 0);
    IL.resize(items.size() * NV * NV);
    IY.resize(items.size() * NV);
    IG.resize(items.size() * NV * 16);
    gvec.resize(items.size() * NV);
    for (size_t e = 0; e < items.size(); ++e) {
      const Item& I = items[e];
      const int m = I.m, nx = I.next;
      double H[NV * NV] = {}, g[NV], *Lf = &IL[NV * NV * e], *Y = &IY[NV * e], *Z = &IG[NV * 16 * e];
      const int nmr = I.mrow ? (nx - 2) / 7 : 0;
      for (int k = 0; k < m; ++k) {
        const int c = I.y0 + k;
        H[k * m + k] = Sg[c] + 1e-12;
        g[k] = cost[c] + gb[c];
      }
      if (I.p == 0) {
        double D = 0, R = 0;
        for (int b = I.b0; b < I.b1; ++b) {
          const double is = 1 / Sg[b];
          D += is;
          R += (cost[b] + gb[b]) * is;
        }
        H[0] += 1 / D;
        g[0] += R / D;
        if (!sp->pq.empty() && sp->pq[I.j] > 0) {
          const double q = sp->pq[I.j] * fs;
          H[0] += q;
          g[0] += q * (I.base + x[I.y0] - sp->pz[I.j]);
        }
      }
      // Rows at their limit have weights so large that they would wipe out the curvature of the other directions: they
      // stay as unknowns of the block.
      double least = 1e300;
      for (int k = 0; k < m; ++k) least = std::min(least, H[k * m + k]);
      const double wmax = o.tight * least;
      int nt = 0, tr[24];
      for (int r = 0; r < I.nr + nmr; ++r)
        if (Sg[I.s0 + r] > wmax && (r < I.nr || I.ext[2 + 7 * (r - I.nr) + 6] >= 0)) tr[nt++] = r;
      const auto out_ = [&](int r) {
        for (int q = 0; q < nt; ++q)
          if (tr[q] == r) return true;
        return false;
      };
      for (int r = 0; r < I.nr; ++r) {
        if (nt && out_(r)) continue;
        const double w = Sg[I.s0 + r], q = -gb[I.s0 + r], *a = I.a[r];
        for (int k = 0; k < m; ++k)
          if (a[k] != 0) {
            g[k] += a[k] * q;
            for (int c = 0; c <= k; ++c) H[k * m + c] += w * a[k] * a[c];
          }
      }
      double Gx[NV][16];
      for (int k = 0; k < m; ++k)
        for (int c = 0; c < nx; ++c) Gx[k][c] = I.G[k][c];
      for (int q = 0; q < nmr; ++q) {
        const int col = I.ext[2 + 7 * q + 6];
        if (col < 0 || (nt && out_(I.nr + q))) continue;
        const double w = Sg[I.s0 + I.nr + q], b = -gb[I.s0 + I.nr + q];
        H[0] += w;
        g[0] += b;
        Gx[0][2 + 7 * q + 6] = -w;
        Bm[(size_t)col * nB + col] += w;
        Br[col] -= b;
      }
      const double lb[2] = {lamd[I.bus], lam[2 * I.bus + 1]};
      for (int k = 0; k < m; ++k) {
        g[k] += Gx[k][0] * lb[0] + Gx[k][1] * lb[1];
        for (int c = 2; c < nx; ++c)
          if ((c - 2) % 7 != 6 && I.ext[c] >= 0) g[k] += Gx[k][c] * border_dual(I.ext[c]);
      }
      double SS[16][16], sr[16];
      if (nt) {
        constexpr int W = 17;
        const int N = m + nt;
        double A[NV + 24][NV + 24], B[NV + 24][W], G2[24][16] = {};
        for (int k = 0; k < m; ++k) {
          for (int c = 0; c <= k; ++c) A[k][c] = A[c][k] = H[k * m + c];
          for (int c = 0; c < nx; ++c) B[k][c] = Gx[k][c];
          B[k][nx] = g[k];
        }
        for (int q = 0; q < nt; ++q) {
          const int r = tr[q], i = I.s0 + r;
          const double iw = 1 / Sg[i];
          for (int k = 0; k < m; ++k) A[k][m + q] = A[m + q][k] = r < I.nr ? I.a[r][k] : k == 0;
          for (int c = 0; c < nt; ++c) A[m + q][m + c] = q == c ? -iw : 0;
          if (r >= I.nr) G2[q][2 + 7 * (r - I.nr) + 6] = -1;
          for (int c = 0; c < nx; ++c) B[m + q][c] = G2[q][c];
          B[m + q][nx] = -gb[i] * iw;
        }
        for (int k = 0; k < N; ++k) {
          int p = k;
          for (int q = k + 1; q < N; ++q)
            if (std::fabs(A[q][k]) > std::fabs(A[p][k])) p = q;
          if (p != k) {
            for (int c = k; c < N; ++c) std::swap(A[p][c], A[k][c]);
            for (int c = 0; c <= nx; ++c) std::swap(B[p][c], B[k][c]);
          }
          const double d = A[k][k] != 0 ? 1 / A[k][k] : 0;
          for (int q = k + 1; q < N; ++q) {
            const double f = A[q][k] * d;
            if (f == 0) continue;
            for (int c = k + 1; c < N; ++c) A[q][c] -= f * A[k][c];
            for (int c = 0; c <= nx; ++c) B[q][c] -= f * B[k][c];
          }
          A[k][k] = d;
        }
        for (int k = N - 1; k >= 0; --k) {
          for (int q = k + 1; q < N; ++q)
            if (const double f = A[k][q]; f != 0)
              for (int c = 0; c <= nx; ++c) B[k][c] -= f * B[q][c];
          for (int c = 0; c <= nx; ++c) B[k][c] *= A[k][k];
        }
        for (int c = 0; c < nx; ++c) {
          sr[c] = 0;
          for (int k = 0; k < m; ++k) sr[c] += Gx[k][c] * B[k][nx];
          for (int q = 0; q < nt; ++q) sr[c] += G2[q][c] * B[m + q][nx];
          for (int d = 0; d <= c; ++d) {
            double s = 0;
            for (int k = 0; k < m; ++k) s += Gx[k][c] * B[k][d] + Gx[k][d] * B[k][c];
            for (int q = 0; q < nt; ++q) s += G2[q][c] * B[m + q][d] + G2[q][d] * B[m + q][c];
            SS[c][d] = 0.5 * s;
          }
        }
        for (int k = 0; k < m; ++k) {
          Y[k] = B[k][nx];
          for (int c = 0; c < nx; ++c) Z[k * 16 + c] = B[k][c];
        }
        for (int q = 0; q < nt; ++q) {
          Tight T;
          T.r = tr[q];
          T.g = B[m + q][nx];
          for (int c = 0; c < nx; ++c) T.G[c] = B[m + q][c];
          tight.push_back(T);
        }
      } else {
        // diagonal stored inverted
        for (int k = 0; k < m; ++k) {
          for (int c = 0; c <= k; ++c) {
            double s = H[k * m + c];
            for (int q = 0; q < c; ++q) s -= Lf[k * m + q] * Lf[c * m + q];
            Lf[k * m + c] = c == k ? 1 / std::sqrt(std::max(s, 1e-14)) : s * Lf[c * m + c];
          }
          double s = g[k];
          for (int q = 0; q < k; ++q) s -= Lf[k * m + q] * Y[q];
          Y[k] = s * Lf[k * m + k];
          for (int c = 0; c < nx; ++c) {
            double v = Gx[k][c];
            for (int q = 0; q < k; ++q) v -= Lf[k * m + q] * Z[q * 16 + c];
            Z[k * 16 + c] = v * Lf[k * m + k];
          }
        }
        for (int c = 0; c < nx; ++c) {
          sr[c] = 0;
          for (int k = 0; k < m; ++k) sr[c] += Z[k * 16 + c] * Y[k];
          for (int d = 0; d <= c; ++d) {
            double s = 0;
            for (int k = 0; k < m; ++k) s += Z[k * 16 + c] * Z[k * 16 + d];
            SS[c][d] = s;
          }
        }
      }
      tight0[e + 1] = (int)tight.size();
      double *K = Kd.p + 16 * (size_t)I.bus, *R = rhs.p + 4 * (size_t)I.bus;
      K[10] -= SS[0][0];
      K[11] -= SS[1][0];
      K[15] -= SS[1][1];
      R[2] -= sr[0];
      R[3] -= sr[1];
      if (nr || frozen) {
        double* d = &Dd[3 * I.bus];
        d[0] -= SS[0][0];
        d[1] -= SS[1][0];
        d[2] -= sr[0];
      }
      for (int c = 2; c < nx; ++c) {
        const int col = I.ext[c];
        if (col < 0) continue;
        ep[col].push_back({I.bus, -SS[c][0], -SS[c][1]});
        Br[col] -= sr[c];
        for (int d = 2; d <= c; ++d) {
          const int c2 = I.ext[d];
          if (c2 < 0) continue;
          Bm[(size_t)col * nB + c2] -= SS[c][d];
          if (c2 != col) Bm[(size_t)c2 * nB + col] -= SS[c][d];
        }
      }
    }
    // what the outage prices do at the devices, kept as a product: rows of HH at the buses with devices, times D0, D1
    if (nr) {
      if (dbus.empty() || (int)hrow.size() != nr) {
        dbus.clear();
        vector<char> has(nb, 0);
        for (int i = 0; i < nb; ++i) has[i] = Dd[3 * i] != 0 || Dd[3 * i + 1] != 0 || Dd[3 * i + 2] != 0;
        for (auto& I : items) has[I.bus] = 1;
        for (auto& v : ep)
          for (auto& e : v) has[e.bus] = 1;
        for (int i = 0; i < nb; ++i)
          if (has[i]) dbus.push_back(i);
        hrow.assign(nr, 0);
        nD = (int)dbus.size();
        Hc.resize((size_t)nr * nD);
        for (int r = 0; r < nr; ++r)
          for (int q = 0; q < nD; ++q) Hc[(size_t)r * nD + q] = HH[(size_t)r * nb + dbus[q]];
      }
      D0.resize(nD);
      D1.resize(nD);
      vector<double> d2(nD);
      for (int q = 0; q < nD; ++q) {
        const double* d = &Dd[3 * dbus[q]];
        D0[q] = d[0];
        D1[q] = d[1];
        d2[q] = d[2];
      }
      for (int r = 0; r < nr; ++r) {
        const double* H = &Hc[(size_t)r * nD];
        double s = 0;
        for (int q = 0; q < nD; ++q) s += H[q] * d2[q];
        Br[cS + r] -= s;
      }
    }
    // reserve rows
    for (int z = 0; z < nz; ++z) {
      const Zone& Z = P.pz[z];
      for (int k = 0; k < 6; ++k)
        if (const int c = zcol[7 * z + k]; c >= 0) {
          const int e = oE + 6 * z + k, h = oH + 6 * z + k;
          const double pi = zl[e], zh = zl[h];
          Bm[(size_t)c * nB + c] -= x[h] / zh + x[e] / pi + o.regd;
          Br[c] += -zr[6 * z + k] - (ml[h] / zh - x[h]) + (x[h] / zh) * (cost[h] - pi - zh) + (ml[e] / pi - x[e]);
        }
      if (const int c = zcol[7 * z + 6]; c >= 0) {
        const double s1 = Z.s[2], s2 = Z.s[2] + Z.s[3];
        Br[c] += gb[oM + z];
        Bm[(size_t)c * nB + c] += Sg[oM + z];
        if (const int a = zcol[7 * z + 1]; a >= 0) {
          Bm[(size_t)c * nB + a] += s1;
          Bm[(size_t)a * nB + c] += s1;
          Br[c] += s1 * zl[oE + 6 * z + 1];
        }
        if (const int a = zcol[7 * z + 2]; a >= 0) {
          Bm[(size_t)c * nB + a] += s2;
          Bm[(size_t)a * nB + c] += s2;
          Br[c] += s2 * zl[oE + 6 * z + 2];
        }
      }
    }
    // reference angle, symmetric tiles, right-hand side
    {
      double* K = Kd.p + 16 * (size_t)ref;
      K[0] = 1;
      K[1] = K[2] = K[3] = 0;
      rhs[4 * (size_t)ref] = 0;
      for (int a = kadj0[ref]; a < kadj0[ref + 1]; ++a) {
        double* T = Ke.p + 16 * (size_t)(kadj[a] >> 1);
        if (kadj[a] & 1)
          T[0] = T[4] = T[8] = T[12] = 0;
        else
          T[0] = T[1] = T[2] = T[3] = 0;
      }
    }
    double dual = 0;
    for (int i = 0; i < nb; ++i) {
      double* K = Kd.p + 16 * (size_t)i;
      K[4] = K[1];
      K[8] = K[2];
      K[12] = K[3];
      K[9] = K[6];
      K[13] = K[7];
      K[14] = K[11];
      double* R = rhs.p + 4 * (size_t)i;
      dual = std::max({dual, std::fabs(R[0]), std::fabs(R[1])});
      for (int q = 0; q < 4; ++q) R[q] = -R[q];
    }
    for (double& r : Br) r = -r;
  }
  // Border columns: single entries, entries at both balance rows of a bus from the items, and for the outage prices the
  // product with Hc
  struct Ent {
    int row;
    double v;
  };
  struct Pq {
    int bus;
    double a, b;
  };
  vector<vector<Ent>> eg;
  vector<vector<Pq>> ep;
  vector<int> dbus;
  vector<char> hrow;
  int nD = 0;
  vector<double> Hc, D0, D1;
  void put(int c, int row, double v) {
    if (row != 4 * ref) eg[c].push_back({row, v});
  }
  int hneg = 0;
  void clear_border() {
    eg.resize(nB);
    ep.resize(nB);
    for (auto& v : eg) v.clear();
    for (auto& v : ep) v.clear();
  }
  vector<vector<std::pair<int, double>>> ccol;
  void control_column(int c, int col, double v) {
    for (auto& p : ccol[c])
      if (p.first == col) {
        p.second += v;
        return;
      }
    ccol[c].push_back({col, v});
  }
  vector<double> rtrue, nuv, aa, cW, crho, cB, ca, cX, gvec;
  vector<int> jac;
  vector<int> bvar;
  double border_dual(int c) const { return zl[bvar[c]]; }
  void border_map() {
    dbus.clear();
    bvar.assign(nB, -1);
    for (int z = 0; z < nz; ++z) {
      for (int k = 0; k < 6; ++k)
        if (zcol[7 * z + k] >= 0) bvar[zcol[7 * z + k]] = oE + 6 * z + k;
      if (zcol[7 * z + 6] >= 0) bvar[zcol[7 * z + 6]] = oM + z;
    }
  }
  void kmul(const double* y, const double* bb, double* r) const {  // r = bb - K y
    for (int i = 0; i < nb; ++i) {
      const double* K = Kd.p + 16 * (size_t)i;
      for (int q = 0; q < 4; ++q)
        r[4 * i + q] = bb[4 * i + q] -
                       (K[q] * y[4 * i] + K[q + 4] * y[4 * i + 1] + K[q + 8] * y[4 * i + 2] + K[q + 12] * y[4 * i + 3]);
    }
    for (int e = 0; e < ne; ++e) {
      const double* E = Ke.p + 16 * (size_t)e;
      const double *a = y + 4 * (size_t)eL[e], *b = y + 4 * (size_t)eH[e];
      double *ra_ = r + 4 * (size_t)eL[e], *rb = r + 4 * (size_t)eH[e];
      for (int c = 0; c < 4; ++c)
        for (int q = 0; q < 4; ++q) {
          rb[q] -= E[q + 4 * c] * a[c];
          ra_[c] -= E[q + 4 * c] * b[q];
        }
    }
  }
  // Columns that hardly react through the grid are left out of the solves (act = 0); the refinement of the system makes
  // up for it.
  bool full = false;
  vector<char> act;
  int recheck = 0;
  long ncol = 0;
  void rate_columns() {
    if (full) return;
    if (recheck == 5)
      for (int c = 0; c < nB; ++c) {
        const double s = Sc[(size_t)c * nB + c], k = Bm[(size_t)c * nB + c] - s;
        act[c] = std::fabs(k) > o.weak * std::fabs(s);
      }
    else
      for (int a = 0; a < nB; ++a)
        for (int b = 0; b < nB; ++b)
          if (act[a] && !act[b]) Sc[(size_t)a * nB + b] = Sc[(size_t)b * nB + a];
  }
  // Schur complement of the border, eight columns at a time: solve for them, then multiply with the sparse rows. keep:
  // also store the prices X2 = (K^-1 E) at the active balance rows
  void schur(bool keep = false) {
    const size_t N = 4 * (size_t)nb;
    constexpr int W = 8;
    mrhs.resize(N * W);
    Sc.resize((size_t)nB * nB);
    const int nr = (int)cr.size();
    if (keep) X2.assign((size_t)nB * nb, 0.0);
    if (keep || (int)act.size() != nB || --recheck < 0) {
      act.assign(nB, 1);
      recheck = 5;
    }
    vector<int> ac;
    for (int c = 0; c < nB; ++c)
      if (act[c]) ac.push_back(c);
    const int na = (int)ac.size();
    ncol += na;
    for (int c = 0; c < nB; ++c)
      if (!act[c]) ac.push_back(c);
    vector<double> w((size_t)nD * W);
    for (int c0 = 0; c0 < nB;) {
      const bool on = c0 < na;
      const int m = std::min(W, (on ? na : nB) - c0);
      const int* cs_ = &ac[c0];
      c0 += m;
      if (!on && !nr) {
        for (int c = 0; c < m; ++c)
          for (int a = 0; a < nB; ++a) Sc[(size_t)a * nB + cs_[c]] = Bm[(size_t)a * nB + cs_[c]];
        continue;
      }
      std::memset(mrhs.p, 0, N * W * sizeof(double));
      if (on) {
        for (int c = 0; c < m; ++c) {
          const int k = cs_[c];
          for (auto& e : eg[k]) mrhs[(size_t)e.row * W + c] += e.v;
          for (auto& e : ep[k]) {
            mrhs[(size_t)(4 * e.bus + 2) * W + c] += e.a;
            mrhs[(size_t)(4 * e.bus + 3) * W + c] += e.b;
          }
          if (const int r = k - cS; nr && r >= 0 && r < nr) {
            const double* H = &Hc[(size_t)r * nD];
            for (int q = 0; q < nD; ++q) {
              mrhs[(size_t)(4 * dbus[q] + 2) * W + c] -= H[q] * D0[q];
              mrhs[(size_t)(4 * dbus[q] + 3) * W + c] -= H[q] * D1[q];
            }
          }
        }
        if (ls.single)
          solve_block_t<W, float>(ls, mrhs.p);
        else
          solve_block_t<W, double>(ls, mrhs.p);
        if (keep)
          for (int c = 0; c < m; ++c) {
            double* v = &X2[(size_t)cs_[c] * nb];
            for (int i = 0; i < nb; ++i) v[i] = mrhs[(size_t)(4 * i + 2) * W + c];
          }
      }
      // from here on the price of the devices
      if (nr)
        for (int c = 0; c < m; ++c)
          if (const int r = cs_[c] - cS; r >= 0 && r < nr) {
            const double* H = &HH[(size_t)r * nb];
            for (int i = 0; i < nb; ++i) mrhs[(size_t)(4 * i + 2) * W + c] += H[i];
          }
      for (int a = 0; a < nB; ++a) {
        __m256d s0 = _mm256_setzero_pd(), s1 = s0;
        for (auto& e : ep[a]) {
          const double* X = &mrhs[(size_t)(4 * e.bus + 2) * W];
          const __m256d p = _mm256_set1_pd(e.a), q = _mm256_set1_pd(e.b);
          s0 = _mm256_fmadd_pd(p, _mm256_loadu_pd(X), _mm256_fmadd_pd(q, _mm256_loadu_pd(X + W), s0));
          s1 = _mm256_fmadd_pd(p, _mm256_loadu_pd(X + 4), _mm256_fmadd_pd(q, _mm256_loadu_pd(X + W + 4), s1));
        }
        double s[8];
        _mm256_storeu_pd(s, s0);
        _mm256_storeu_pd(s + 4, s1);
        for (auto& e : eg[a]) {
          const double* X = &mrhs[(size_t)e.row * W];
          for (int c = 0; c < W; ++c) s[c] += e.v * X[c];
        }
        // these are in Bm already
        if (nr)
          for (auto& e : eg[a])
            if ((e.row & 3) == 2)
              for (int c = 0; c < m; ++c)
                if (const int q = cs_[c] - cS; q >= 0 && q < nr) s[c] -= e.v * HH[(size_t)q * nb + (e.row >> 2)];
        for (int c = 0; c < m; ++c) Sc[(size_t)a * nB + cs_[c]] = Bm[(size_t)a * nB + cs_[c]] - s[c];
      }
      if (nr) {
        for (int q = 0; q < nD; ++q) {
          const double* X = &mrhs[(size_t)(4 * dbus[q] + 2) * W];
          double* y = &w[(size_t)q * W];
          for (int c = 0; c < W; ++c) y[c] = D0[q] * X[c] + D1[q] * X[W + c];
        }
        dpos.resize(nb);
        for (int q = 0; q < nD; ++q) dpos[dbus[q]] = q;
        for (int c = 0; c < m; ++c)
          for (auto& e : ep[cs_[c]]) w[(size_t)dpos[e.bus] * W + c] -= e.a;
        int r = 0;
        for (; r + 4 <= nr; r += 4) hdot<4>(r, w.data(), cs_, m);
        for (; r < nr; ++r) hdot<1>(r, w.data(), cs_, m);
      }
    }
  }
  vector<int> dpos;
  vector<double> X2;
  template <int R>
  void hdot(int r, const double* w, const int* cs_, int m) {  // Sc(outage r.., columns) += Hc(r..) w
    __m256d s[2 * R];
    for (auto& v : s) v = _mm256_setzero_pd();
    const double* H[R];
    for (int q = 0; q < R; ++q) H[q] = &Hc[(size_t)(r + q) * nD];
    for (int i = 0; i < nD; ++i) {
      const __m256d a = _mm256_loadu_pd(w + 8 * (size_t)i), b = _mm256_loadu_pd(w + 8 * (size_t)i + 4);
      for (int q = 0; q < R; ++q) {
        const __m256d h = _mm256_set1_pd(H[q][i]);
        s[2 * q] = _mm256_fmadd_pd(h, a, s[2 * q]);
        s[2 * q + 1] = _mm256_fmadd_pd(h, b, s[2 * q + 1]);
      }
    }
    for (int q = 0; q < R; ++q) {
      double t[8];
      _mm256_storeu_pd(t, s[2 * q]);
      _mm256_storeu_pd(t + 4, s[2 * q + 1]);
      for (int c = 0; c < m; ++c) Sc[(size_t)(cS + r + q) * nB + cs_[c]] += t[c];
    }
  }
  // out -= E y;  and  out = b - E' v - B y (h: Hc' y of the outage prices)
  vector<double> hy;
  void outage_sum(const double* y) {
    const int nr = (int)cr.size();
    if (!nr) return;
    hy.assign(nD, 0.0);
    for (int r = 0; r < nr; ++r) {
      const double f = y[cS + r];
      if (f == 0) continue;
      const double* H = &Hc[(size_t)r * nD];
      for (int q = 0; q < nD; ++q) hy[q] += f * H[q];
    }
  }
  void sub_border(const double* y, double* out) {
    for (int c = 0; c < nB; ++c) {
      const double f = y[c];
      for (auto& e : eg[c]) out[e.row] -= f * e.v;
      for (auto& e : ep[c]) {
        out[4 * (size_t)e.bus + 2] -= f * e.a;
        out[4 * (size_t)e.bus + 3] -= f * e.b;
      }
    }
    if (cr.size()) {
      outage_sum(y);
      for (int q = 0; q < nD; ++q) {
        out[4 * (size_t)dbus[q] + 2] += D0[q] * hy[q];
        out[4 * (size_t)dbus[q] + 3] += D1[q] * hy[q];
      }
    }
  }
  void border_residual(const double* b, const double* v, const double* y, double* out) {  // y = nullptr: only b - E' v
    const int nr = (int)cr.size();
    vector<double> h, u;
    if (nr) {
      h.assign(nb, 0.0);
      u.assign(nD, 0.0);
      if (y) {
        outage_sum(y);
        for (int q = 0; q < nD; ++q) h[dbus[q]] = hy[q];
        dpos.resize(nb);
        for (int q = 0; q < nD; ++q) dpos[dbus[q]] = q;
        for (int c = 0; c < nB; ++c)
          for (auto& e : ep[c]) u[dpos[e.bus]] += e.a * y[c];
      }
      for (int q = 0; q < nD; ++q) {
        const double* X = v + 4 * (size_t)dbus[q];
        u[q] += D0[q] * (X[2] - h[dbus[q]]) + D1[q] * X[3];
      }
    }
    for (int a = 0; a < nB; ++a) {
      double s = b[a];
      for (auto& e : eg[a]) s -= e.v * v[e.row];
      for (auto& e : ep[a])
        s -= e.a * (v[4 * (size_t)e.bus + 2] - (nr ? h[e.bus] : 0)) + e.b * v[4 * (size_t)e.bus + 3];
      if (y) {
        const double* B = &Bm[(size_t)a * nB];
        for (int c = 0; c < nB; ++c) s -= B[c] * y[c];
      }
      out[a] = s;
    }
    for (int r = 0; r < nr; ++r) {
      const double* H = &Hc[(size_t)r * nD];
      double s = 0;
      for (int q = 0; q < nD; ++q) s += H[q] * u[q];
      out[cS + r] += s;
    }
  }
  kkt::AlignedBuf<double> mrhs;
  static bool lu(vector<double>& M, vector<int>& p, int m) {
    p.resize(m);
    for (int k = 0; k < m; ++k) {
      int b = k;
      for (int i = k + 1; i < m; ++i)
        if (std::fabs(M[(size_t)i * m + k]) > std::fabs(M[(size_t)b * m + k])) b = i;
      p[k] = b;
      if (M[(size_t)b * m + k] == 0) return false;
      if (b != k)
        for (int j = 0; j < m; ++j) std::swap(M[(size_t)k * m + j], M[(size_t)b * m + j]);
      const double d = 1 / M[(size_t)k * m + k];
      for (int i = k + 1; i < m; ++i) {
        const double l = M[(size_t)i * m + k] *= d;
        if (l != 0)
          for (int j = k + 1; j < m; ++j) M[(size_t)i * m + j] -= l * M[(size_t)k * m + j];
      }
    }
    return true;
  }
  static void lusolve(const vector<double>& M, const vector<int>& p, int m, double* b) {
    for (int k = 0; k < m; ++k)
      if (p[k] != k) std::swap(b[k], b[p[k]]);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < i; ++j) b[i] -= M[(size_t)i * m + j] * b[j];
    for (int i = m - 1; i >= 0; --i) {
      for (int j = i + 1; j < m; ++j) b[i] -= M[(size_t)i * m + j] * b[j];
      b[i] /= M[(size_t)i * m + i];
    }
  }
  double relres = 0;
  void close_zones() {  // the same for the reserve rows: surplus or shortage follow from the row itself
    vector<double> r(6 * nz, 0.0);
    for (auto& I : items) {
      const double* y = &dx[I.y0];
      int q = 0;
      for (int z : P.bus[P.dev[I.j].bus].pz) {
        for (int k = 0; k < 6; ++k)
          if (I.ext[2 + 7 * q + k] >= 0)
            for (int e = 0; e < I.m; ++e) r[6 * z + k] -= I.G[e][2 + 7 * q + k] * y[e];
        ++q;
      }
    }
    for (auto& q : szone)
      for (int k = 0; k < 5; ++k)
        if (k != 3) r[6 * q.second + k] -= P.pz[q.second].s[k == 4 ? 1 : 0] * dx[oS + q.first];
    // more than a small part of the distance to the bound stays in the row for the next step
    for (int z = 0; z < nz; ++z)
      for (int k = 0; k < 6; ++k)
        if (haszone(z, k)) {
          const int e = oE + 6 * z + k, h = oH + 6 * z + k;
          double c = zr[6 * z + k] + r[6 * z + k] + dx[h] - dx[e];
          if (k == 1) c -= P.pz[z].s[2] * dx[oM + z];
          if (k == 2) c -= (P.pz[z].s[2] + P.pz[z].s[3]) * dx[oM + z];
          const bool sh = x[h] / zl[h] > x[e] / zl[e];
          const double most = o.close * x[sh ? h : e];
          c = std::min(std::max(c, -most), most);
          if (sh)
            dx[h] -= c;
          else
            dx[e] += c;
        }
  }
  vector<double> Sc;
  vector<int> pv;
  // large factors are kept in single precision; near the solution refinement may not make up for that
  void to_double() {
    ls.single = ls.stream = false;
    ls.Ld.resize((size_t)ls.lq.back() * 16);
    act.clear();
  }
  bool solve_system() {
    const auto t0 = Clock::now();
    const size_t N = 4 * (size_t)nb;
    db.assign(nB, 0.0);
    if (nB) {
      schur();
      rate_columns();
      if (!lu(Sc, pv, nB)) return false;
    }
    std::fill(sol.p, sol.p + N, 0.0);
    vector<double> rb = Br, r1(N), y(nB);
    std::copy(rhs.p, rhs.p + N, r1.begin());
    double last = 1e300;
    for (int it = 0; it < 8; ++it) {
      std::copy(r1.begin(), r1.end(), res.p);
      ls.solve(res.p);
      if (nB) {
        border_residual(rb.data(), res.p, nullptr, y.data());
        lusolve(Sc, pv, nB, y.data());
        sub_border(y.data(), r1.data());
        std::copy(r1.begin(), r1.end(), res.p);
        ls.solve(res.p);
        for (int a = 0; a < nB; ++a) db[a] += y[a];
      }
      for (size_t i = 0; i < N; ++i) sol[i] += res[i];
      kmul(sol.p, rhs.p, r1.data());
      if (nB) {
        sub_border(db.data(), r1.data());
        border_residual(Br.data(), sol.p, db.data(), rb.data());
      }
      double rn = 0;
      for (size_t i = 0; i < N; ++i) rn = std::max(rn, std::fabs(r1[i]) * ((i & 3) < 2 ? 1e-3 : 1));
      for (int a = 0; a < nB; ++a) rn = std::max(rn, std::fabs(rb[a]) - 1e-13 * std::fabs(Bm[(size_t)a * nB + a]));
      relres = rn;
      if (rn < 1e-10 || rn > 0.3 * last) break;
      last = rn;
    }
    // the columns left out mattered: all of them, now and for the choice of the next step
    nref += 1;
    if (nB && !(relres < 1e-9) && std::count(act.begin(), act.end(), 0)) {
      act.clear();
      full = true;
      const bool q = solve_system();
      full = false;
      recheck = 0;
      return q;
    }
    tsol += since(t0);
    return std::isfinite(relres);
  }
  void expand() {
    std::fill(dx.begin(), dx.end(), 0.0);
    const int nr = (int)cr.size();
    for (int i = 0; i < nb; ++i) {
      const double* s = sol.p + 4 * (size_t)i;
      dx[i] = i == ref ? 0 : s[0];
      dx[oV + i] = vfix[i] ? 0 : s[1];
      dlam[2 * i] = s[2];
      dlam[2 * i + 1] = s[3];
      if (bfree[i]) {
        const double v = x[oV + i], lq = lam[2 * i + 1], v2 = v * v;
        dx[oB + i] = (lq * v2 - gb[oB + i] + v2 * s[3] + 2 * v * lq * s[1]) / Sg[oB + i];
      }
    }
    dlamd.resize(nb);
    for (int i = 0; i < nb; ++i) dlamd[i] = dlam[2 * i];
    for (int r = 0; r < nr; ++r) {
      const double s = dsig[r] = db[cS + r], *H = &HH[(size_t)r * nb];
      for (int i = 0; i < nb; ++i) dlamd[i] -= s * H[i];
    }
    vector<double> ds_(szone.empty() ? 0 : ns, 0.0);
    for (auto& q : szone)
      for (int k = 0; k < 5; ++k)
        if (k != 3)
          if (const int a = zcol[7 * q.second + k]; a >= 0) ds_[q.first] += P.pz[q.second].s[k == 4 ? 1 : 0] * db[a];
    for (int q = 0; q < ns; ++q) {
      const int c = oS + q, w = srow[q];
      const bool dev = !(w & 1) && sdev[q] != -1;
      dx[c] = (sgn[q] * (dev ? lamd[w >> 1] + dlamd[w >> 1] : lam[w] + dlam[w]) - cost[c] - sext[q] -
               (ds_.empty() ? 0 : ds_[q]) - gb[c]) /
              Sg[c];
    }
    ds.resize(3 * nl);
    for (size_t h = 0; h < P.dc.size(); ++h) {
      const int a = ls.iperm[P.dc[h].f], b = ls.iperm[P.dc[h].t];
      dx[oD + h] = -(lamd[a] - lamd[b] + cost[oD + h] + gb[oD + h] + dlamd[a] - dlamd[b]) / Sg[oD + h];
    }
    for (int k = 0; k < nl; ++k) {
      const int i = bi[k], j = bj[k];
      const double it = 1 / tau(x.data(), k), u = x[oV + i] * it;
      double d = dx[i] - dx[j], dv = dx[oV + i], du = dv * it, dw = dx[oV + j];
      if (const int c = ctl[k]; c >= 0) {
        const double* e = &cE[7 * c];
        double ext = 0;
        for (auto& p : ccol[c]) ext += p.second * db[p.first];
        const double y = -(cg[c] + e[0] * d + e[1] * dv + e[2] * dw + e[3] * dlam[2 * i] + e[4] * dlam[2 * i + 1] +
                           e[5] * dlam[2 * j] + e[6] * dlam[2 * j + 1] + ext) /
                         cH[c];
        dx[oC + c] = y;
        if (ctype[c] == 1)
          du -= u * it * y;
        else
          d -= y;
      }
      ds[3 * k] = d;
      ds[3 * k + 1] = du;
      ds[3 * k + 2] = dw;
      const double* a = &aa[6 * k];
      const double e0 = a[0] * d + a[1] * du + a[2] * dw + rho[2 * k],
                   e1 = a[3] * d + a[4] * du + a[5] * dw + rho[2 * k + 1],
                   y0 = Wt[3 * k] * (e0 - e1) + Wt[3 * k + 1] * e0, y1 = Wt[3 * k] * (e1 - e0) + Wt[3 * k + 2] * e1;
      const double yy = zl[oRs + 2 * k] + zl[oRs + 2 * k + 1];
      for (int s = 0; s < 2; ++s) {
        const int z = oRs + 2 * k + s;
        dx[z] = ml[z] / zl[z] - x[z] - x[z] / zl[z] * (s ? y1 : y0);
      }
      for (int q = 0; q < nsg[k]; ++q) {
        const int s = oSg + NQ * k + q;
        dx[s] = (y0 + y1 - (cost[s] - yy + gb[s])) / Sg[s];
      }
      // what rounding left in the two rows goes to the variables that are far from their bounds
      {
        int m = 0;
        double S_ = 0, big = 0;
        for (int q = 0; q < nsg[k]; ++q) {
          const int s = oSg + NQ * k + q;
          S_ += dx[s];
          if (1 / Sg[s] > big) {
            big = 1 / Sg[s];
            m = s;
          }
        }
        const int z = oRs + 2 * k;
        double c0 = rh[2 * k] + a[0] * d + a[1] * du + a[2] * dw - S_ + dx[z],
               c1 = rh[2 * k + 1] + a[3] * d + a[4] * du + a[5] * dw - S_ + dx[z + 1];
        const double b0 = x[z] / zl[z], b1 = x[z + 1] / zl[z + 1];
        if (big > std::min(b0, b1)) {
          const double f = b0 < b1 ? c0 : c1;
          dx[m] += f;
          c0 -= f;
          c1 -= f;
        }
        dx[z] -= c0;
        dx[z + 1] -= c1;
      }
    }
    for (int r = 0; r < nr; ++r) {
      const Row& R = cr[r];
      const double *a = &ca[6 * r], *p = &rP[5 * r], *dl = &ds[3 * R.l], dp = db[cG + R.g], y = zl[oZ + r],
                   z = zl[oO + r], ey = cost[oO + r] + zl[oG + R.g] - y,
                   dq = a[0] * dl[0] + a[1] * dl[1] + a[2] * dl[2];
      const double df = (dsig[r] - p[1] * dq - p[2] * dp - p[3]) * p[0],
                   dy = cW[r] * (a[3] * df + crho[r] + cB[r] * dp) + p[4] * dq;
      dx[oP + r] = df;
      dx[oZ + r] = ml[oZ + r] / y - x[oZ + r] - x[oZ + r] / y * dy;
      dx[oO + r] = ml[oO + r] / z - x[oO + r] - cB[r] * (ey - z + dp - dy);
    }
    if (ng) {
      dx[oW] = db[cWm];
      for (int g = 0; g < ng; ++g) {
        const double pi = zl[oG + g];
        dx[oG + g] = ml[oG + g] / pi - x[oG + g] - x[oG + g] / pi * db[cG + g];
      }
    }
    for (int z = 0; z < nz; ++z) {
      for (int k = 0; k < 6; ++k)
        if (const int c = zcol[7 * z + k]; c >= 0) {
          const int e = oE + 6 * z + k, h = oH + 6 * z + k;
          dx[e] = ml[e] / zl[e] - x[e] - x[e] / zl[e] * db[c];
          const double zn = cost[h] - zl[e] - db[c];
          dx[h] = ml[h] / zl[h] - x[h] - x[h] / zl[h] * (zn - zl[h]);
        }
      if (const int c = zcol[7 * z + 6]; c >= 0) dx[oM + z] = db[c];
    }
    for (size_t e = 0; e < items.size(); ++e) {
      const Item& I = items[e];
      const int m = I.m, nx = I.next;
      const double *Lf = &IL[NV * NV * e], *Y = &IY[NV * e], *Z = &IG[NV * 16 * e];
      double y[NV], de[16];
      de[0] = dlamd[I.bus];
      de[1] = dlam[2 * I.bus + 1];
      for (int c = 2; c < nx; ++c) de[c] = I.ext[c] >= 0 ? db[I.ext[c]] : 0;
      const int t0 = tight0[e], t1 = tight0[e + 1];
      if (t1 > t0)
        for (int k = 0; k < m; ++k) {
          double s = -Y[k];
          for (int c = 0; c < nx; ++c) s -= Z[k * 16 + c] * de[c];
          dx[I.y0 + k] = y[k] = s;
        }
      else
        for (int k = m - 1; k >= 0; --k) {
          double s = -Y[k];
          for (int c = 0; c < nx; ++c) s -= Z[k * 16 + c] * de[c];
          for (int q = k + 1; q < m; ++q) s -= Lf[q * m + k] * y[q];
          y[k] = s * Lf[k * m + k];
          dx[I.y0 + k] = y[k];
        }
      for (int r = 0; r < I.nr; ++r) {
        double s = 0;
        for (int k = 0; k < m; ++k) s -= I.a[r][k] * y[k];
        dx[I.s0 + r] = s;
      }
      if (I.mrow)
        for (int q = 0; q < (nx - 2) / 7; ++q)
          if (I.ext[2 + 7 * q + 6] >= 0) dx[I.s0 + I.nr + q] = de[2 + 7 * q + 6] - y[0];
      // s: the new multiplier of the row
      for (int q = t0; q < t1; ++q) {
        const Tight& T = tight[q];
        double s = -T.g;
        for (int c = 0; c < nx; ++c) s -= T.G[c] * de[c];
        const int i = I.s0 + T.r;
        dx[i] = (ml[i] - x[i] * s) / zl[i];
      }
      if (I.p == 0) {
        double D = 0, R = 0;
        for (int b = I.b0; b < I.b1; ++b) {
          const double is = 1 / Sg[b];
          D += is;
          R += (cost[b] + gb[b]) * is;
        }
        const double nu = (y[0] + R) / D;
        for (int b = I.b0; b < I.b1; ++b) dx[b] = (nu - cost[b] - gb[b]) / Sg[b];
      }
    }
    if (nzb) close_zones();
    for (int i : boxed) {
      dzl[i] = lo[i] > -0.5 * INF ? ml[i] * il[i] - zl[i] - zl[i] * il[i] * dx[i] : 0;
      dzu[i] = hi[i] < 0.5 * INF ? mh[i] * iu[i] - zu[i] + zu[i] * iu[i] * dx[i] : 0;
    }
  }
  vector<double> ds, Dd, ml, mh;
  vector<char> vfix;  // ml, mh: targets of the complementarity products
  void steps(double tau_, double& ap, double& ad) const {
    ap = ad = 1;
    for (int i : boxed) {
      const double d = dx[i];
      if (d < 0) {
        if (lo[i] > -0.5 * INF && -tau_ * (x[i] - lo[i]) > ap * d) ap = -tau_ * (x[i] - lo[i]) / d;
      } else if (hi[i] < 0.5 * INF && tau_ * (hi[i] - x[i]) < ap * d)
        ap = tau_ * (hi[i] - x[i]) / d;
      if (dzl[i] < 0 && -tau_ * zl[i] > ad * dzl[i]) ad = -tau_ * zl[i] / dzl[i];
      if (dzu[i] < 0 && -tau_ * zu[i] > ad * dzu[i]) ad = -tau_ * zu[i] / dzu[i];
    }
  }
  long nref = 0;
  int hold = 0, holdlen = 1;
  double lastrho = 0, lasta = 0, lastdec = 0;
  // true gradient of the Lagrangian, largest entry; sums of the complementarity products
  double dual_residual(double& cmin, double& cmax, double& csum) {
    cmin = 1e300;
    cmax = csum = 0;
    for (int i : boxed) {
      if (lo[i] > -0.5 * INF) {
        const double c = (x[i] - lo[i]) * zl[i];
        cmin = std::min(cmin, c);
        cmax = std::max(cmax, c);
        csum += c;
      }
      if (hi[i] < 0.5 * INF) {
        const double c = (hi[i] - x[i]) * zu[i];
        cmin = std::min(cmin, c);
        cmax = std::max(cmax, c);
        csum += c;
      }
    }
    double mx = 0;
    vector<double>& g = tg;
    g.assign(2 * nb, 0.0);
    vector<double>& nu = nut;
    nu.resize(4 * nl);
    prices_on_consumers();
    device_prices();
    vector<double> cphi(cbr.size(), 0.0);
    for (size_t r = 0; r < cr.size(); ++r)
      for (auto& e : cr[r].phi) cphi[e.first] += sig[r] * e.second;
    for (int k = 0; k < nl; ++k) {
      const int i = bi[k], j = bj[k];
      double* v = &nu[4 * k];
      v[0] = lam[2 * i];
      v[1] = lam[2 * i + 1];
      v[2] = lam[2 * j];
      v[3] = lam[2 * j + 1];
      if (!sp->flowcost.empty()) {
        const double c = 0.5 * fs * sp->flowcost[id[k]];
        v[0] += c;
        v[2] -= c;
      }
      for (int d = 0; d < 2; ++d) {
        const double *fd = &F[4 * k + 2 * d], y = zl[oRs + 2 * k + d] * Abs(fd[0], fd[1], 0.5 * ra[k]).k;
        v[2 * d] += y * fd[0];
        v[2 * d + 1] += y * fd[1];
      }
    }
    for (size_t r = 0; r < cr.size(); ++r) {
      const Row& R = cr[r];
      double u[6];
      row_value(R, x.data(), (int)r, F, u);
      const double y = zl[oZ + r];
      nu[4 * R.l + 1 + 2 * R.side] += y * u[1];
      mx = std::max(mx, std::fabs(y * u[0] - sig[r]));
      mx = std::max(mx, std::fabs(cost[oO + r] + zl[oG + R.g] - y - zl[oO + r]));
    }
    for (int k = 0; k < nl; ++k) {
      const double *v = &nu[4 * k], *G = &Gd[12 * k], it = 1 / tau(x.data(), k);
      double r[3];
      for (int c = 0; c < 3; ++c) r[c] = v[0] * G[c] + v[1] * G[3 + c] + v[2] * G[6 + c] + v[3] * G[9 + c];
      const int i = bi[k], j = bj[k];
      g[2 * i] += r[0];
      g[2 * j] -= r[0];
      g[2 * i + 1] += r[1] * it;
      g[2 * j + 1] += r[2];
      if (const int c = ctl[k]; c >= 0) {
        const double a = ctype[c] == 1 ? -r[1] * x[oV + i] * it * it : -r[0];
        mx = std::max(mx, std::fabs(a + cphi[c] + cost[oC + c] - zl[oC + c] + zu[oC + c]));
      }
      const double yy = zl[oRs + 2 * k] + zl[oRs + 2 * k + 1];
      for (int q = 0; q < nsg[k]; ++q) {
        const int s = oSg + NQ * k + q;
        mx = std::max(mx, std::fabs(cost[s] - yy - zl[s] + zu[s]));
      }
    }
    for (int i = 0; i < nb; ++i) {
      if (i != ref) mx = std::max(mx, std::fabs(g[2 * i]));
      const double v = x[oV + i];
      if (!vfix[i])
        mx = std::max(mx, std::fabs(g[2 * i + 1] - 2 * v * x[oB + i] * lam[2 * i + 1] - zl[oV + i] + zu[oV + i]));
      if (bfree[i]) mx = std::max(mx, std::fabs(-lam[2 * i + 1] * v * v - zl[oB + i] + zu[oB + i]));
    }
    for (int q = 0; q < ns; ++q) {
      const int c = oS + q;
      mx = std::max(mx, std::fabs(cost[c] + sext[q] -
                                  sgn[q] * (!(srow[q] & 1) && sdev[q] != -1 ? lamd[srow[q] >> 1] : lam[srow[q]]) -
                                  zl[c] + zu[c]) /
                            std::max(1.0, cost[c] / 100));
    }
    for (int z = 0; z < nz; ++z)
      for (int k = 0; k < 6; ++k)
        if (haszone(z, k)) {
          const int h = oH + 6 * z + k;
          mx = std::max(mx, std::fabs(cost[h] - zl[oE + 6 * z + k] - zl[h]) / std::max(1.0, cost[h] / 100));
        }
    for (size_t h = 0; h < P.dc.size(); ++h)
      mx = std::max(mx, std::fabs(lamd[ls.iperm[P.dc[h].f]] - lamd[ls.iperm[P.dc[h].t]] + cost[oD + h] - zl[oD + h] +
                                  zu[oD + h]));
    for (auto& I : items) {
      double e[NV];
      for (int k = 0; k < I.m; ++k) {
        e[k] = cost[I.y0 + k] - zl[I.y0 + k] + zu[I.y0 + k] + I.G[k][0] * lamd[I.bus] + I.G[k][1] * lam[2 * I.bus + 1];
        for (int c = 2; c < I.next; ++c)
          if ((c - 2) % 7 != 6 && I.ext[c] >= 0) e[k] += I.G[k][c] * border_dual(I.ext[c]);
      }
      for (int r = 0; r < I.nr; ++r)
        for (int k = 0; k < I.m; ++k) e[k] += I.a[r][k] * zl[I.s0 + r];
      if (I.mrow)
        for (int q = 0; q < (I.next - 2) / 7; ++q)
          if (I.ext[2 + 7 * q + 6] >= 0) e[0] += zl[I.s0 + I.nr + q];
      if (I.p == 0) {
        if (!sp->pq.empty() && sp->pq[I.j] > 0) e[0] += sp->pq[I.j] * fs * (I.base + x[I.y0] - sp->pz[I.j]);
        for (int b = I.b0; b < I.b1; ++b)
          mx = std::max(mx, std::fabs(cost[b] - zl[b] + zu[b] + e[0]) / std::max(1.0, cost[b] / 100));
      }
      for (int k = I.p + 1; k < I.m; ++k) mx = std::max(mx, std::fabs(e[k]) / 10);
    }
    if (ng) {
      double s = cost[oW] - zl[oW];
      for (int q = 0; q < ng; ++q) s -= zl[oG + q];
      mx = std::max(mx, std::fabs(s));
    }
    return mx / 100;
  }
  vector<double> tg, nut;
  // Voltages and taps move by factors: tap and voltage of a star point can change together without any effect, and only
  // along this path the flows really stay
  void scale_steps(double a) {
    auto go = [&](int i) {
      const double s = a * dx[i], v = x[i];
      if (s == 0) return;
      double y = v * std::exp(s / v);
      if (hi[i] < 0.5 * INF) y = std::min(y, std::max(hi[i] - 0.5 * (hi[i] - v - std::max(s, 0.0)), v + s));
      x1[i] = y;
    };
    for (int i = 0; i < nb; ++i)
      if (!vfix[i]) go(oV + i);
    for (size_t c = 0; c < cbr.size(); ++c)
      if (ctype[c] == 1) go(oC + (int)c);
  }
  bool coldz = false;
  double capped() const {
    double s = 0;
    for (int z = 0; z < nz; ++z)
      for (int k = 0; k < 6; ++k)
        if (haszone(z, k) && P.pz[z].c[PROD[k]] * fs > cost[oH + 6 * z + k] * (1 + 1e-9))
          s = std::max(s, zl[oE + 6 * z + k] > 0.9 * cost[oH + 6 * z + k] ? x[oH + 6 * z + k] : 0.0);
    return s;
  }
  void balance_zones() {  // surplus and shortage of the reserve rows from what is offered at the start
    coldz = false;
    for (int z = 0; z < 6 * nz; ++z) x[oE + z] = x[oH + z] = 0;
    residuals(x.data(), F, Gd, cb, rh, zr, cf, gr, cs);
    for (int z = 0; z < 6 * nz; ++z)
      if (haszone(z / 6, z % 6)) {
        const int e = oE + z, h = oH + z;
        const double c = cost[h], r = zr[z], m = mu / (0.5 * c);
        if (r > 0) {
          x[e] = std::max(r, m);
          x[h] = mu / (c - mu / std::max(r, m));
        } else {
          x[h] = std::max(-r, m);
          x[e] = mu / (c - mu / std::max(-r, m));
        }
        zl[e] = mu / x[e];
        zl[h] = mu / x[h];
      }
  }
  // Dispatch with reserves and without the grid: outputs, offers and reserve prices move, all bus prices by the same
  // amount, so that supply still meets demand. Brings the devices onto the central path before the full problem starts;
  // the angles follow the outputs.
  bool frozen = false;
  int npre = 0;
  vector<double> p0;  // outputs above base in the state the problem was loaded with
  void centre_reserves() {
    frozen = true;
    npre = 0;
    rho_c = 0;
    const auto t0 = Clock::now();
    const int m = nzb + 1, nd = (int)P.dev.size();
    const double goal = mu;
    mu = std::max(mu, o.mupre);
    vector<double> A((size_t)m * m), b(m), from(nb, 0.0);
    vector<int> pv_;
    sol.resize(4 * (size_t)nb);
    vector<char> move(n, 0);
    for (int i = oI; i < oP; ++i) move[i] = 1;
    for (int q = 0; q < ns; ++q)
      if (sdev[q] >= 0 && sdev[q] < nd) move[oS + q] = 1;
    for (int j = 0; j < nd; ++j) from[ls.iperm[P.dev[j].bus]] += (P.dev[j].pr ? 1 : -1) * p0[j];
    for (int i : boxed)
      if (move[i]) {
        if (lo[i] > -0.5 * INF) zl[i] = mu / (x[i] - lo[i]);
        if (hi[i] < 0.5 * INF) zu[i] = mu / (hi[i] - x[i]);
      }
    balance_zones();
    auto supply = [&](vector<double>& v) {
      v.assign(nb, 0.0);
      for (int q = 0; q < ns; ++q)
        if (sdev[q] >= 0 && sdev[q] < nd) v[srow[q] >> 1] += sgn[q] * x[oS + q];
      for (auto& I : items)
        if (I.p == 0) v[I.bus] += I.sg * x[I.y0];
    };
    for (; npre < o.pre; ++npre) {
      ml.assign(n, mu);
      mh = ml;
      residuals(x.data(), F, Gd, cb, rh, zr, cf, gr, cs);
      assemble(0);
      double r = 0;
      for (int z = 0; z < 6 * nz; ++z)
        if (haszone(z / 6, z % 6)) r = std::max(r, std::fabs(zr[z]));
      double D = 0, R = 0, off = 0;
      vector<double> now;
      supply(now);
      for (int i = 0; i < nb; ++i) {
        D += Dd[3 * i];
        R += Dd[3 * i + 2];
        off += from[i] - now[i];
      }
      for (int a = 0; a < nzb; ++a) {
        b[a] = Br[a];
        double s = 0;
        for (auto& e : ep[a]) s += e.a;
        A[(size_t)a * m + nzb] = A[(size_t)nzb * m + a] = s;
        for (int c = 0; c < nzb; ++c) A[(size_t)a * m + c] = Bm[(size_t)a * nB + c];
      }
      A[(size_t)m * m - 1] = D;
      b[nzb] = -(off + R);
      if (!lu(A, pv_, m)) break;
      lusolve(A, pv_, m, b.data());
      db.assign(nB, 0.0);
      std::copy(b.begin(), b.end() - 1, db.begin());
      std::fill(sol.p, sol.p + 4 * (size_t)nb, 0.0);
      for (int i = 0; i < nb; ++i) sol[4 * (size_t)i + 2] = b[nzb];
      expand();
      for (int i = 0; i < n; ++i)
        if (!move[i]) dx[i] = dzl[i] = dzu[i] = 0;
      double ap, ad;
      steps(o.tau, ap, ad);
      if (!std::isfinite(ap + ad)) break;
      if (o.verbose > 2)
        std::printf("   reserves %d: mu %.1e residual %.1e balance %.1e price %+.1e steps %.1e %.1e\n", npre, mu, r,
                    off, b[nzb], ap, ad);
      for (int i = 0; i < n; ++i)
        if (move[i]) x[i] += ap * dx[i];
      for (int i : boxed)
        if (move[i]) {
          if (lo[i] > -0.5 * INF) zl[i] += ad * dzl[i];
          if (hi[i] < 0.5 * INF) zu[i] += ad * dzu[i];
        }
      for (int i = 0; i < nb; ++i) lam[2 * i] += ad * b[nzb];
      const double a = std::min(ap, ad);
      if (mu <= goal) {
        if (a > 0.9 && r < 1e-6 && std::fabs(off) < 1e-6) {
          ++npre;
          break;
        }
      } else
        mu = std::max(goal, mu * (a > 0.9 ? 0.1 : a > 0.5 ? 0.3 : a > 0.2 ? 0.6 : 1));
    }
    mu = goal;
    vector<double> to;
    supply(to);
    double most = 0;
    for (int i = 0; i < nb; ++i) {
      to[i] -= from[i];
      most = std::max(most, std::fabs(to[i]));
    }
    if (most > 1e-3) {
      vector<double> tm(nl);
      for (int k = 0; k < nl; ++k) tm[k] = tau(x.data(), k);
      const vector<double> th = dc_angles(to, tm);
      for (int i = 0; i < nb; ++i) x[i] += th[i] - th[ref];
    }
    frozen = false;
    tpre += since(t0);
  }
  vector<double> dc_angles(vector<double> r, const vector<double>& tm)
      const {  // angles of the linear flow for the injections r (own numbering), the sum is spread over the buses
    vector<double> w(nl), dia(nb, 0.0);
    vector<int> id_(nb);
    std::iota(id_.begin(), id_.end(), 0);
    double sum = 0;
    for (double v : r) sum += v;
    for (double& v : r) v -= sum / nb;
    for (int k = 0; k < nl; ++k) {
      const double y = -P.br[id[k]].b / tm[k];
      w[k] = -y;
      dia[bi[k]] += y;
      dia[bj[k]] += y;
    }
    dia[ref] += 1e4;
    Ldl L;
    L.analyze(nb, bi, bj, id_);
    L.factor(w, dia);
    L.solve<1>(r.data());
    return r;
  }
  double tpre = 0, lastgap = 1;
  // where a shortage sits at the cap of its price, the state gets the real price of the shortage
  void real_prices(State& s) const {
    for (int z = 0; z < nz; ++z)
      for (int k = 0; k < 6; ++k)
        if (haszone(z, k)) {
          const int h = oH + 6 * z + k;
          const double c = P.pz[z].c[PROD[k]] * fs;
          if (c > cost[h] * (1 + 1e-9) && x[h] > 1e-7 && zl[oE + 6 * z + k] > 0.9 * cost[h]) s.pi[6 * z + k] = c / fs;
        }
  }
  bool usable() const {
    return pr_ < 1e-4 && lastgap < 1e-4 && std::isfinite(obj);
  }  // stopped early, but close enough to go on with
  int solve() {
    const auto t0 = Clock::now();
    border_map();
    zone_consumers();
    if (coldz && !o.pre) balance_zones();
    for (auto* v : {&x1, &dx, &dzl, &dzu, &Sg, &gb, &il, &iu}) v->assign(n, 0.0);
    dlam.assign(2 * nb, 0.0);
    npre = 0;
    if (o.pre && coldz) centre_reserves();
    double th0 = residuals(x.data(), F, Gd, cb, rh, zr, cf, gr, cs), pr = pr_;
    vector<std::pair<double, double>> filt;
    const double thmax = 1e4 * std::max(1.0, th0), thmin = 1e-4 * std::max(1.0, th0);
    double landw = 0;
    int it = 0, fails = 0, small = 0;
    status = 1;
    nfact = 0;
    act.clear();
    ncol = nref = 0;
    hold = 0;
    holdlen = 1;
    lastrho = rho_c = 0;
    lasta = lastdec = 0;
    lastdw = 0;
    double ncomp = 0;
    for (int i : boxed) ncomp += (lo[i] > -0.5 * INF) + (hi[i] < 0.5 * INF);
    for (;; ++it) {
      double cmin, cmax, csum;
      const double du = dual_residual(cmin, cmax, csum);
      double ph0 = barrier(x.data(), F);
      obj = bobj + objc;
      const double fo = std::max(std::fabs(obj), 1.0);
      lastgap = csum / fo;
      if (!std::isfinite(du + obj + th0)) {
        status = 3;
        break;
      }
      // what the last full step could still gain, and what the residuals are worth, against the gap of the barrier
      double worth = 0;
      for (int i = 0; i < 2 * nb; ++i) worth += std::fabs(lam[i] * cb[i]);
      const bool calm = lasta > 0.9 && it > 0;
      if (pr <= o.tol && du <= o.told && csum <= o.gap * fo) {
        status = 0;
        break;
      }
      if (calm && pr <= 1e-6 && worth <= 0.1 * o.gap * fo && lastdec <= 0.1 * o.gap * fo && du <= 1e3 * o.told &&
          csum <= o.gap * fo) {
        status = 0;
        break;
      }
      if (it >= o.max_iter || (it >= o.giveup && pr > 1) || Clock::now() > o.until) break;
      const double mumin = 0.3 * o.gap * fo / ncomp, mu_old = mu;
      if (mu > mumin) {
        const double e = std::max(std::max(pr, du), std::max(cmax - mu, mu - cmin) / 10);
        if (e <= 10 * mu || (calm && lastdec <= 0.05 * mu * ncomp && worth <= 0.05 * mu * ncomp && cmax <= 20 * mu &&
                             cmin >= 0.05 * mu))
          mu = std::max(mumin, std::min(o.kmu * mu, std::pow(mu, o.thmu)));
      }
      if (mu < mu_old) {
        filt.clear();
        ph0 = bobj - mu * blog;
      }
      if (o.verbose > 1)
        std::printf("%3d f=%.9e pr=%.1e du=%.1e mu=%.1e c=[%.0e,%.0e]", it, obj / fs, pr, du, mu, cmin, cmax);
      // nothing left to gain, but the voltages still drift through a flat valley, which leaves a residual behind every
      // step: slow them down
      if (lasta > 0.9 && it > 0 && du <= o.told && csum <= o.gap * fo && lastdec <= 0.1 * o.gap * fo &&
          worth <= 0.1 * o.gap * fo)
        landw = landw == 0 ? 10 : std::min(10 * landw, 1e6);
      else
        landw = 0;
      double dw = std::max(landw, lastdw > 1e-3 ? lastdw / 3 : 0);
      bool ok = false;
      rho_c = hold > 0 ? lastrho : lastrho > 0.06 ? lastrho / 3 : 0;
      if (hold > 0) --hold;
      const double rho0 = rho_c;
      ml.assign(n, mu);
      mh = ml;
      for (int tr = 0; tr < 40; ++tr) {
        auto ta_ = Clock::now();
        assemble(dw);
        tasm += since(ta_);
        ta_ = Clock::now();
        ls.factor(Kd.p, Ke.p, 1e-10);
        ++nfact;
        tfac += since(ta_);
        if (ls.neg + hneg <= 2 * nb) {
          ok = true;
          break;
        }
        if (rho_c < 1) {
          rho_c = rho_c == 0 ? (lastrho == 0 ? 0.1 : std::max(0.05, lastrho / 3)) : std::min(1.0, rho_c * 3.2);
          continue;
        }
        dw = dw == 0 ? (lastdw == 0 ? 1e-2 : std::max(1e-6, lastdw / 3)) : dw * (lastdw == 0 ? 30 : 8);
      }
      if (!ok) {
        status = 4;
        break;
      }
      if (rho_c > rho0) {
        hold = holdlen;
        holdlen = std::min(8, 2 * holdlen);
      } else if (rho_c < lastrho)
        holdlen = 1;
      lastdw = landw > 0 || dw <= 0 ? 0 : dw;
      lastrho = rho_c;
      {
        bool good = solve_system();
        if ((!good || relres > 1e-6) && ls.single) {
          to_double();
          ls.factor(Kd.p, Ke.p, 1e-10);
          ++nfact;
          good = solve_system();
        }
        if (!good) {
          status = 7;
          break;
        }
      }
      expand();
      const double tau_ = std::max(o.tau, 1 - mu);
      double ap, ad;
      steps(tau_, ap, ad);
      {
        double q = 0;
        for (int k = 0; k < nl; ++k) q = std::max(q, std::fabs(dx[bi[k]] - dx[bj[k]]));
        if (q > 1) ap = std::min(ap, 1 / q);
      }
      if (o.verbose > 2) {
        auto name = [&](int i) {
          const std::pair<int, const char*> T[] = {
              {oV, "v"}, {oB, "b"}, {oC, "ctl"}, {oD, "dc"}, {oS, "seg"}, {oRs, "rs"}, {oSg, "over"}, {oI, "item"},
              {oE, "E"}, {oH, "H"}, {oM, "M"},   {oP, "p"},  {oO, "O"},   {oZ, "Z"},   {oG, "G"},     {oW, "W"}};
          const char* r = "?";
          int b = 0;
          for (auto& q : T)
            if (i >= q.first) {
              r = q.second;
              b = q.first;
            }
          char s[80];
          std::snprintf(s, 80, "%s%d%s", r, i - b,
                        i >= oS && i < oRs ? (sdev[i - oS] == -1                 ? "slack"
                                              : sdev[i - oS] < (int)P.dev.size() ? "P"
                                                                                 : "Q")
                                           : "");
          return std::string(s);
        };
        {
          int w = 0;
          for (int i = 1; i < 2 * nb; ++i)
            if (std::fabs(cb[i]) > std::fabs(cb[w])) w = i;
          const int i = w >> 1;
          int wd = 0;
          for (int q = 1; q < nb; ++q)
            if (std::fabs(dx[oV + q]) > std::fabs(dx[oV + wd])) wd = q;
          double gm = 0;
          for (int k = 0; k < nl; ++k)
            if (bi[k] == i || bj[k] == i) gm = std::max(gm, std::fabs(P.br[id[k]].b));
          std::printf(" {%s%d r %.1e v %.3f [%.2f %.2f] lam %.0f %.0f b %.1f bmax %.0f | dv %d %.1e v %.3f}",
                      w & 1 ? "Q" : "P", ls.perm[i], cb[w], x[oV + i], lo[oV + i], hi[oV + i], lam[2 * i],
                      lam[2 * i + 1], x[oB + i], gm, ls.perm[wd], dx[oV + wd], x[oV + wd]);
        }
        int kp = -1, kd = -1;
        double bp = 1, bd = 1;
        bool up = false, ud = false;
        for (int i : boxed) {
          if (lo[i] > -0.5 * INF && dx[i] < 0 && (x[i] - lo[i]) / -dx[i] < bp) {
            bp = (x[i] - lo[i]) / -dx[i];
            kp = i;
            up = false;
          }
          if (hi[i] < 0.5 * INF && dx[i] > 0 && (hi[i] - x[i]) / dx[i] < bp) {
            bp = (hi[i] - x[i]) / dx[i];
            kp = i;
            up = true;
          }
          if (dzl[i] < 0 && zl[i] / -dzl[i] < bd) {
            bd = zl[i] / -dzl[i];
            kd = i;
            ud = false;
          }
          if (dzu[i] < 0 && zu[i] / -dzu[i] < bd) {
            bd = zu[i] / -dzu[i];
            kd = i;
            ud = true;
          }
        }
        if (kp >= 0)
          std::printf(" [%s%s gap %.1e w %.1e z %.1e dx %.1e]", name(kp).c_str(), up ? "^" : "_",
                      up ? hi[kp] - x[kp] : x[kp] - lo[kp], hi[kp] - lo[kp], up ? zu[kp] : zl[kp], dx[kp]);
        if (kd >= 0)
          std::printf(" [%s%s gap %.1e z %.1e dz %.1e]", name(kd).c_str(), ud ? "^" : "_",
                      ud ? hi[kd] - x[kd] : x[kd] - lo[kd], ud ? zu[kd] : zl[kd], ud ? dzu[kd] : dzl[kd]);
      }
      double dphi = 0;
      for (int i = oV; i < n; ++i) dphi += (cost[i] + mu * (iu[i] - il[i])) * dx[i];
      if (!sp->pq.empty())
        for (auto& I : items)
          if (I.p == 0 && sp->pq[I.j] > 0) dphi += sp->pq[I.j] * fs * (I.base + x[I.y0] - sp->pz[I.j]) * dx[I.y0];
      if (!sp->flowcost.empty())
        for (int k = 0; k < nl; ++k) {
          const double* g = &Gd[12 * k];
          double s = 0;
          for (int c = 0; c < 3; ++c) s += 0.5 * (g[c] - g[6 + c]) * ds[3 * k + c];
          dphi += fs * sp->flowcost[id[k]] * s;
        }
      double a = ap, tn = 0, ph = 0;
      bool acc = false, ft = false;
      int nls = 0;
      for (; nls < 25; ++nls, a *= 0.5) {
        for (int i = 0; i < n; ++i) x1[i] = x[i] + a * dx[i];
        scale_steps(a);
        tn = residuals(x1.data(), F1, G1, cb1, rh1, zr1, cf1, gr1, cs1);
        ph = barrier(x1.data(), F1);
        if (!std::isfinite(tn + ph) || tn > thmax || (o.grow > 0 && nls < 8 && pr_ > std::max(o.grow * pr, o.room)))
          continue;
        if (o.verbose > 3)
          std::printf("\n      a %.1e th %.3e -> %.3e phi %.9e change %.3e slope %.3e pr %.1e", a, th0, tn, ph0,
                      ph - ph0, dphi, pr_);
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
          acc = true;
          break;
        }
        if (th0 < 1e-9 * nb && nls > 3) {
          acc = true;
          break;
        }
      }
      if (o.verbose > 1)
        std::printf(" dw=%.0e rho=%.2f rr=%.0e ap=%.1e ad=%.1e a=%.1e ls=%d%s\n", dw, rho_c, relres, ap, ad, a, nls,
                    acc ? (ft ? "f" : "h") : "FAIL");
      if (!acc) {
        if (++fails > 5) {
          status = 5;
          break;
        }
        filt.clear();
      } else if (!ft)
        filt.push_back({(1 - 1e-5) * th0, ph0 - 1e-8 * th0});
      small = a < 1e-3 ? small + 1 : 0;
      lasta = std::min(a, ad);
      lastdec = std::fabs(dphi);
      x.swap(x1);
      F.swap(F1);
      Gd.swap(G1);
      cb.swap(cb1);
      rh.swap(rh1);
      zr.swap(zr1);
      cf.swap(cf1);
      gr.swap(gr1);
      cs.swap(cs1);
      th0 = tn;
      pr = pr_;
      for (int i = 0; i < 2 * nb; ++i) lam[i] += a * dlam[i];
      for (size_t r = 0; r < cr.size(); ++r) sig[r] += a * dsig[r];
      const double kp = mu < 1e-4 ? 1e6 : 1e3;
      for (int i : boxed) {
        if (lo[i] > -0.5 * INF) {
          const double q = mu / (x[i] - lo[i]);
          zl[i] = std::min(std::max(zl[i] + ad * dzl[i], q * o.klow), q * kp);
        }
        if (hi[i] < 0.5 * INF) {
          const double q = mu / (hi[i] - x[i]);
          zu[i] = std::min(std::max(zu[i] + ad * dzu[i], q * o.klow), q * kp);
        }
      }
      if (small > o.small) {
        status = 6;
        break;
      }
    }
    if (o.verbose > 1) std::printf("\n");
    iters = it;
    tall += since(t0);
    return status;
  }
  // Price response of the grid at the solution: factor the Newton matrix with averaged supply curves.
  bool sensitivities(double range) {
    smooth = range;
    rho_c = 1;
    mu = std::max(mu, 1e-4);
    ml.assign(n, mu);
    mh = ml;
    prices_on_consumers();
    residuals(x.data(), F, Gd, cb, rh, zr, cf, gr, cs);
    double dw = 0;
    for (int t = 0; t < 12; ++t, dw = dw == 0 ? 1e-2 : dw * 10) {
      assemble(dw);
      ls.factor(Kd.p, Ke.p, 1e-10);
      if (ls.neg + hneg <= 2 * nb) break;
    }
    smooth = 0;
    return ls.neg + hneg <= 2 * nb;
  }
  // Fall of the prices per unit of more supply, for n buses (numbering of the problem) and then the 6 nz reserve rows:
  // out[supplied][priced]. each: called with the fall at every bus of the grid for one unit at in[a]
  void response(const vector<int>& in, float* out,
                const std::function<void(size_t, const vector<float>&)>& each = nullptr) {
    constexpr int W = 8;
    const size_t N = 4 * (size_t)nb, n = in.size(), m = n + 6 * nz;
    mrhs.resize(N * W);
    std::fill(out, out + m * m, 0.f);
    if (nB) {
      act.clear();
      schur(true);
      if (!lu(Sc, pv, nB)) return;
      mrhs.resize(N * W);
    }
    vector<double> y(nB), xb(nB * n), acc(nb);
    vector<float> full;
    // prices seen by the devices at the buses, for each border column
    const int nr = (int)cr.size();
    for (int c = 0; c < nB; ++c)
      for (size_t a = 0; a < n; ++a) {
        const int i = ls.iperm[in[a]];
        xb[(size_t)c * n + a] = X2[(size_t)c * nb + i];
      }
    for (int r = 0; r < nr; ++r)
      for (size_t a = 0; a < n; ++a) xb[(size_t)(cS + r) * n + a] += HH[(size_t)r * nb + ls.iperm[in[a]]];
    auto border = [&](float* o_) {
      for (int c = 0; c < nB; ++c)
        if (y[c] != 0)
          for (size_t a = 0; a < n; ++a) o_[a] += (float)(xb[(size_t)c * n + a] * y[c] / fs);
      for (int k = 0; k < 6 * nz; ++k)
        if (const int c = zcol[7 * (k / 6) + k % 6]; c >= 0) o_[n + k] = (float)(-y[c] / fs);
    };
    for (size_t c0 = 0; c0 < n; c0 += W) {
      const int w = (int)std::min<size_t>(W, n - c0);
      std::memset(mrhs.p, 0, N * W * sizeof(double));
      for (int c = 0; c < w; ++c) mrhs[(size_t)(4 * ls.iperm[in[c0 + c]] + 2) * W + c] = 1;
      if (ls.single)
        solve_block_t<W, float>(ls, mrhs.p);
      else
        solve_block_t<W, double>(ls, mrhs.p);
      for (int c = 0; c < w; ++c) {
        float* o_ = out + (c0 + c) * m;
        const int g = ls.iperm[in[c0 + c]];
        for (size_t a = 0; a < n; ++a) o_[a] = (float)(-mrhs[(size_t)(4 * ls.iperm[in[a]] + 2) * W + c] / fs);
        if (nB) {
          for (int b = 0; b < nB; ++b) y[b] = -X2[(size_t)b * nb + g];
          for (int r = 0; r < nr; ++r) y[cS + r] -= HH[(size_t)r * nb + g];
          lusolve(Sc, pv, nB, y.data());
          border(o_);
        }
        if (each) {
          full.resize(nb);
          for (int i = 0; i < nb; ++i) acc[i] = -mrhs[(size_t)(4 * i + 2) * W + c];
          if (nB) {
            for (int b = 0; b < nB; ++b)
              if (y[b] != 0) {
                const double* v = &X2[(size_t)b * nb];
                const double q = y[b];
                for (int i = 0; i < nb; ++i) acc[i] += q * v[i];
              }
            for (int r = 0; r < nr; ++r)
              if (const double q = y[cS + r]; q != 0) {
                const double* v = &HH[(size_t)r * nb];
                for (int i = 0; i < nb; ++i) acc[i] += q * v[i];
              }
          }
          for (int i = 0; i < nb; ++i) full[ls.perm[i]] = (float)(acc[i] / fs);
          each(c0 + c, full);
        }
      }
    }
    for (int k = 0; k < 6 * nz; ++k)
      if (const int c = zcol[7 * (k / 6) + k % 6]; c >= 0) {
        std::fill(y.begin(), y.end(), 0.0);
        y[c] = 1;
        lusolve(Sc, pv, nB, y.data());
        border(out + (n + k) * m);
      }
  }
  // the result, in the numbering of the problem
  void save(State& s) {
    device_prices();
    const size_t nd = P.dev.size();
    s.ok = true;
    s.mu = mu;
    for (auto* v : {&s.th, &s.v, &s.b, &s.lp, &s.lq, &s.ld}) v->resize(nb);
    s.tm.resize(P.br.size());
    s.ta.resize(P.br.size());
    s.p.assign(nd, 0.0);
    s.q.assign(nd, 0.0);
    s.us.assign(nd, 0.0);
    for (auto& v : s.r) v.assign(nd, 0.0);
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      s.th[q] = x[i];
      s.v[q] = x[oV + i];
      s.b[q] = x[oB + i];
      s.lp[q] = lam[2 * i] / fs;
      s.ld[q] = lamd[i] / fs;
      s.lq[q] = lam[2 * i + 1] / fs;
    }
    for (int k = 0; k < nl; ++k) {
      s.tm[id[k]] = tau(x.data(), k);
      s.ta[id[k]] = phi(x.data(), k);
    }
    for (size_t j = 0; j < nd; ++j) {
      const size_t at = P.at((int)j, sp->t);
      s.p[j] = sp->mode[j] ? sp->lo[j] : sp->fix[j];
      const Dev& d = P.dev[j];
      double ql = P.qmin[at] * sp->act[j], qh = P.qmax[at] * sp->act[j];
      if (d.cone_hi && sp->act[j]) {
        qh = std::min(qh, d.q0h * sp->act[j] + d.bh * s.p[j]);
        ql = std::max(ql, d.q0l * sp->act[j] + d.bl * s.p[j]);
      }
      s.q[j] = qh - ql > 1e-7 ? P.qmin[at] * sp->act[j] : 0.5 * (ql + qh);
    }
    for (int q = 0; q < ns; ++q)
      if (sdev[q] >= 0) {
        if (sdev[q] >= (int)nd) {
          const int j = sdev[q] - (int)nd;
          const size_t at = P.at(j, sp->t);
          const Dev& d = P.dev[j];
          double ql = P.qmin[at] * sp->act[j];
          if (d.cone_hi) ql = std::max(ql, d.q0l * sp->act[j] + d.bl * (sp->mode[j] ? sp->lo[j] : sp->fix[j]));
          s.q[j] = ql + x[oS + q];
        } else
          s.p[sdev[q]] += x[oS + q];
      }
    s.pdc.resize(P.dc.size());
    s.qdf = s.qdt = s.pdc;
    for (size_t h = 0; h < P.dc.size(); ++h) {
      const Dc& c = P.dc[h];
      s.pdc[h] = std::min(std::max(x[oD + h], -c.P), c.P);
      s.qdf[h] = c.qfl;
      s.qdt[h] = c.qtl;
    }
    for (int q = 0; q < ns; ++q)
      if (sdev[q] <= -2) {
        const int c = -2 - sdev[q];
        (c & 1 ? s.qdt : s.qdf)[c >> 1] += x[oS + q];
      }
    for (auto& I : items)
      for (int k = 0; k < I.m; ++k) {
        const int kd = I.kind[k];
        if (kd == -1)
          s.p[I.j] += x[I.y0];
        else if (kd == 8)
          s.q[I.j] = x[I.y0 + k];
        else if (kd == 9)
          s.us[I.j] = x[I.y0 + k];
        else
          s.r[kd][I.j] = x[I.y0 + k];
      }
    // price at the bus minus the price the pieces see
    s.own.assign(nd, 0.0);
    for (auto& I : items)
      if (I.p == 0) {
        double best = -1, net = 0;
        for (int b = I.b0; b < I.b1; ++b) {
          const double room = std::min(x[b] - lo[b], hi[b] - x[b]);
          if (room > best) {
            best = room;
            net = cost[b] - (zl[b] - zu[b]);
          }
        }
        if (best >= 0) s.own[I.j] = (lamd[I.bus] - I.sg * net) / fs;
      }
    s.mp.assign(nd, 0.0);
    for (auto& I : items)
      if (I.mrow)
        for (int q = 0; q < (I.next - 2) / 7; ++q)
          if (I.ext[2 + 7 * q + 6] >= 0) s.mp[I.j] += zl[I.s0 + I.nr + q] / fs;
    s.pi.assign(6 * nz, 0.0);
    s.sur = s.pi;
    s.M.assign(nz, 0.0);
    for (int z = 0; z < nz; ++z) {
      for (int k = 0; k < 6; ++k)
        if (haszone(z, k)) {
          s.pi[6 * z + k] = zl[oE + 6 * z + k] / fs;
          s.sur[6 * z + k] = x[oE + 6 * z + k];
        }
      if (zcol[7 * z + 6] >= 0) s.M[z] = x[oM + z];
    }
    s.sig.assign(P.br.size(), 0.0);
    if (!sp->curve.empty())
      for (int k = 0; k < nl; ++k) {
        const Curve& c = sp->curve[id[k]];
        if (c.n < 2 && c.base == 0) continue;
        const double y0 = zl[oRs + 2 * k] / fs, y1 = zl[oRs + 2 * k + 1] / fs, y = y0 + y1,
                     below = c.base ? c.c[c.base - 1] : 0, own = std::min(std::max(y - below, 0.0), P.cs);
        if (y > 1e-9)
          s.sig[id[k]] += (1 - own / y) * (y0 * F[4 * k] * Abs(F[4 * k], F[4 * k + 1], 0.5 * ra[k]).k -
                                           y1 * F[4 * k + 2] * Abs(F[4 * k + 2], F[4 * k + 3], 0.5 * ra[k]).k);
      }
    s.gpi.assign(ng, 0.0);
    for (int g = 0; g < ng; ++g) s.gpi[g] = zl[oG + g] / fs;
  }
};
}  // namespace uc
