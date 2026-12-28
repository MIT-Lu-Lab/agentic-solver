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

// Interior-point method for one state of the grid (the base case or one outage) with fixed on/off decisions:
//   min  generation cost - benefit of the loads + penalties on bus imbalance and branch overload
// Newton's system keeps one 4x4 tile (th, v, lamP, lamQ) per bus and the sparsity of the grid (kkt.hpp).
// Everything else is eliminated on its own row:
//   segments   pieces of piecewise linear costs: bounded variables at one bus with fixed shares (aP, aQ) in its two
//              balances. A load has aQ / aP = q0 / p0, because it keeps its power factor
//   shunts     susceptance of the switched shunts of a bus, continuous between their limits
//   controls   ratio or phase shift of a transformer, continuous, with the impedance correction that follows from it
//   overloads  priced segments shared by both ends of a branch; only branches on a watch list have them
#pragma once
#include <atomic>
#include <chrono>
#include <unordered_map>

#include "kkt.hpp"
#include "data.hpp"

namespace flex {
using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

struct IpmOpt {
  int verbose = 0, max_iter = 300;
  Clock::time_point until = Clock::time_point::max();
  const std::atomic<bool>* stop = nullptr;  // another way to end it
  double mu0 = 1, kmu = 0.2, thmu = 1.5, keps = 10, tau = 0.99;
  double gap = 1e-6;    // stop: complementarity and priced residual, relative to the objective
  double told = 1e-2;   // dual residual, scaled
  double push = 1e-2;   // distance of a cold start from the voltage limits, relative to the width; a warm start follows
                        // the prices: between buses with almost no impedance a small shift is a huge flow
  double watch = 0.6;   // branches loaded above this share of their limit are watched from the start, 0.85 later
  double rho = 1e-2;    // half this (scaled dollars) for a control or shunt that moves over its whole range: decides
                        // between solutions of the same cost, along which Newton's method would wander
  double free = 1e-8;   // least curvature of a control, relative to the squares of its effect on the flows
  double dth = 1;       // largest change of an angle difference per step
  // negative curvature: once mu <= lmu, up to lfix tries with a shift of the buses at fault only, before shifting all
  int lfix = 6, lmaxn = 30;
  double lsup = 0.1, lfac = 5, lgrow = 8, lmu = 0.1;
};
constexpr double INF = 1e12;

// What one state asks for
struct Spec {
  int c = 0;                              // 0: limits of the base case, 1: emergency limits
  vector<char> sw;                        // branches in service
  vector<char> on;                        // units
  vector<double> plo, phi, tlo, thi;      // units (p.u.), loads (share of p0)
  vector<double> ulo, uhi;                // ratio or phase of every branch
  vector<double> blo, bhi;                // switched susceptance of every bus
  vector<double> ut, bt;                  // values that attract the controls and shunts; empty: where they start
  vector<double> uw;                      // and how strongly, see IpmOpt::rho
  double bw = 0;
  vector<vector<Block>> gb, lb;           // blocks of units and loads that replace those of the net; may be empty
};
struct State {  // a solution and its prices, in the numbering of the net
  vector<double> v, th, b, u, p, q, t, lp, lq;
  vector<double> ly;  // prices of the limits at the two ends of every branch
  double mu = 0;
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

struct Ipm {
  const Net& N;
  IpmOpt o;
  int nb, nl = 0, ne = 0, ref = 0, nt = 0, nc = 0, nm = 0;
  double fs;  // scaled dollars per dollar
  kkt::Solver ls;
  // branches of the pattern, in the order of their edges
  vector<int> id, bi, bj, be, pos;
  vector<char> flip, off;
  // controls
  vector<int> ctl, cbr;
  vector<char> has;  // free in this run
  vector<double> uc, bc, uw, bw;  // where the controls and shunts started, and the weights that hold them there
  vector<double> u, ulo, uhi, zul, zuu, u1, du, dzul, dzuu, Hu, gu, dgu, cu;
  // buses
  vector<double> th, v, b, lam, zvl, zvu, zbl, zbu, pd, qd, vlo, vhi, blo, bhi, th1, v1, b1, dth, dv, db, dlam, dzvl,
      dzvu, dzbl, dzbu;
  vector<char> hasb;
  // segments, by bus
  vector<int> sbeg, ssrc;
  vector<char> skind;  // 0 imbalance, 1 unit P, 2 unit Q, 3 load
  vector<double> t, w, m, aP, aQ, zl, zu, dt, dzl, dzu, t1, iS, rD, i0, i1;
  // watched branches: 2 rows, ns overload segments each
  int ns;
  vector<int> wat, wbr;
  vector<double> rs, ry, sg, zsl, zsu, sW, sC, drs, dry, dsg, dzsl, dzsu, rs1, sg1, Wt, rho, ra;
  // work
  vector<double> F, G, F1, G1, cb, cb1, rh, rh1, H3, J3, r3;
  kkt::AlignedBuf<double> Kd, Ke, rhs, sol, res;
  vector<int> eL, eH, kadj0, kadj;
  double mu = 1, obj = 0, objc = 0, pr = 0, relres = 0;
  int iters = 0, status = 1, nfact = 0;
  double tfac = 0, tsol = 0, tall = 0, lastdw = 0;
  const Spec* sp = nullptr;

  // sw: branches that may be in service in later runs
  Ipm(const Net& n, const vector<char>& sw, int threads = 1) : N(n), nb((int)n.bus.size()), nt(threads) {
    fs = 100 / (1e2 * N.s);
    ns = (int)N.sc.size();
    vector<int> ea, eb, bedge;
    std::unordered_map<int64_t, int> em;
    for (size_t k = 0; k < N.br.size(); ++k)
      if (sw[k] && N.br[k].f != N.br[k].t) {
        const int a = std::min(N.br[k].f, N.br[k].t), c = std::max(N.br[k].f, N.br[k].t);
        auto [it, isnew] = em.try_emplace((int64_t)a << 32 | (unsigned)c, (int)ea.size());
        if (isnew) {
          ea.push_back(a);
          eb.push_back(c);
        }
        id.push_back((int)k);
        bedge.push_back(it->second);
      }
    nl = (int)id.size();
    ne = (int)ea.size();
    ls.dmax = (int64_t)1 << 40;
    ls.analyze(nb, ea, eb, threads);
    vector<int> eo(ne), en(ne);
    vector<int64_t> ep(ne);
    std::iota(eo.begin(), eo.end(), 0);
    std::sort(eo.begin(), eo.end(), [&](int x, int y) { return ls.epos[x] < ls.epos[y]; });
    for (int e = 0; e < ne; ++e) {
      en[eo[e]] = e;
      ep[e] = ls.epos[eo[e]];
    }
    ls.reindex_edges(ep);
    vector<int> bo(nl);
    std::iota(bo.begin(), bo.end(), 0);
    std::sort(bo.begin(), bo.end(),
              [&](int x, int y) { return en[bedge[x]] != en[bedge[y]] ? en[bedge[x]] < en[bedge[y]] : x < y; });
    vector<int> id2(nl);
    be.resize(nl);
    for (int k = 0; k < nl; ++k) {
      id2[k] = id[bo[k]];
      be[k] = en[bedge[bo[k]]];
    }
    id = id2;
    eL.resize(ne);
    eH.resize(ne);
    for (int e = 0; e < ne; ++e) {
      const int a = ls.iperm[ea[e]], c = ls.iperm[eb[e]];
      eL[en[e]] = std::min(a, c);
      eH[en[e]] = std::max(a, c);
    }
    pos.assign(N.br.size(), -1);
    bi.resize(nl);
    bj.resize(nl);
    flip.resize(nl);
    off.assign(nl, 0);
    ctl.assign(nl, -1);
    for (int k = 0; k < nl; ++k) {
      const Branch& r = N.br[id[k]];
      pos[id[k]] = k;
      bi[k] = ls.iperm[r.f];
      bj[k] = ls.iperm[r.t];
      flip[k] = bi[k] > bj[k];
      if (r.type) {
        ctl[k] = (int)cbr.size();
        cbr.push_back(k);
      }
    }
    nc = (int)cbr.size();
    vector<int> deg(nb, 0);
    for (int k = 0; k < nl; ++k) {
      ++deg[bi[k]];
      ++deg[bj[k]];
    }
    ref = (int)(std::max_element(deg.begin(), deg.end()) - deg.begin());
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
    for (auto* x : {&th, &v, &b, &zvl, &zvu, &zbl, &zbu, &pd, &qd, &vlo, &vhi, &blo, &bhi, &th1, &v1, &b1, &dth, &dv,
                    &db, &dzvl, &dzvu, &dzbl, &dzbu})
      x->assign(nb, 0.0);
    lam.assign(2 * nb, 0.0);
    dlam = cb = cb1 = lam;
    hasb.assign(nb, 0);
    bc.assign(nb, 0.0);
    bw = bc;
    uc.assign(nc, 0.0);
    uw = uc;
    for (auto* x : {&u, &ulo, &uhi, &zul, &zuu, &u1, &du, &dzul, &dzuu, &Hu, &gu, &dgu}) x->assign(nc, 0.0);
    cu.assign(7 * nc, 0.0);
    has.assign(nc, 0);
    wat.assign(nl, -1);
    for (auto* x : {&F, &F1}) x->assign(4 * nl, 0.0);
    for (auto* x : {&G, &G1}) x->assign(16 * nl, 0.0);
    H3.assign(6 * nl, 0.0);
  }

  static double seg0(double d, double w_, double mu_) {  // central value of a variable in [0, w] with reduced cost d
    const double D = std::sqrt(d * d * w_ * w_ + 4 * mu_ * mu_), B = d * w_ + 2 * mu_;
    if (B > 0) return std::min(2 * mu_ * w_ / (B + D), w_ * (1 - 1e-9));
    return std::min(std::max(w_ - 2 * mu_ * w_ / (2 * mu_ - d * w_ + D), 1e-9 * w_), w_ * (1 - 1e-9));
  }
  static double interior(double x, double d, double w_, double mu_) {  // x moved to a sensible distance from its bounds
    const double c = seg0(d, w_, mu_), a = std::min(c, 0.05 * w_), e = std::min(w_ - c, 0.05 * w_);
    return std::min(std::max(x, a), w_ - e);
  }

  // coefficients of a branch at control value q and their derivatives
  struct Coef {
    double g, b, gm, bm, bt, K0, K1, K2, D0 = 0, D1 = 0, D2 = 0, E0 = 0, E1 = 0, E2 = 0, phi, du = 0;
  };
  Coef coef(const Branch& r, double q, bool deriv) const {
    Coef c;
    double e, de, dde = 0;
    if (deriv)
      eta_smooth(r, q, e, de, dde);
    else
      r.eta(q, e, de);
    const double k = 1 / e, tau = r.type == 1 ? q : r.tau, z = 1 / tau;
    c.g = r.g;
    c.b = r.b;
    c.gm = r.gm;
    c.bm = r.bm;
    c.bt = r.bt;
    c.phi = r.type == 2 ? q : r.phi;
    c.K0 = k;
    c.K1 = k * z;
    c.K2 = k * z * z;
    if (deriv && r.type) {
      const double k1 = -de * k * k, k2 = (2 * de * de * k - dde) * k * k, z1 = r.type == 1 ? -z * z : 0,
                   z2 = r.type == 1 ? 2 * z * z * z : 0;
      c.D0 = k1;
      c.E0 = k2;
      c.D1 = k1 * z + k * z1;
      c.E1 = k2 * z + 2 * k1 * z1 + k * z2;
      c.D2 = k1 * z * z + 2 * k * z * z1;
      c.E2 = k2 * z * z + 4 * k1 * z * z1 + 2 * k * (z1 * z1 + z * z2);
      c.du = r.type == 2 ? -1 : 0;
    }
    return c;
  }
  vector<Coef> cf, cf1;
  void coefs(const vector<double>& U, vector<Coef>& C, bool all) {
    if ((int)C.size() != nl) {
      C.resize(nl);
      all = true;
    }
    if (all)
      for (int k = 0; k < nl; ++k) C[k] = coef(N.br[id[k]], ctl[k] >= 0 ? U[ctl[k]] : 0, ctl[k] >= 0 && has[ctl[k]]);
    else
      for (int c = 0; c < nc; ++c)
        if (has[c]) C[cbr[c]] = coef(N.br[id[cbr[c]]], U[c], true);
  }
  void flows(const vector<double>& T, const vector<double>& V, const vector<Coef>& C, vector<double>& f,
             vector<double>& g) const {
    for (int k = 0; k < nl; ++k) {
      if (off[k]) continue;
      const Coef& c = C[k];
      const double vi = V[bi[k]], vj = V[bj[k]], d = T[bi[k]] - T[bj[k]] - c.phi, co = std::cos(d), si = std::sin(d);
      const double K1 = c.K1, gc = c.g, bc = c.b, vv = vi * vj;
      // mutual parts without K1, and their derivative in the angle
      const double m[4] = {-gc * co - bc * si, bc * co - gc * si, -gc * co + bc * si, bc * co + gc * si},
                   n[4] = {gc * si - bc * co, -bc * si - gc * co, gc * si + bc * co, -bc * si + gc * co},
                   a[4] = {c.K2 * gc + c.gm, -(c.K2 * bc + c.bm), c.K0 * gc, -(c.K0 * bc + c.bt)},
                   a1[4] = {c.D2 * gc, -c.D2 * bc, c.D0 * gc, -c.D0 * bc};
      double *F_ = &f[4 * k], *G_ = &g[16 * k];
      for (int q = 0; q < 4; ++q) {
        const bool to = q > 1;
        const double vs = to ? vj : vi, x = K1 * m[q];
        F_[q] = a[q] * vs * vs + x * vv;
        G_[4 * q] = K1 * n[q] * vv;
        G_[4 * q + 1] = x * vj + (to ? 0 : 2 * a[q] * vi);
        G_[4 * q + 2] = x * vi + (to ? 2 * a[q] * vj : 0);
        G_[4 * q + 3] = a1[q] * vs * vs + (c.D1 * m[q] + c.du * K1 * n[q]) * vv;
      }
    }
  }

  // ---- variables of a run
  void add_watch(int k) {
    if (wat[k] >= 0) return;
    wat[k] = nm++;
    wbr.push_back(k);
    const double R = N.br[id[k]].R[sp->c];
    ra.push_back(R);
    for (int n = 0; n < ns; ++n) {
      sW.push_back(n + 1 == ns ? INF : N.sc[n].w * R);
      sC.push_back(N.sc[n].c * fs);
    }
  }
  // Ranges and prices from the specification, the start from a state
  void load(const Spec& s, const State& x, double mu_) {
    sp = &s;
    mu = mu_;
    std::fill(db.begin(), db.end(), 0.0);
    std::fill(du.begin(), du.end(), 0.0);
    for (int k = 0; k < nl; ++k) off[k] = !s.sw[id[k]];
    const bool warm = !x.lp.empty() && mu < 1;
    const double push = warm ? 1e-9 : o.push;
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      const Bus& B = N.bus[q];
      vlo[i] = B.lo[s.c];
      vhi[i] = B.hi[s.c];
      if (vhi[i] - vlo[i] < 1e-5) {
        const double c = 0.5 * (vhi[i] + vlo[i]);
        vlo[i] = c - 5e-6;
        vhi[i] = c + 5e-6;
      }
      blo[i] = s.blo[q];
      bhi[i] = s.bhi[q];
      hasb[i] = bhi[i] - blo[i] > 1e-7;
      pd[i] = qd[i] = 0;
      th[i] = x.th[q];
      const double d = push * (vhi[i] - vlo[i]);
      v[i] = std::min(std::max(x.v[q], vlo[i] + d), vhi[i] - d);
      zvl[i] = mu / (v[i] - vlo[i]);
      zvu[i] = mu / (vhi[i] - v[i]);
      lam[2 * i] = x.lp.empty() ? 0 : x.lp[q] * fs;
      lam[2 * i + 1] = x.lq.empty() ? 0 : x.lq[q] * fs;
      if (hasb[i]) {
        b[i] = blo[i] + interior((x.b.empty() ? 0.5 * (blo[i] + bhi[i]) : x.b[q]) - blo[i], -lam[2 * i + 1] * v[i] * v[i],
                                 bhi[i] - blo[i], mu);
        zbl[i] = mu / (b[i] - blo[i]);
        zbu[i] = mu / (bhi[i] - b[i]);
        bc[i] = s.bt.empty() ? b[i] : s.bt[q];
        bw[i] = (s.bw > 0 ? s.bw : o.rho) / ((bhi[i] - blo[i]) * (bhi[i] - blo[i]));
      } else
        b[i] = 0.5 * (blo[i] + bhi[i]);
    }
    const double tr = th[ref];
    for (double& a : th) a -= tr;
    for (int c = 0; c < nc; ++c) {
      const int q = id[cbr[c]];
      ulo[c] = s.ulo[q];
      uhi[c] = s.uhi[q];
      has[c] = uhi[c] - ulo[c] > 1e-7;
      if (has[c]) {
        const double W = uhi[c] - ulo[c], far = warm ? 1e-9 : 0.02;
        u[c] = std::min(std::max(x.u.empty() ? 0.5 * (ulo[c] + uhi[c]) : x.u[q], ulo[c] + far * W), uhi[c] - far * W);
        zul[c] = mu / (u[c] - ulo[c]);
        zuu[c] = mu / (uhi[c] - u[c]);
        uc[c] = s.ut.empty() ? u[c] : s.ut[q];
        uw[c] = (s.uw.empty() ? o.rho : s.uw[q]) / (W * W);
      } else
        u[c] = 0.5 * (ulo[c] + uhi[c]);
    }
    coefs(u, cf, true);
    cf1 = cf;
    // segments
    struct Sg {
      int bus, src;
      char kind;
      double w, m, aP, aQ, x;
    };
    static thread_local vector<Sg> L;
    L.clear();
    objc = 0;
    auto put = [&](int bus, int src, char kind, double w_, double m_, double p_, double q_, double x_) {
      const double d = m_ - p_ * lam[2 * bus] - q_ * lam[2 * bus + 1];
      L.push_back({bus, src, kind, w_, m_, p_, q_, interior(x_, d, w_, mu)});
    };
    for (int i = 0; i < nb; ++i)
      for (int k = 0; k < 2; ++k) {
        const auto& B = k ? N.qc : N.pc;
        for (size_t n = 0; n < B.size(); ++n)
          for (double e : {1.0, -1.0}) put(i, -1, 0, n + 1 == B.size() ? INF : B[n].w, B[n].c * fs, k ? 0 : e, k ? e : 0, 0);
      }
    for (size_t j = 0; j < N.gen.size(); ++j) {
      if (!s.on[j]) continue;
      const Gen& g = N.gen[j];
      const int i = ls.iperm[g.bus];
      const double lo = s.plo[j], hi = std::max(s.phi[j], lo);
      const auto& blk = s.gb.empty() ? g.blk : s.gb[j];
      const bool var = hi - lo > 1e-6;
      const double base = var ? lo : 0.5 * (lo + hi);
      pd[i] -= base;
      objc += cost_up(blk, base) * fs;
      if (var) {
        double at = 0, left = std::min(std::max(x.p[j], lo), hi) - lo;
        pieces(blk, lo, hi, at, [&](double w_, double c_) {
          const double y = std::min(left, w_);
          left -= y;
          put(i, (int)j, 1, w_, c_ * fs, 1, 0, y);
        });
      }
      if (g.qh - g.ql > 1e-6) {
        qd[i] -= g.ql;
        put(i, (int)j, 2, g.qh - g.ql, 0, 0, 1, std::min(std::max(x.q[j], g.ql), g.qh) - g.ql);
      } else
        qd[i] -= 0.5 * (g.ql + g.qh);
    }
    for (size_t j = 0; j < N.load.size(); ++j) {
      const Load& l = N.load[j];
      const int i = ls.iperm[l.bus];
      const double lo = s.tlo[j], hi = std::max(s.thi[j], lo);
      const auto& blk = s.lb.empty() ? l.blk : s.lb[j];
      const double S = std::max(std::fabs(l.p0), std::fabs(l.q0));
      const bool var = (hi - lo) * S > 1e-6;
      const double t0 = var ? lo : 0.5 * (lo + hi);
      pd[i] += l.p0 * t0;
      qd[i] += l.q0 * t0;
      double at = 0;
      if (l.p0 > 1e-9) objc -= benefit(blk, l.p0 * t0) * fs;
      if (!var) continue;
      const double cur = std::min(std::max(x.t[j], lo), hi) - lo;
      if (l.p0 > 1e-3 * S) {
        double left = cur * l.p0;
        pieces(blk, lo * l.p0, hi * l.p0, at, [&](double w_, double c_) {
          const double y = std::min(left, w_);
          left -= y;
          put(i, (int)j, 3, w_, -c_ * fs, -1, -l.q0 / l.p0, y);
        });
      } else  // reactive power only: one piece in units of S
        put(i, (int)j, 4, (hi - lo) * S, 0, -l.p0 / S, -l.q0 / S, cur * S);
    }
    std::stable_sort(L.begin(), L.end(), [](const Sg& a, const Sg& c) { return a.bus < c.bus; });
    const size_t n = L.size();
    sbeg.assign(nb + 1, 0);
    ssrc.resize(n);
    skind.resize(n);
    for (auto* q : {&t, &w, &m, &aP, &aQ, &zl, &zu, &dt, &dzl, &dzu, &t1, &iS, &rD, &i0, &i1}) q->resize(n);
    for (size_t j = 0; j < n; ++j) {
      ++sbeg[L[j].bus + 1];
      ssrc[j] = L[j].src;
      skind[j] = L[j].kind;
      t[j] = L[j].x;
      w[j] = L[j].w;
      m[j] = L[j].m;
      aP[j] = L[j].aP;
      aQ[j] = L[j].aQ;
      zl[j] = mu / t[j];
      zu[j] = mu / (w[j] - t[j]);
    }
    for (int i = 0; i < nb; ++i) sbeg[i + 1] += sbeg[i];
    // watched branches
    flows(th, v, cf, F, G);
    std::fill(wat.begin(), wat.end(), -1);
    nm = 0;
    wbr.clear();
    for (auto* q : {&ra, &sW, &sC}) q->clear();
    rs.clear();
    ry.clear();
    sg.clear();
    from = x.ly.empty() ? nullptr : &x.ly;
    zsl.clear();
    zsu.clear();
    for (int k = 0; k < nl; ++k)
      if (!off[k]) {
        const Branch& r = N.br[id[k]];
        const double R = r.R[s.c], a = std::hypot(F[4 * k], F[4 * k + 1]) / (r.line ? v[bi[k]] : 1),
                     e = std::hypot(F[4 * k + 2], F[4 * k + 3]) / (r.line ? v[bj[k]] : 1);
        if (std::max(a, e) > o.watch * R || (from && (*from)[2 * id[k]] + (*from)[2 * id[k] + 1] > 1)) watch_start(k);
      }
    from = nullptr;
    if (warm) settle();
  }
  const vector<double>* from = nullptr;
  // Warm start: voltages and controls take the distance from their limits that fits the prices
  void settle() {
    dual_residual();
    auto place = [&](double& x, double lo, double hi, double d, double& zl_, double& zu_) {
      const double W = hi - lo, c = seg0(d, W, mu), far = o.push * mu * W;
      x = std::min(std::max(x, lo + std::min(c, far)), hi - std::min(W - c, far));
      zl_ = std::min(mu / (x - lo), std::max(d, 0.0) + 1);
      zu_ = std::min(mu / (hi - x), std::max(-d, 0.0) + 1);
    };
    for (int c = 0; c < nc; ++c)
      if (has[c]) place(u[c], ulo[c], uhi[c], dgu[c], zul[c], zuu[c]);
    coefs(u, cf, true);
    for (int i = 0; i < nb; ++i) {
      const Bus& B = N.bus[ls.perm[i]];
      place(v[i], vlo[i], vhi[i], dg[2 * i + 1] + 2 * v[i] * (B.gs * lam[2 * i] - (B.bs + b[i]) * lam[2 * i + 1]), zvl[i], zvu[i]);
    }
    cf1 = cf;
  }
  void watch_start(int k) {
    add_watch(k);
    const int z = wat[k];
    const bool line = N.br[id[k]].line;
    const double h = std::max(std::hypot(F[4 * k], F[4 * k + 1]) - ra[z] * (line ? v[bi[k]] : 1),
                              std::hypot(F[4 * k + 2], F[4 * k + 3]) - ra[z] * (line ? v[bj[k]] : 1));
    double left = std::max(h, 0.0), yy = 0;
    for (int e = 0; e < 2; ++e) {
      const double s = std::max(-h, 0.01 * ra[z] + 1e-3), y = from ? (*from)[2 * id[k] + e] * fs : 0;
      ry.push_back(std::max(mu / s, y));
      rs.push_back(mu / ry.back());
      yy += y;
    }
    for (int n = 0; n < ns; ++n) {
      const double W = sW[ns * z + n], y = std::min(left, W);
      left -= y;
      sg.push_back(interior(y, sC[ns * z + n] - yy, W, mu));
      zsl.push_back(mu / sg.back());
      zsu.push_back(mu / (W - sg.back()));
    }
  }
  template <class Fn>
  static void pieces(const vector<Block>& B, double lo, double hi, double at, Fn f) {
    // parts of the blocks between lo and hi; parts too narrow to matter join a neighbor
    double w_ = 0, c_ = 0;
    bool have = false;
    for (size_t k = 0; k < B.size() && at < hi - 1e-9; ++k) {
      const double e = k + 1 == B.size() ? hi : std::min(hi, at + B[k].w), x = e - std::max(at, lo);
      at = std::max(at, e);
      if (x <= 0) continue;
      if (have && (std::fabs(B[k].c - c_) < 1e-9 * std::fabs(c_) || w_ < 1e-6 || x < 1e-7)) {
        if (x > w_) c_ = B[k].c;
        w_ += x;
        continue;
      }
      if (have) f(w_, c_);
      w_ = x;
      c_ = B[k].c;
      have = true;
    }
    if (have) f(w_, c_);
  }
  static double benefit(const vector<Block>& B, double p) {
    double r = 0;
    for (size_t k = 0; k < B.size() && p > 0; ++k) {
      const double x = std::min(p, B[k].w);
      r += x * B[k].c;
      p -= x;
    }
    return r;
  }

  // ---- residuals and barrier
  double residuals(const vector<double>& T, const vector<double>& V, const vector<double>& B, const vector<double>& t_,
                   const vector<double>& rs_, const vector<double>& sg_, const vector<Coef>& C, vector<double>& f,
                   vector<double>& g, vector<double>& c, vector<double>& h) {
    flows(T, V, C, f, g);
    double sum = 0, mx = 0;
    h.resize(2 * nm);
    for (int z = 0; z < nm; ++z) {
      const int k = wbr[z];
      const bool line = N.br[id[k]].line;
      double e = 0;
      for (int n = 0; n < ns; ++n) e += sg_[ns * z + n];
      for (int d = 0; d < 2; ++d) {
        const double x = Abs(f[4 * k + 2 * d], f[4 * k + 2 * d + 1], 0.5 * ra[z]).a -
                         ra[z] * (line ? V[d ? bj[k] : bi[k]] : 1) - e + rs_[2 * z + d];
        h[2 * z + d] = x;
        sum += std::fabs(x);
        mx = std::max(mx, std::fabs(x));
      }
    }
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      const double v2 = V[i] * V[i];
      double p = pd[i] + N.bus[q].gs * v2, r = qd[i] - (N.bus[q].bs + B[i]) * v2;
      for (int j = sbeg[i]; j < sbeg[i + 1]; ++j) {
        p -= aP[j] * t_[j];
        r -= aQ[j] * t_[j];
      }
      c[2 * i] = p;
      c[2 * i + 1] = r;
    }
    for (int k = 0; k < nl; ++k)
      if (!off[k]) {
        c[2 * bi[k]] += f[4 * k];
        c[2 * bi[k] + 1] += f[4 * k + 1];
        c[2 * bj[k]] += f[4 * k + 2];
        c[2 * bj[k] + 1] += f[4 * k + 3];
      }
    for (int i = 0; i < 2 * nb; ++i) {
      const double x = std::fabs(c[i]);
      sum += x;
      mx = std::max(mx, x);
    }
    pr = mx;
    return sum;
  }
  double bobj = 0, blog = 0;
  double barrier(const vector<double>& V, const vector<double>& B, const vector<double>& U, const vector<double>& t_,
                 const vector<double>& rs_, const vector<double>& sg_) {
    double f = 0;
    LogSum l;
    for (size_t j = 0; j < t_.size(); ++j) {
      f += m[j] * t_[j];
      l(t_[j] * (w[j] > 0.5 * INF ? 1 : w[j] - t_[j]));
    }
    for (int i = 0; i < nb; ++i) {
      l((V[i] - vlo[i]) * (vhi[i] - V[i]));
      if (hasb[i]) {
        l((B[i] - blo[i]) * (bhi[i] - B[i]));
        f += 0.5 * bw[i] * (B[i] - bc[i]) * (B[i] - bc[i]);
      }
    }
    for (int c = 0; c < nc; ++c)
      if (has[c]) {
        l((U[c] - ulo[c]) * (uhi[c] - U[c]));
        f += 0.5 * uw[c] * (U[c] - uc[c]) * (U[c] - uc[c]);
      }
    for (int z = 0; z < nm; ++z) {
      l(rs_[2 * z] * rs_[2 * z + 1]);
      for (int n = 0; n < ns; ++n) {
        const double x = sg_[ns * z + n];
        f += sC[ns * z + n] * x;
        l(x * (n + 1 == ns ? 1 : sW[ns * z + n] - x));
      }
    }
    bobj = f;
    blog = l.value();
    return f - mu * blog;
  }

  // ---- Newton system
  void prepare() {
    const int n = (int)t.size();
    const double mu_ = mu;
    const double *T = t.data(), *W = w.data(), *L = zl.data(), *U = zu.data(), *M = m.data();
    double *A_ = i0.data(), *B_ = i1.data(), *S_ = iS.data(), *R_ = rD.data();
#pragma omp simd
    for (int j = 0; j < n; ++j) {
      const double p = 1 / T[j], q = 1 / (W[j] - T[j]), S = L[j] * p + U[j] * q;
      A_[j] = p;
      B_[j] = q;
      S_[j] = 1 / (S > 1e-8 ? S : 1e-8);
      R_[j] = M[j] - mu_ * p + mu_ * q;
    }
  }
  int negu = 0;  // controls eliminated with a negative curvature: each takes one from the inertia of the rest
  // exact: keep the true curvature of the controls, even if negative
  // Shift only the buses that carry a direction of negative curvature (as in ../../acopf): for each pivot with a
  // surplus eigenvalue recover d with d'Kd = e < 0 and raise the diagonal where d is large, by enough to make d'Kd
  // positive, or by a factor if those buses are shifted already. One shift for all buses would slow down the whole grid.
  vector<double> dloc, dneg;
  int nloc = 0;
  bool localise() {
    const auto cul = ls.culprits();
    if (cul.empty() || (int)cul.size() > o.lmaxn) return false;
    dneg.resize(4 * (size_t)nb);
    double* d = dneg.data();
    auto size2 = [&](int i) { return d[4 * i] * d[4 * i] + d[4 * i + 1] * d[4 * i + 1]; };
    const vector<double> old(dloc);
    int nfix = 0;
    for (auto& c : cul) {
      if (!(c.e < 0) || !std::isfinite(c.e)) return false;
      ls.curvature(c, d);
      double big = 0, in = 0;
      for (int i = 0; i < nb; ++i) big = std::max(big, size2(i));
      const double lim = o.lsup * o.lsup * big;
      for (int i = 0; i < nb; ++i)
        if (size2(i) >= lim) in += size2(i);
      if (!(in > 0) || !std::isfinite(in)) return false;
      ++nfix;
      const double s = std::max(o.lfac * -c.e / in, 1e-4);
      for (int i = 0; i < nb; ++i)
        if (size2(i) >= lim) dloc[i] = std::max(dloc[i], std::max(old[i] + s, o.lgrow * old[i]));
    }
    nloc = 0;
    for (double x : dloc) nloc += x > 0;
    return nfix > 0;
  }
  void assemble(double dw, bool exact) {
    negu = 0;
    std::memset(Kd.p, 0, 128 * (size_t)nb);
    std::memset(Ke.p, 0, 128 * (size_t)ne);
    std::memset(rhs.p, 0, 32 * (size_t)nb);  // holds the negative right-hand side until the end
    Wt.resize(3 * nm);
    rho.resize(2 * nm);
    J3.resize(8 * nm);
    for (int k = 0; k < nl; ++k) {
      if (off[k]) continue;
      const int i = bi[k], j = bj[k], z = wat[k], cc = ctl[k] >= 0 && has[ctl[k]] ? ctl[k] : -1;
      const Coef& C = cf[k];
      const double *f = &F[4 * k], *g = &G[16 * k], vi = v[i], vj = v[j], vv = vi * vj;
      double nu[4] = {lam[2 * i], lam[2 * i + 1], lam[2 * j], lam[2 * j + 1]};
      double H[4][4] = {}, r[4] = {};
      const int nx = cc >= 0 ? 4 : 3;
      if (z >= 0) {
        const double R = ra[z];
        const bool line = N.br[id[k]].line;
        double D = 0, E = 0;
        const double yy = ry[2 * z] + ry[2 * z + 1];
        for (int n = 0; n < ns; ++n) {
          const int s = ns * z + n;
          const double x = sg[s], q = sW[s] - x, S = zsl[s] / x + zsu[s] / q, rd = sC[s] - yy - mu / x + mu / q;
          D += 1 / S;
          E += rd / S;
        }
        double* a = &J3[8 * z];
        double nrm[2];
        for (int d = 0; d < 2; ++d) {
          const double *fd = f + 2 * d, *gp = g + 8 * d, *gq = gp + 4, y = ry[2 * z + d];
          const Abs ab(fd[0], fd[1], 0.5 * R);
          const double ux = fd[0] * ab.k, uy = fd[1] * ab.k;
          const double M0 = y * (ab.k + ab.e * fd[0] * fd[0]), M1 = y * ab.e * fd[0] * fd[1],
                       M2 = y * (ab.k + ab.e * fd[1] * fd[1]);
          double *ad = a + 4 * d, n2 = 0;
          for (int c = 0; c < 4; ++c) ad[c] = ux * gp[c] + uy * gq[c];
          if (line) {
            ad[1 + d] -= R;
            r[1 + d] -= y * R;
          }
          for (int c = 0; c < nx; ++c) {
            const double p1 = M0 * gp[c] + M1 * gq[c], p2 = M1 * gp[c] + M2 * gq[c];
            for (int e = c; e < nx; ++e) H[c][e] += p1 * gp[e] + p2 * gq[e];
            n2 += ad[c] * ad[c];
          }
          nrm[d] = n2;
          nu[2 * d] += y * ux;
          nu[2 * d + 1] += y * uy;
          rho[2 * z + d] = rh[2 * z + d] + mu / y - rs[2 * z + d] + E;
        }
        // inverse of [e0 + D, D; D, e1 + D], written without cancellation
        const double e0_ = rs[2 * z] / ry[2 * z] + 1e-10 * nrm[0] + 1e-12,
                     e1_ = rs[2 * z + 1] / ry[2 * z + 1] + 1e-10 * nrm[1] + 1e-12, det = D * (e0_ + e1_) + e0_ * e1_,
                     w0 = (e1_ + D) / det, w1 = (e0_ + D) / det, wx = -D / det;
        Wt[3 * z] = w0;
        Wt[3 * z + 1] = wx;
        Wt[3 * z + 2] = w1;
        const double e0 = w0 * rho[2 * z] + wx * rho[2 * z + 1], e1 = wx * rho[2 * z] + w1 * rho[2 * z + 1];
        for (int c = 0; c < nx; ++c) {
          const double p0 = w0 * a[c] + wx * a[4 + c], p1 = wx * a[c] + w1 * a[4 + c];
          for (int e = c; e < nx; ++e) H[c][e] += p0 * a[e] + p1 * a[4 + e];
          r[c] += a[c] * e0 + a[4 + c] * e1;
        }
      }
      for (int c = 0; c < nx; ++c) r[c] += nu[0] * g[c] + nu[1] * g[4 + c] + nu[2] * g[8 + c] + nu[3] * g[12 + c];
      // curvature of the flows
      const double d = th[i] - th[j] - C.phi, co = std::cos(d), si = std::sin(d);
      const double X = -C.g * (nu[0] + nu[2]) + C.b * (nu[1] + nu[3]), Y = C.b * (nu[2] - nu[0]) + C.g * (nu[3] - nu[1]),
                   m0 = X * co + Y * si, m1 = -X * si + Y * co, si_ = C.g * nu[0] - C.b * nu[1],
                   sj_ = C.g * nu[2] - C.b * nu[3];
      H[0][0] -= C.K1 * m0 * vv;
      H[0][1] += C.K1 * m1 * vj;
      H[0][2] += C.K1 * m1 * vi;
      H[1][1] += 2 * (C.K2 * si_ + C.gm * nu[0] - C.bm * nu[1]);
      H[1][2] += C.K1 * m0;
      H[2][2] += 2 * (C.K0 * sj_ - C.bt * nu[3]);
      double J[4][3], n4[4] = {};
      for (int q = 0; q < 4; ++q)
        for (int c = 0; c < 3; ++c) J[q][c] = g[4 * q + c];
      double cr[4] = {}, sgn = 1;
      if (cc >= 0) {
        const double mix = C.D1 * m0 + C.K1 * m1 * C.du;
        H[0][3] += (C.D1 * m1 - C.K1 * m0 * C.du) * vv;
        H[1][3] += 2 * C.D2 * si_ * vi + mix * vj;
        H[2][3] += 2 * C.D0 * sj_ * vj + mix * vi;
        H[3][3] += C.E2 * si_ * vi * vi + C.E0 * sj_ * vj * vj +
                   (C.E1 * m0 + 2 * C.D1 * m1 * C.du - C.K1 * m0 * C.du * C.du) * vv;
        const double a = u[cc] - ulo[cc], e = uhi[cc] - u[cc], S = zul[cc] / a + zuu[cc] / e + uw[cc],
                     n2 = g[3] * g[3] + g[7] * g[7] + g[11] * g[11] + g[15] * g[15],
                     // a control that is almost free would swamp the tiles of its two buses
                     h0 = H[3][3] + S + dw + (nloc ? std::max(dloc[i], dloc[j]) : 0), h1 = std::max(0.1 * S + 1e-6, o.free * n2),
                     h = h0 >= h1 ? h0 : exact && h0 < -h1 ? h0 : h1, ru = r[3] - mu / a + mu / e + uw[cc] * (u[cc] - uc[cc]), ih = 1 / h;
        negu += h < 0;
        sgn = h < 0 ? -1 : 1;
        Hu[cc] = h;
        gu[cc] = ru;
        double* q7 = &cu[7 * cc];
        for (int c = 0; c < 3; ++c) q7[c] = H[c][3];
        for (int q = 0; q < 4; ++q) q7[3 + q] = n4[q] = g[4 * q + 3];
        for (int c = 0; c < 3; ++c) {
          for (int e_ = c; e_ < 3; ++e_) H[c][e_] -= q7[c] * q7[e_] * ih;
          for (int q = 0; q < 4; ++q) J[q][c] -= n4[q] * q7[c] * ih;
          r[c] -= q7[c] * ru * ih;
        }
        for (int q = 0; q < 4; ++q) cr[q] = -n4[q] * ru * ih;
        for (int q = 0; q < 4; ++q) n4[q] *= std::sqrt(std::fabs(ih));
      }
      double *Ki = Kd.p + 16 * (size_t)i, *Kj = Kd.p + 16 * (size_t)j, *Ri = rhs.p + 4 * (size_t)i,
             *Rj = rhs.p + 4 * (size_t)j;
      Ki[0] += H[0][0];
      Ki[1] += H[0][1];
      Ki[5] += H[1][1];
      Ki[2] += J[0][0];
      Ki[3] += J[1][0];
      Ki[6] += J[0][1];
      Ki[7] += J[1][1];
      Ki[10] -= sgn * n4[0] * n4[0];
      Ki[11] -= sgn * n4[0] * n4[1];
      Ki[15] -= sgn * n4[1] * n4[1];
      Kj[0] += H[0][0];
      Kj[1] -= H[0][2];
      Kj[5] += H[2][2];
      Kj[2] -= J[2][0];
      Kj[3] -= J[3][0];
      Kj[6] += J[2][2];
      Kj[7] += J[3][2];
      Kj[10] -= sgn * n4[2] * n4[2];
      Kj[11] -= sgn * n4[2] * n4[3];
      Kj[15] -= sgn * n4[3] * n4[3];
      Ri[0] += r[0];
      Ri[1] += r[1];
      Ri[2] += cr[0];
      Ri[3] += cr[1];
      Rj[0] -= r[0];
      Rj[1] += r[2];
      Rj[2] += cr[2];
      Rj[3] += cr[3];
      double M[16] = {-H[0][0], -H[0][1], -J[0][0], -J[1][0],         // columns: to-bus, rows: from-bus
                      H[0][2],  H[1][2],  J[0][2],  J[1][2],          //
                      J[2][0],  J[2][1],  -sgn * n4[0] * n4[2], -sgn * n4[1] * n4[2],  //
                      J[3][0],  J[3][1],  -sgn * n4[0] * n4[3], -sgn * n4[1] * n4[3]};
      if (i == ref) M[0] = M[4] = M[8] = M[12] = 0;
      if (j == ref) M[0] = M[1] = M[2] = M[3] = 0;
      double* E = Ke.p + 16 * (size_t)be[k];
      if (flip[k])
        for (int q = 0; q < 16; ++q) E[q] += M[q];
      else
        for (int c = 0; c < 4; ++c)
          for (int q = 0; q < 4; ++q) E[c + 4 * q] += M[q + 4 * c];
    }
    for (int i = 0; i < nb; ++i) {
      double *K = Kd.p + 16 * (size_t)i, *R = rhs.p + 4 * (size_t)i;
      const Bus& B = N.bus[ls.perm[i]];
      const double lp = lam[2 * i], lq = lam[2 * i + 1], v_ = v[i], v2 = v_ * v_, bt = B.bs + b[i];
      const double dwi = nloc ? dw + dloc[i] : dw;
      K[0] += dwi;
      K[5] += dwi + 2 * (B.gs * lp - bt * lq);
      K[6] += 2 * B.gs * v_;
      K[7] -= 2 * bt * v_;
      R[1] += 2 * v_ * (B.gs * lp - bt * lq);
      R[2] += cb[2 * i];
      R[3] += cb[2 * i + 1];
      {
        const double a = v_ - vlo[i], e = vhi[i] - v_;
        K[5] += zvl[i] / a + zvu[i] / e;
        R[1] += -mu / a + mu / e;
      }
      if (hasb[i]) {
        const double a = b[i] - blo[i], e = bhi[i] - b[i], S = zbl[i] / a + zbu[i] / e + bw[i],
                     rb = -lq * v2 - mu / a + mu / e + bw[i] * (b[i] - bc[i]),
                     q = 2 * v_ * lq;
        K[5] -= q * q / S;
        K[7] -= v2 * q / S;
        K[15] -= v2 * v2 / S;
        R[1] += q * rb / S;
        R[3] += v2 * rb / S;
      }
      double d2 = 0, dx = 0, d3 = 0, e2 = 0, e3 = 0;
      for (int j = sbeg[i]; j < sbeg[i + 1]; ++j) {
        const double p = aP[j] * iS[j], q = aQ[j] * iS[j], x = rD[j] - aP[j] * lp - aQ[j] * lq;
        d2 += p * aP[j];
        dx += p * aQ[j];
        d3 += q * aQ[j];
        e2 += p * x;
        e3 += q * x;
      }
      K[10] -= d2;
      K[11] -= dx;
      K[15] -= d3;
      R[2] += e2;
      R[3] += e3;
      if (i == ref) {
        K[0] = 1;
        K[1] = K[2] = K[3] = 0;
        R[0] = 0;
      }
      K[4] = K[1];
      K[8] = K[2];
      K[12] = K[3];
      K[9] = K[6];
      K[13] = K[7];
      K[14] = K[11];
      for (int q = 0; q < 4; ++q) R[q] = -R[q];
    }
  }
  vector<double> dg;
  double dual_residual() {
    dg.assign(2 * nb, 0.0);
    double mx = 0;
    for (int k = 0; k < nl; ++k) {
      if (off[k]) continue;
      const int i = bi[k], j = bj[k], z = wat[k];
      const double *f = &F[4 * k], *g = &G[16 * k];
      double nu[4] = {lam[2 * i], lam[2 * i + 1], lam[2 * j], lam[2 * j + 1]}, zv[2] = {0, 0};
      if (z >= 0) {
        for (int d = 0; d < 2; ++d) {
          const double *fd = f + 2 * d, ak = Abs(fd[0], fd[1], 0.5 * ra[z]).k, y = ry[2 * z + d];
          nu[2 * d] += y * fd[0] * ak;
          nu[2 * d + 1] += y * fd[1] * ak;
          if (N.br[id[k]].line) zv[d] -= y * ra[z];
        }
        const double yy = ry[2 * z] + ry[2 * z + 1];
        for (int n = 0; n < ns; ++n) {
          const int s = ns * z + n;
          mx = std::max(mx, std::fabs(sC[s] - yy - zsl[s] + zsu[s]) / std::max(1.0, sC[s] / 100));
        }
      }
      double r[4];
      for (int c = 0; c < 4; ++c) r[c] = nu[0] * g[c] + nu[1] * g[4 + c] + nu[2] * g[8 + c] + nu[3] * g[12 + c];
      dg[2 * i] += r[0];
      dg[2 * j] -= r[0];
      dg[2 * i + 1] += r[1] + zv[0];
      dg[2 * j + 1] += r[2] + zv[1];
      if (const int c = ctl[k]; c >= 0 && has[c]) {
        dgu[c] = r[3] + uw[c] * (u[c] - uc[c]);
        mx = std::max(mx, std::fabs(dgu[c] - zul[c] + zuu[c]));
      }
    }
    for (int i = 0; i < nb; ++i) {
      const Bus& B = N.bus[ls.perm[i]];
      const double lp = lam[2 * i], lq = lam[2 * i + 1];
      if (i != ref) mx = std::max(mx, std::fabs(dg[2 * i]));
      mx = std::max(mx, std::fabs(dg[2 * i + 1] + 2 * v[i] * (B.gs * lp - (B.bs + b[i]) * lq) - zvl[i] + zvu[i]));
      if (hasb[i]) mx = std::max(mx, std::fabs(-lq * v[i] * v[i] - zbl[i] + zbu[i] + bw[i] * (b[i] - bc[i])));
      for (int j = sbeg[i]; j < sbeg[i + 1]; ++j)
        mx = std::max(mx, std::fabs(m[j] - aP[j] * lp - aQ[j] * lq - zl[j] + zu[j]) / std::max(1.0, std::fabs(m[j]) / 100));
    }
    return mx;
  }
  void kmul(const double* x, const double* bb, double* r) const {  // r = bb - K x
    for (int i = 0; i < nb; ++i) {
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
  }
  void solve_system() {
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
  void expand() {
    for (int i = 0; i < nb; ++i) {
      const double* x = sol.p + 4 * (size_t)i;
      dth[i] = i == ref ? 0 : x[0];
      dv[i] = x[1];
      dlam[2 * i] = x[2];
      dlam[2 * i + 1] = x[3];
      const double a = v[i] - vlo[i], e = vhi[i] - v[i];
      dzvl[i] = mu / a - zvl[i] - zvl[i] / a * dv[i];
      dzvu[i] = mu / e - zvu[i] + zvu[i] / e * dv[i];
      if (hasb[i]) {
        const double p = b[i] - blo[i], q = bhi[i] - b[i], S = zbl[i] / p + zbu[i] / q + bw[i],
                     v2 = v[i] * v[i], lq = lam[2 * i + 1], rb = -lq * v2 - mu / p + mu / q + bw[i] * (b[i] - bc[i]);
        db[i] = (-rb + v2 * x[3] + 2 * v[i] * lq * dv[i]) / S;
        dzbl[i] = mu / p - zbl[i] - zbl[i] / p * db[i];
        dzbu[i] = mu / q - zbu[i] + zbu[i] / q * db[i];
      }
      const double yp = lam[2 * i] + x[2], yq = lam[2 * i + 1] + x[3];
      for (int j = sbeg[i]; j < sbeg[i + 1]; ++j) {
        const double d = (aP[j] * yp + aQ[j] * yq - rD[j]) * iS[j];
        dt[j] = d;
        dzl[j] = mu * i0[j] - zl[j] - zl[j] * i0[j] * d;
        dzu[j] = mu * i1[j] - zu[j] + zu[j] * i1[j] * d;
      }
    }
    for (int c = 0; c < nc; ++c) {
      du[c] = 0;
      if (!has[c]) continue;
      const int k = cbr[c];
      if (off[k]) {  // out of service: only the barrier acts
        const double a = u[c] - ulo[c], e = uhi[c] - u[c];
        dzul[c] = mu / a - zul[c];
        dzuu[c] = mu / e - zuu[c];
        continue;
      }
      const int i = bi[k], j = bj[k];
      const double* q = &cu[7 * c];
      du[c] = -(gu[c] + q[0] * (dth[i] - dth[j]) + q[1] * dv[i] + q[2] * dv[j] + q[3] * dlam[2 * i] +
                q[4] * dlam[2 * i + 1] + q[5] * dlam[2 * j] + q[6] * dlam[2 * j + 1]) /
              Hu[c];
      const double a = u[c] - ulo[c], e = uhi[c] - u[c];
      dzul[c] = mu / a - zul[c] - zul[c] / a * du[c];
      dzuu[c] = mu / e - zuu[c] + zuu[c] / e * du[c];
    }
    for (int z = 0; z < nm; ++z) {
      const int k = wbr[z], c = ctl[k];
      const double d[4] = {dth[bi[k]] - dth[bj[k]], dv[bi[k]], dv[bj[k]], c >= 0 && has[c] ? du[c] : 0},
                   *a = &J3[8 * z];
      double e[2];
      for (int s = 0; s < 2; ++s)
        e[s] = a[4 * s] * d[0] + a[4 * s + 1] * d[1] + a[4 * s + 2] * d[2] + a[4 * s + 3] * d[3] + rho[2 * z + s];
      const double y0 = Wt[3 * z] * e[0] + Wt[3 * z + 1] * e[1], y1 = Wt[3 * z + 1] * e[0] + Wt[3 * z + 2] * e[1];
      dry[2 * z] = y0;
      dry[2 * z + 1] = y1;
      for (int s = 2 * z; s < 2 * z + 2; ++s) drs[s] = mu / ry[s] - rs[s] - rs[s] / ry[s] * dry[s];
      const double yy = ry[2 * z] + ry[2 * z + 1];
      for (int s = ns * z; s < ns * z + ns; ++s) {
        const double x = sg[s], q = sW[s] - x, S = zsl[s] / x + zsu[s] / q, rd = sC[s] - yy - mu / x + mu / q;
        dsg[s] = (y0 + y1 - rd) / S;
        dzsl[s] = mu / x - zsl[s] - zsl[s] / x * dsg[s];
        dzsu[s] = mu / q - zsu[s] + zsu[s] / q * dsg[s];
      }
    }
  }
  template <class Fn>
  void pairs(Fn f) {  // f(x, dx, z, dz) for every variable but the segments
    for (int i = 0; i < nb; ++i) {
      f(v[i] - vlo[i], dv[i], zvl[i], dzvl[i]);
      f(vhi[i] - v[i], -dv[i], zvu[i], dzvu[i]);
      if (hasb[i]) {
        f(b[i] - blo[i], db[i], zbl[i], dzbl[i]);
        f(bhi[i] - b[i], -db[i], zbu[i], dzbu[i]);
      }
    }
    for (int c = 0; c < nc; ++c)
      if (has[c]) {
        f(u[c] - ulo[c], du[c], zul[c], dzul[c]);
        f(uhi[c] - u[c], -du[c], zuu[c], dzuu[c]);
      }
    for (int z = 0; z < nm; ++z) {
      for (int s = 2 * z; s < 2 * z + 2; ++s) f(rs[s], drs[s], ry[s], dry[s]);
      for (int s = ns * z; s < ns * z + ns; ++s) {
        f(sg[s], dsg[s], zsl[s], dzsl[s]);
        f(sW[s] - sg[s], -dsg[s], zsu[s], dzsu[s]);
      }
    }
  }

  int solve() {
    int r = 0;
    ls.pool.region(nt, [&] { r = run(); });
    return r;
  }
  int run() {
    const auto t0 = Clock::now();
    iters = nfact = 0;
    tfac = tsol = 0;
    lastdw = 0;
    nloc = 0;
    dloc.assign(nb, 0.0);
    status = iterate();
    tall += since(t0);
    return status;
  }
  // branches that come close to their limit get their rows; returns their number
  int watch_more(double share) {
    int add = 0;
    for (int k = 0; k < nl; ++k)
      if (!off[k] && wat[k] < 0) {
        const Branch& r = N.br[id[k]];
        const double R = share * r.R[sp->c], *f = &F[4 * k], a = R * (r.line ? v[bi[k]] : 1),
                     e = R * (r.line ? v[bj[k]] : 1);
        if (f[0] * f[0] + f[1] * f[1] > a * a || f[2] * f[2] + f[3] * f[3] > e * e) {
          watch_start(k);
          ++add;
        }
      }
    return add;
  }
  int iterate() {
    double th0 = residuals(th, v, b, t, rs, sg, cf, F, G, cb, rh);
    vector<std::pair<double, double>> filt;
    const double thmax = 1e4 * std::max(1.0, th0), thmin = 1e-4 * std::max(1.0, th0);
    int fails = 0, small = 0;
    size_t ncomp = 2 * t.size() + 2 * (size_t)nb;
    for (int i = 0; i < nb; ++i) ncomp += 2 * hasb[i];
    for (int c = 0; c < nc; ++c) ncomp += 2 * has[c];
    const double pc = 1.0 * fs * std::max(N.pc[0].c, N.qc[0].c);
    bool first = true;
    double prn = pr;
    for (;; ++iters) {
      if (watch_more(0.85) || !iters) {
        th0 = residuals(th, v, b, t, rs, sg, cf, F, G, cb, rh);
        prn = pr;
        filt.clear();
        first = true;
        for (auto* x : {&drs, &dry, &rs1}) x->resize(2 * nm);
        for (auto* x : {&dsg, &dzsl, &dzsu, &sg1}) x->resize(ns * nm);
      }
      double cmax = 0, cmin = 1e300, csum = 0;
      auto comp = [&](double c) {
        cmax = std::max(cmax, c);
        cmin = std::min(cmin, c);
        csum += c;
      };
      pairs([&](double x, double, double z, double) { comp(x * z); });
      {
        double hi = cmax, lo = cmin, s = 0;
        const int n = (int)t.size();
#pragma omp simd reduction(max : hi) reduction(min : lo) reduction(+ : s)
        for (int j = 0; j < n; ++j) {
          const double c = t[j] * zl[j], e = (w[j] - t[j]) * zu[j], x = c > e ? c : e, y = c < e ? c : e;
          hi = hi > x ? hi : x;
          lo = lo < y ? lo : y;
          s += c + e;
        }
        cmax = hi;
        cmin = lo;
        csum += s;
      }
      const double dr = dual_residual(), d_ = dr / 100;
      if (first) barrier(v, b, u, t, rs, sg);
      first = false;
      obj = bobj;
      const double lsum = blog, fo = std::max(std::fabs(obj + objc), 1.0);
      if (!std::isfinite(dr + obj + th0)) return 3;
      // the residual in dollars: at the price of an imbalance, or of the limit of the branch
      double rc = 0;
      for (int i = 0; i < 2 * nb; ++i) rc += pc * std::fabs(cb[i]);
      for (int s = 0; s < 2 * nm; ++s) rc += ry[s] * std::fabs(rh[s]);
      if (rc <= o.gap * fo && dr <= o.told * 100 && csum <= o.gap * fo) return 0;
      if (iters >= o.max_iter || Clock::now() > o.until || (o.stop && *o.stop)) return 1;
      const double mumin = 0.3 * o.gap * fo / (ncomp + (2 + 2 * ns) * (size_t)nm), mu_old = mu;
      for (; mu > mumin;) {
        const double e = std::max(std::max(std::min(prn, 3 * rc / (double)ncomp), d_), std::max(cmax - mu, mu - cmin) / 10);
        if (e > o.keps * mu) break;
        mu = std::max(mumin, std::min(o.kmu * mu, std::pow(mu, o.thmu)));
      }
      if (mu < mu_old) filt.clear();
      if (o.verbose > 1)
        std::printf("%3d f=%.8e pr=%.1e th=%.1e du=%.1e mu=%.1e c=[%.0e,%.0e]", iters, (obj + objc) / fs, prn, th0, dr, mu,
                    cmin, cmax);
      double dw = lastdw > 1e-3 ? lastdw / 3 : 0;
      bool ok = false;
      if (nloc) {
        nloc = 0;
        for (double& d : dloc) {
          d = d > 3e-3 ? d / 3 : 0;
          nloc += d > 0;
        }
      }
      prepare();
      for (int tr = 0, nl_ = 0; tr < 40; ++tr) {
        assemble(dw, tr == 0);
        const auto tf = Clock::now();
        ls.factor(Kd.p, Ke.p, 1e-10);
        ++nfact;
        tfac += since(tf);
        if (ls.neg + negu <= 2 * nb) {
          ok = true;
          break;
        }
        if (tr == 0 && negu) continue;
        if (mu <= o.lmu && nl_ < o.lfix && localise()) {
          ++nl_;
          continue;
        }
        dw = dw == 0 ? (lastdw == 0 ? 1e-1 : std::max(1e-6, lastdw / 3)) : dw * (lastdw == 0 ? 20 : 8);
      }
      if (!ok) return 4;
      lastdw = dw;
      solve_system();
      expand();
      const double tau = std::max(o.tau, 1 - mu);
      double ap = 1, ad = 1;
      pairs([&](double x, double dx, double z, double dz) {
        if (dx < 0 && -tau * x > ap * dx) ap = -tau * x / dx;
        if (dz < 0 && -tau * z > ad * dz) ad = -tau * z / dz;
      });
      {
        double p = 0, q = 0;
        const int n = (int)t.size();
#pragma omp simd reduction(max : p, q)
        for (int j = 0; j < n; ++j) {
          const double a = -dt[j] * i0[j], c = dt[j] * i1[j], e = -dzl[j] / zl[j], f = -dzu[j] / zu[j], x = a > c ? a : c,
                       y = e > f ? e : f;
          p = p > x ? p : x;
          q = q > y ? q : y;
        }
        if (p * ap > tau) ap = tau / p;
        if (q * ad > tau) ad = tau / q;
      }
      {
        double q = 0;
        for (int k = 0; k < nl; ++k)
          if (!off[k]) q = std::max(q, std::fabs(dth[bi[k]] - dth[bj[k]]));
        if (q > o.dth) ap = std::min(ap, o.dth / q);
      }
      const double ph0 = obj - mu * lsum;
      double dphi = 0;
      pairs([&](double x, double dx, double, double) { dphi -= mu * dx / x; });
      for (size_t j = 0; j < t.size(); ++j) dphi += dt[j] * rD[j];
      for (int s = 0; s < ns * nm; ++s) dphi += sC[s] * dsg[s];
      for (int i = 0; i < nb; ++i)
        if (hasb[i]) dphi += bw[i] * (b[i] - bc[i]) * db[i];
      for (int c = 0; c < nc; ++c)
        if (has[c]) dphi += uw[c] * (u[c] - uc[c]) * du[c];
      double a = ap, tn = 0, ph = 0;
      bool acc = false, ft = false;
      int nls = 0;
      auto mv = [&](vector<double>& y, const vector<double>& x, const vector<double>& d) {
        const size_t n = x.size();
        for (size_t i = 0; i < n; ++i) y[i] = x[i] + a * d[i];
      };
      for (; nls < 25; ++nls, a *= 0.5) {
        mv(th1, th, dth);
        mv(v1, v, dv);
        mv(b1, b, db);
        mv(t1, t, dt);
        mv(rs1, rs, drs);
        mv(sg1, sg, dsg);
        mv(u1, u, du);
        coefs(u1, cf1, false);
        tn = residuals(th1, v1, b1, t1, rs1, sg1, cf1, F1, G1, cb1, rh1);
        ph = barrier(v1, b1, u1, t1, rs1, sg1);
        if (!std::isfinite(tn + ph) || tn > thmax) continue;
        bool dom = false;
        for (auto& f : filt) dom |= tn >= f.first && ph >= f.second;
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
        std::printf(" dw=%.0e(%d) rr=%.0e ap=%.1e ad=%.1e a=%.1e ls=%d%s\n", dw, nloc, relres, ap, ad, a, nls,
                    acc ? (ft ? "f" : "h") : "FAIL");
      if (!acc) {
        if (++fails > 5) return 5;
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
      u.swap(u1);
      cf.swap(cf1);
      F.swap(F1);
      G.swap(G1);
      cb.swap(cb1);
      rh.swap(rh1);
      th0 = tn;
      prn = pr;
      const double kp = mu < 1e-4 ? 1e6 : 1e3;
      for (size_t i = 0; i < lam.size(); ++i) lam[i] += a * dlam[i];
      auto up = [&](double& z, double dz, double x) {
        const double q = mu / x;
        z = std::min(std::max(z + ad * dz, q / kp), q * kp);
      };
      {
        const int n = (int)t.size();
        const double lo = mu / kp, hi = mu * kp;
#pragma omp simd
        for (int j = 0; j < n; ++j) {
          const double p = 1 / t[j], q = 1 / (w[j] - t[j]);
          double z = zl[j] + ad * dzl[j];
          z = z > lo * p ? z : lo * p;
          zl[j] = z < hi * p ? z : hi * p;
          z = zu[j] + ad * dzu[j];
          z = z > lo * q ? z : lo * q;
          zu[j] = z < hi * q ? z : hi * q;
        }
      }
      for (int i = 0; i < nb; ++i) {
        up(zvl[i], dzvl[i], v[i] - vlo[i]);
        up(zvu[i], dzvu[i], vhi[i] - v[i]);
        if (hasb[i]) {
          up(zbl[i], dzbl[i], b[i] - blo[i]);
          up(zbu[i], dzbu[i], bhi[i] - b[i]);
        }
      }
      for (int c = 0; c < nc; ++c)
        if (has[c]) {
          up(zul[c], dzul[c], u[c] - ulo[c]);
          up(zuu[c], dzuu[c], uhi[c] - u[c]);
        }
      for (int s = 0; s < 2 * nm; ++s) up(ry[s], dry[s], rs[s]);
      for (int s = 0; s < ns * nm; ++s) {
        up(zsl[s], dzsl[s], sg[s]);
        up(zsu[s], dzsu[s], sW[s] - sg[s]);
      }
      if (small > 8) return 6;
    }
  }
  // the state in the numbering of the net
  State state() const {
    State x;
    x.mu = mu;
    for (auto* q : {&x.v, &x.th, &x.b, &x.lp, &x.lq}) q->resize(nb);
    x.u.assign(N.br.size(), 0.0);
    x.p.assign(N.gen.size(), 0.0);
    x.q.assign(N.gen.size(), 0.0);
    x.t.assign(N.load.size(), 0.0);
    for (int i = 0; i < nb; ++i) {
      const int q = ls.perm[i];
      x.v[q] = v[i];
      x.th[q] = th[i];
      x.b[q] = b[i];
      x.lp[q] = lam[2 * i] / fs;
      x.lq[q] = lam[2 * i + 1] / fs;
    }
    x.ly.assign(2 * N.br.size(), 0.0);
    for (int z = 0; z < nm; ++z)
      for (int e = 0; e < 2; ++e) x.ly[2 * id[wbr[z]] + e] = ry[2 * z + e] / fs;
    for (size_t j = 0; j < N.br.size(); ++j) {
      const Branch& r = N.br[j];
      x.u[j] = std::min(std::max(r.at(r.st0), sp->ulo[j]), sp->uhi[j]);
      if (pos[j] >= 0 && ctl[pos[j]] >= 0) x.u[j] = u[ctl[pos[j]]];
    }
    for (size_t j = 0; j < N.gen.size(); ++j)
      if (sp->on[j]) {
        const Gen& g = N.gen[j];
        const double lo = sp->plo[j], hi = std::max(sp->phi[j], lo);
        x.p[j] = hi - lo > 1e-6 ? lo : 0.5 * (lo + hi);
        x.q[j] = g.qh - g.ql > 1e-6 ? g.ql : 0.5 * (g.ql + g.qh);
      }
    for (size_t j = 0; j < N.load.size(); ++j) {
      const Load& l = N.load[j];
      const double lo = sp->tlo[j], hi = std::max(sp->thi[j], lo),
                   S = std::max(std::fabs(l.p0), std::fabs(l.q0));
      x.t[j] = (hi - lo) * S > 1e-6 ? lo : 0.5 * (lo + hi);
    }
    for (size_t j = 0; j < t.size(); ++j) {
      const int s = ssrc[j];
      if (skind[j] == 1) x.p[s] += t[j];
      if (skind[j] == 2) x.q[s] += t[j];
      if (skind[j] == 3) x.t[s] += t[j] / N.load[s].p0;
      if (skind[j] == 4) x.t[s] += t[j] / std::max(std::fabs(N.load[s].p0), std::fabs(N.load[s].q0));
    }
    return x;
  }
};
}  // namespace flex
