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

// Power flow after an outage. All outages share the Jacobian factors of the base case; bus type changes and
// the lost branch alter a few blocks, so only the fronts between those buses and the root are factored again.
#pragma once
#include <atomic>
#include <mutex>

#include "base.hpp"

namespace scopf {

// Multifrontal LU with 2x2 blocks (th, v) x (P, Q), on the symbolic analysis of the interior-point solver.
struct GridLU {
  const kkt::Solver& a;
  int ns;
  vector<int64_t> pp, cp;  // offsets of the factor panel and the update block of each front
  vector<double> P, C;     // panel: 2w rows of length d, then 2m rows of length 2w
  vector<double> Ad,
      Ae;  // blocks (row major): diagonal 4 per bus; per edge: 4 (hi row, lo column), 4 (lo row, hi column)
  vector<int> eb, ee, el;  // edges by earlier bus: eb pointers, ee edge, el local index of the later bus in the front
  int dmax = 0;
  explicit GridLU(const BaseIpm& B) : a(B.ls) {
    ns = (int)a.sc.size() - 1;
    pp.assign(ns + 1, 0);
    cp.assign(ns + 1, 0);
    for (int s = 0; s < ns; ++s) {
      const int64_t w = a.sc[s + 1] - a.sc[s], m = a.rp[s + 1] - a.rp[s];
      pp[s + 1] = pp[s] + 4 * w * (w + m) + 4 * m * w;
      cp[s + 1] = cp[s] + 4 * m * m;
      dmax = std::max(dmax, (int)(2 * (w + m)));
    }
    P.resize(pp[ns]);
    C.resize(cp[ns]);
    Ad.resize(4 * (size_t)B.nb);
    Ae.resize(8 * (size_t)B.ne);
    eb.assign(B.nb + 1, 0);
    ee.resize(B.ne);
    el.resize(B.ne);
    vector<int> lo(B.ne), hi(B.ne);
    for (int k = 0; k < B.nl; ++k) {
      lo[B.be[k]] = std::min(B.bi[k], B.bj[k]);
      hi[B.be[k]] = std::max(B.bi[k], B.bj[k]);
    }
    for (int e = 0; e < B.ne; ++e) ++eb[lo[e] + 1];
    for (int i = 0; i < B.nb; ++i) eb[i + 1] += eb[i];
    vector<int> f(eb.begin(), eb.end() - 1);
    for (int e = 0; e < B.ne; ++e) {
      const int q = f[lo[e]]++, s = a.sno[lo[e]], h = hi[e];
      ee[q] = e;
      el[q] = h < a.sc[s + 1] ? h - a.sc[s]
                              : a.sc[s + 1] - a.sc[s] +
                                    (int)(std::lower_bound(a.rows.begin() + a.rp[s], a.rows.begin() + a.rp[s + 1], h) -
                                          (a.rows.begin() + a.rp[s]));
    }
  }
  // changed blocks of one outage, looked up by bus or edge
  struct Delta {
    vector<std::pair<int, std::array<double, 4>>> d;
    vector<std::pair<int, std::array<double, 8>>> e;
  };
  void front(int s, double* F, const Delta* D, const vector<double*>* cbs, double* panel, double* cb,
             const double* Ad_ = nullptr, const double* Ae_ = nullptr) const {
    if (!Ad_) {
      Ad_ = Ad.data();
      Ae_ = Ae.data();
    }
    const int w = a.sc[s + 1] - a.sc[s], m = (int)(a.rp[s + 1] - a.rp[s]), d = 2 * (w + m), W = 2 * w;
    std::memset(F, 0, sizeof(double) * d * d);
    for (int j = 0; j < w; ++j) {
      const int c = a.sc[s] + j;
      const double* x = Ad_ + 4 * (size_t)c;
      double* f = F + 2 * j * d + 2 * j;
      f[0] = x[0];
      f[1] = x[1];
      f[d] = x[2];
      f[d + 1] = x[3];
      if (D)
        for (auto& q : D->d)
          if (q.first == c) {
            f[0] += q.second[0];
            f[1] += q.second[1];
            f[d] += q.second[2];
            f[d + 1] += q.second[3];
          }
      for (int q = eb[c]; q < eb[c + 1]; ++q) {
        const double* y = Ae_ + 8 * (size_t)ee[q];
        double* l = F + 2 * el[q] * d + 2 * j;
        double* u = F + 2 * j * d + 2 * el[q];
        l[0] += y[0];
        l[1] += y[1];
        l[d] += y[2];
        l[d + 1] += y[3];
        u[0] += y[4];
        u[1] += y[5];
        u[d] += y[6];
        u[d + 1] += y[7];
        if (D)
          for (auto& z : D->e)
            if (z.first == ee[q]) {
              const auto& t = z.second;
              l[0] += t[0];
              l[1] += t[1];
              l[d] += t[2];
              l[d + 1] += t[3];
              u[0] += t[4];
              u[1] += t[5];
              u[d] += t[6];
              u[d + 1] += t[7];
            }
      }
    }
    for (int q = a.chp[s]; q < a.chp[s + 1]; ++q) {
      const int c = a.ch[q], mc = (int)(a.rp[c + 1] - a.rp[c]);
      const int* r = &a.rel[a.rp[c]];
      const double* X = cbs && (*cbs)[c] ? (*cbs)[c] : C.data() + cp[c];
      for (int i = 0; i < mc; ++i) {
        double *f0 = F + 2 * r[i] * d, *f1 = f0 + d;
        const double *x0 = X + 4 * i * mc, *x1 = x0 + 2 * mc;
        for (int j = 0; j < mc; ++j) {
          const int z = 2 * r[j];
          f0[z] += x0[2 * j];
          f0[z + 1] += x0[2 * j + 1];
          f1[z] += x1[2 * j];
          f1[z + 1] += x1[2 * j + 1];
        }
      }
    }
    // eliminate W scalars, two at a time; the inverse of each 2x2 pivot replaces it
    for (int p = 0; p < W; p += 2) {
      double *r0 = F + p * d, *r1 = r0 + d;
      const double x = r0[p], y = r0[p + 1], z = r1[p], t = r1[p + 1], id = 1 / (x * t - y * z);
      const double i00 = t * id, i01 = -y * id, i10 = -z * id, i11 = x * id;
      r0[p] = i00;
      r0[p + 1] = i01;
      r1[p] = i10;
      r1[p + 1] = i11;
      for (int i = p + 2; i < d; ++i) {
        double* r = F + i * d;
        const double a0 = r[p], a1 = r[p + 1];
        if (a0 == 0 && a1 == 0) continue;
        const double l0 = a0 * i00 + a1 * i10, l1 = a0 * i01 + a1 * i11;
        r[p] = l0;
        r[p + 1] = l1;
#pragma omp simd
        for (int j = p + 2; j < d; ++j) r[j] -= l0 * r0[j] + l1 * r1[j];
      }
    }
    std::memcpy(panel, F, sizeof(double) * W * d);
    for (int i = 0; i < 2 * m; ++i) std::memcpy(panel + W * d + i * W, F + (W + i) * d, sizeof(double) * W);
    for (int i = 0; i < 2 * m; ++i) std::memcpy(cb + i * 2 * m, F + (W + i) * d + W, sizeof(double) * 2 * m);
  }
  void factor() {
    vector<char> done;  // fronts by level: children before parents
    vector<int> lev(ns, 0);
    int top = 0;
    for (int s = 0; s < ns; ++s) {
      if (a.spar[s] >= 0) lev[a.spar[s]] = std::max(lev[a.spar[s]], lev[s] + 1);
      top = std::max(top, lev[s]);
    }
    vector<vector<int>> L(top + 1);
    for (int s = 0; s < ns; ++s) L[lev[s]].push_back(s);
#pragma omp parallel
    {
      vector<double> F((size_t)dmax * dmax);
      for (auto& l : L) {
#pragma omp for schedule(dynamic, 16)
        for (int q = 0; q < (int)l.size(); ++q) front(l[q], F.data(), nullptr, nullptr, &P[pp[l[q]]], &C[cp[l[q]]]);
      }
    }
  }
  // solve in place; pan: replaced panels
  void solve(double* x, const vector<double*>* pan) const {
    double g[4096];
    for (int s = 0; s < ns; ++s) {
      const int w = a.sc[s + 1] - a.sc[s], m = (int)(a.rp[s + 1] - a.rp[s]), W = 2 * w, d = W + 2 * m;
      const double* p = pan && (*pan)[s] ? (*pan)[s] : &P[pp[s]];
      double* y = x + 2 * a.sc[s];
      const int* r = &a.rows[a.rp[s]];
      for (int i = 2; i < W; i += 2)
        for (int j = 0; j < i; ++j) {
          y[i] -= p[i * d + j] * y[j];
          y[i + 1] -= p[(i + 1) * d + j] * y[j];
        }
      const double* l = p + W * d;
      if (W == 2) {
        const double y0 = y[0], y1 = y[1];
        for (int i = 0; i < m; ++i, l += 4) {
          x[2 * r[i]] -= l[0] * y0 + l[1] * y1;
          x[2 * r[i] + 1] -= l[2] * y0 + l[3] * y1;
        }
      } else
        for (int i = 0; i < 2 * m; ++i, l += W) {
          double t = 0;
          for (int j = 0; j < W; ++j) t += l[j] * y[j];
          x[2 * r[i >> 1] + (i & 1)] -= t;
        }
    }
    for (int s = ns - 1; s >= 0; --s) {
      const int w = a.sc[s + 1] - a.sc[s], m = (int)(a.rp[s + 1] - a.rp[s]), W = 2 * w, d = W + 2 * m;
      const double* p = pan && (*pan)[s] ? (*pan)[s] : &P[pp[s]];
      double* y = x + 2 * a.sc[s];
      const int* r = &a.rows[a.rp[s]];
      for (int i = 0; i < m; ++i) {
        g[2 * i] = x[2 * r[i]];
        g[2 * i + 1] = x[2 * r[i] + 1];
      }
      for (int i = W - 2; i >= 0; i -= 2) {
        const double *u0 = p + i * d, *u1 = u0 + d;
        double t0 = y[i], t1 = y[i + 1];
        for (int j = i + 2; j < W; ++j) {
          t0 -= u0[j] * y[j];
          t1 -= u1[j] * y[j];
        }
        for (int j = 0; j < 2 * m; ++j) {
          t0 -= u0[W + j] * g[j];
          t1 -= u1[W + j] * g[j];
        }
        y[i] = u0[i] * t0 + u0[i + 1] * t1;
        y[i + 1] = u1[i] * t0 + u1[i + 1] * t1;
      }
    }
  }
  // transposed solve with the base factors
  void solve_t(double* x, const vector<double*>* pan = nullptr) const {
    for (int s = 0; s < ns; ++s) {
      const int w = a.sc[s + 1] - a.sc[s], m = (int)(a.rp[s + 1] - a.rp[s]), W = 2 * w, d = W + 2 * m;
      const double* p = pan && (*pan)[s] ? (*pan)[s] : &P[pp[s]];
      double* y = x + 2 * a.sc[s];
      const int* r = &a.rows[a.rp[s]];
      for (int i = 0; i < W; i += 2) {
        const double *u0 = p + i * d, *u1 = u0 + d;
        const double t0 = y[i], t1 = y[i + 1];
        const double z0 = u0[i] * t0 + u1[i] * t1, z1 = u0[i + 1] * t0 + u1[i + 1] * t1;
        y[i] = z0;
        y[i + 1] = z1;
        for (int j = i + 2; j < W; ++j) y[j] -= u0[j] * z0 + u1[j] * z1;
        for (int j = 0; j < m; ++j) {
          x[2 * r[j]] -= u0[W + 2 * j] * z0 + u1[W + 2 * j] * z1;
          x[2 * r[j] + 1] -= u0[W + 2 * j + 1] * z0 + u1[W + 2 * j + 1] * z1;
        }
      }
    }
    for (int s = ns - 1; s >= 0; --s) {
      const int w = a.sc[s + 1] - a.sc[s], m = (int)(a.rp[s + 1] - a.rp[s]), W = 2 * w, d = W + 2 * m;
      const double* p = pan && (*pan)[s] ? (*pan)[s] : &P[pp[s]];
      double* y = x + 2 * a.sc[s];
      const int* r = &a.rows[a.rp[s]];
      const double* l = p + W * d;
      for (int i = 0; i < 2 * m; ++i, l += W) {
        const double t = x[2 * r[i >> 1] + (i & 1)];
        for (int j = 0; j < W; ++j) y[j] -= l[j] * t;
      }
      for (int i = W - 1; i >= 2; --i) {
        const int top = i & ~1;
        for (int j = 0; j < top; ++j) y[j] -= p[i * d + j] * y[i];
      }
    }
  }
};

struct Hit {
  int br, side;
  double P, Q, v, over;
};  // branch side in the solver's numbering, its flow, voltage and overload
struct VHit {
  int bus;
  bool up;
  double v, over;
};  // bus voltage beyond (or close to) its emergency limit
struct CtgOut {
  double pen = 0, bal = 0, vio = 0, delta = 0, lack = 0;
  int its = 0, nref = 0, nfull = 0, nsw = 0, nrep = 0, status = 0;  // vio: largest voltage violation
  vector<Hit> hit;
  vector<VHit> vhit;
  // nothing to gain by optimizing: feasible, and overloads only where they are as cheap as relieving them
  bool settled(double b2) const {
    if (status || vio >= 5e-5 || std::fabs(lack) >= 1e-6 || bal > 1) return false;
    for (auto& h : hit)
      if (h.over > b2) return false;
    return true;
  }
  // largest violation in units of what the tightened limits of mat.hpp leave as room; above 1 a strict limit may be
  // broken. Strict limits: all voltage violations, and what else is wrong with the state, in p.u.
  double over_v() const {
    double s = 0, top = 0;
    for (auto& h : vhit) {
      s += std::max(0.0, h.over - 1e-7);
      top = std::max(top, h.over);
    }
    return s + (vio > top + 1e-7 ? vio : 0) + std::fabs(lack);
  }
  double excess() const {
    if (status) return 1e9;
    double e = std::max({vio / 4e-5, std::fabs(lack) / 1e-6, bal / 1});
    for (auto& h : hit) e = std::max(e, h.over / 3e-6);
    for (auto& h : vhit) e = std::max(e, h.over / 4e-5);
    return e;
  }
  bool clean() const { return status == 0 && pen < 1 && vio < 5e-5 && std::fabs(lack) < 1e-6; }
};

enum : char { PQ = 0, PV = 1, QMAX = 2, QMIN = 3 };

struct CtgSolver {
  const BaseIpm& B;
  const Net& N;
  GridLU lu;
  int nb, nl;
  // base state in the solver's numbering
  vector<double> th0, v0, b0, qmin, qmax, qfix, p0, pinj, vkl, vkh, rc, loss, F0;
  vector<char> type0;
  vector<int> area;
  struct GB {
    int g;
    double alpha, lo, hi;
  };
  vector<vector<GB>> agen;  // participating generators by area
  vector<int> shunt;
  vector<vector<int>> gat;  // generators at each bus
  // regulating buses whose voltage falls with more reactive power: at a fixed output they run away, so they keep
  // regulating
  vector<char> hold;
  double BIG = 1e8, margin = 0.05, vmargin = 0.002;
  double tol = 1e-7;
  explicit CtgSolver(const BaseIpm& b) : B(b), N(b.N), lu(b), nb(b.nb), nl(b.nl) {
    vkl.resize(nb);
    vkh.resize(nb);
    rc.resize(nl);
    area.resize(nb);
    gat.resize(nb);
    std::map<int, int> am;
    for (int i = 0; i < nb; ++i) {
      const int q = B.ls.perm[i];
      vkl[i] = N.vklo[q];
      vkh[i] = N.vkhi[q];
      area[i] = am.try_emplace(N.area[q], (int)am.size()).first->second;
    }
    for (int k = 0; k < nl; ++k) rc[k] = N.br[B.id[k]].rc;
    agen.resize(am.size());
    for (int i = 0; i < nb; ++i)
      if (B.hasb[i]) shunt.push_back(i);
    for (size_t g = 0; g < N.gen.size(); ++g)
      if (N.gen[g].on) {
        const int i = B.ls.iperm[N.gen[g].bus];
        gat[i].push_back((int)g);
        if (N.gen[g].alpha != 0) agen[area[i]].push_back({(int)g, N.gen[g].alpha, N.gen[g].lo(), N.gen[g].hi()});
      }
  }
  static inline void jac(
      const double* g,
      double* o) {  // d(P_i,Q_i,P_j,Q_j)/d(th_i,v_i | th_j,v_j): o[0..3] ii, [4..7] ij, [8..11] ji, [12..15] jj
    o[0] = g[0];
    o[1] = g[1];
    o[2] = g[3];
    o[3] = g[4];
    o[4] = -g[0];
    o[5] = g[2];
    o[6] = -g[3];
    o[7] = g[5];
    o[8] = g[6];
    o[9] = g[7];
    o[10] = g[9];
    o[11] = g[10];
    o[12] = -g[6];
    o[13] = g[8];
    o[14] = -g[9];
    o[15] = g[11];
  }
  vector<double> Gb;  // flow gradients at the base state
  void set_base(const Point& x) {
    for (auto* q : {&th0, &v0, &b0, &qmin, &qmax, &qfix, &pinj}) q->assign(nb, 0.0);
    type0.assign(nb, PQ);
    p0 = x.p;
    own0.clear();
    if ((int)resp0.size() != nb) resp0 = vector<std::atomic<double*>>(nb);
    for (auto& q : resp0) q.store(nullptr);
    for (int i = 0; i < nb; ++i) {
      const int q = B.ls.perm[i];
      th0[i] = x.th[q];
      v0[i] = x.v[q];
      b0[i] = x.b[q];
    }
    for (size_t g = 0; g < N.gen.size(); ++g)
      if (N.gen[g].on) {
        const int i = B.ls.iperm[N.gen[g].bus];
        pinj[i] += x.p[g];
        if (N.gen[g].qh - N.gen[g].ql > 1e-9) {
          qmin[i] += N.gen[g].ql;
          qmax[i] += N.gen[g].qh;
          type0[i] = PV;
        } else
          qfix[i] += N.gen[g].ql;
      }
    Gb.resize(12 * nl);
    F0.resize(4 * nl);
#pragma omp parallel for schedule(static)
    for (int k = 0; k < nl; ++k)
      grad(k, th0[B.bi[k]] - th0[B.bj[k]], v0[B.bi[k]], v0[B.bj[k]], &F0[4 * k], &Gb[12 * k]);
    std::fill(lu.Ad.begin(), lu.Ad.end(), 0.0);
    std::fill(lu.Ae.begin(), lu.Ae.end(), 0.0);
    for (int i = 0; i < nb; ++i) {
      lu.Ad[4 * i + 1] = 2 * B.gs[i] * v0[i];
      lu.Ad[4 * i + 3] = -2 * (B.bs[i] + b0[i]) * v0[i];
      if (type0[i] == PV) lu.Ad[4 * i + 3] += BIG;
    }
    lu.Ad[4 * B.ref] += BIG;
    for (int k = 0; k < nl; ++k) {
      double o[16];
      jac(&Gb[12 * k], o);
      double *di = &lu.Ad[4 * B.bi[k]], *dj = &lu.Ad[4 * B.bj[k]], *e = &lu.Ae[8 * B.be[k]];
      for (int q = 0; q < 4; ++q) {
        di[q] += o[q];
        dj[q] += o[12 + q];
      }
      const bool jh = B.bj[k] > B.bi[k];  // rows of the later bus first
      for (int q = 0; q < 4; ++q) {
        e[q] += jh ? o[8 + q] : o[4 + q];
        e[4 + q] += jh ? o[4 + q] : o[8 + q];
      }
    }
    lu.factor();
    if (hold.empty()) {  // a property of the network: found once
      hold.assign(nb, 0);
#pragma omp parallel
      {
        vector<double> z(2 * nb);
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < nb; ++i)
          if (type0[i] == PV) {
            std::fill(z.begin(), z.end(), 0.0);
            z[2 * i + 1] = 1;
            lu.solve(z.data(), nullptr);
            hold[i] = 1 / z[2 * i + 1] - BIG < 0;
          }
      }
    }
    // change of the reference bus' real power mismatch per unit of injection elsewhere
    loss.assign(2 * nb, 0.0);
    for (int a = B.adj0[B.ref]; a < B.adj0[B.ref + 1]; ++a) {
      const int k = B.adjl[a] >> 1, s = B.adjl[a] & 1;
      double o[16];
      jac(&Gb[12 * k], o);
      const int r = B.ref, z = s ? B.bi[k] : B.bj[k];
      const double *own = s ? o + 12 : o, *oth = s ? o + 8 : o + 4;
      loss[2 * r] += own[0];
      loss[2 * r + 1] += own[1];
      loss[2 * z] += oth[0];
      loss[2 * z + 1] += oth[1];
    }
    loss[2 * B.ref + 1] += 2 * B.gs[B.ref] * v0[B.ref];
    lu.solve_t(loss.data());
    for (double& q : loss) q = -q;  // predicted ref mismatch = r_ref + sum loss r
    loss[2 * B.ref] = 1;
  }
  void grad(int k, double d, double vi, double vj, double* f, double* g) const {
    const double c = std::cos(d) * vi * vj, s = std::sin(d) * vi * vj;
    for (int q = 0; q < 4; ++q) {
      const double x = B.C[q][k] * c + B.S[q][k] * s, va = q < 2 ? vi : vj, a = B.A[q][k] * va;
      f[q] = a * va + x;
      if (!g) continue;
      double* e = g + 3 * q;
      e[0] = B.S[q][k] * c - B.C[q][k] * s;
      e[1] = x / vi + (q < 2 ? 2 * a : 0);
      e[2] = x / vj + (q < 2 ? 0 : 2 * a);
    }
  }
  struct Work {
    vector<double> th, v, b, r, f, F, p;
    vector<char> type;
    vector<double*> pan, cb;
    vector<char> mark;
    vector<int> path;
    vector<double> arena;
    size_t used = 0;
    GridLU::Delta D;
    vector<int> flips, gens;
    vector<int> chg;
    vector<double> Jd, Je;
    vector<double> th1, v1, b1;
    vector<char> type1;
    vector<int> flips1;
    vector<std::pair<int, double>> slk, pay;
    vector<double> own, rhs;
    bool spread = false, full = false;
    std::map<int, vector<float>> sens;  // voltages per reactive power at a bus, for the present factors
                                        // slk: reactive power left unbalanced on purpose
  };
  static inline __attribute__((always_inline)) void sincosv(double x, double& s, double& c) {
    const double q = __builtin_rint(x * 0.63661977236758134308);
    const double r = (x - q * 1.57079632679489655800) - q * 6.12323399573676603587e-17, z = r * r;
    const double sr = r + r * z *
                              (-1.66666666666666324348e-01 +
                               z * (8.33333333332248946124e-03 +
                                    z * (-1.98412698298579493134e-04 +
                                         z * (2.75573137070700676789e-06 +
                                              z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
    const double cr = 1 - 0.5 * z +
                      z * z *
                          (4.16666666666666019037e-02 +
                           z * (-1.38888888888741095749e-03 +
                                z * (2.48015872894767294178e-05 +
                                     z * (-2.75573143513906633035e-07 +
                                          z * (2.08757232129817482790e-09 - z * 1.13596475577881948265e-11)))));
    const double m = q - 4 * __builtin_floor(q * 0.25);
    const bool odd = m == 1 || m == 3;
    const double a = odd ? cr : sr, b = odd ? sr : cr;
    s = m >= 2 ? -a : a;
    c = m == 1 || m == 2 ? -b : b;
  }
  void flows(const Work& W, double* F) const {
    constexpr int L = 64;
    for (int k0 = 0; k0 < nl; k0 += L) {
      const int n = std::min(L, nl - k0);
      const int *I = &B.bi[k0], *J = &B.bj[k0];
      const double *T = W.th.data(), *V = W.v.data();
      const double *A0 = &B.A[0][k0], *A1 = &B.A[1][k0], *A2 = &B.A[2][k0], *A3 = &B.A[3][k0], *C0 = &B.C[0][k0],
                   *C1 = &B.C[1][k0], *C2 = &B.C[2][k0], *C3 = &B.C[3][k0], *S0 = &B.S[0][k0], *S1 = &B.S[1][k0],
                   *S2 = &B.S[2][k0], *S3 = &B.S[3][k0];
      double *f0 = F + k0, *f1 = f0 + nl, *f2 = f1 + nl, *f3 = f2 + nl;
#pragma omp simd
      for (int q = 0; q < n; ++q) {
        const double vi = V[I[q]], vj = V[J[q]], vv = vi * vj;
        double s, c;
        sincosv(T[I[q]] - T[J[q]], s, c);
        c *= vv;
        s *= vv;
        f0[q] = A0[q] * vi * vi + C0[q] * c + S0[q] * s;
        f1[q] = A1[q] * vi * vi + C1[q] * c + S1[q] * s;
        f2[q] = A2[q] * vj * vj + C2[q] * c + S2[q] * s;
        f3[q] = A3[q] * vj * vj + C3[q] * c + S3[q] * s;
      }
    }
  }
  double* panel(Work& W, int f) const {
    const int64_t np = lu.pp[f + 1] - lu.pp[f], nc = lu.cp[f + 1] - lu.cp[f];
    if (!W.pan[f]) {
      W.pan[f] = &W.arena[W.used];
      W.used += np;
      W.cb[f] = &W.arena[W.used];
      W.used += nc;
      W.gens.push_back(f);
    }
    return W.pan[f];
  }
  void refactor(Work& W, bool full) const {  // full: the factors belong to W.Jd, W.Je
    W.path.clear();
    W.sens.clear();
    for (int i : W.chg)
      for (int s = lu.a.sno[i]; s >= 0 && !W.mark[s]; s = lu.a.spar[s]) {
        W.mark[s] = 1;
        W.path.push_back(s);
      }
    std::sort(W.path.begin(), W.path.end());
    for (int s : W.path) {
      panel(W, s);
      lu.front(s, W.f.data(), &W.D, &W.cb, W.pan[s], W.cb[s], full ? W.Jd.data() : nullptr,
               full ? W.Je.data() : nullptr);
      W.mark[s] = 0;
    }
  }
  // Jacobian at the state of W, everything factored again; W.D restarts from the bus types of the moment
  void newton(Work& W, int out) const {
    W.sens.clear();
    W.Jd.assign(4 * (size_t)nb, 0.0);
    W.Je.assign(8 * (size_t)B.ne, 0.0);
    W.D.d.clear();
    W.D.e.clear();
    for (int i = 0; i < nb; ++i) {
      W.Jd[4 * i + 1] = 2 * B.gs[i] * W.v[i];
      W.Jd[4 * i + 3] = -2 * (B.bs[i] + W.b[i]) * W.v[i] + (W.type[i] == PV ? BIG : 0);
    }
    W.Jd[4 * B.ref] += BIG;
    for (int k = 0; k < nl; ++k)
      if (k != out) {
        double f[4], g[12], o[16];
        grad(k, W.th[B.bi[k]] - W.th[B.bj[k]], W.v[B.bi[k]], W.v[B.bj[k]], f, g);
        jac(g, o);
        double *di = &W.Jd[4 * B.bi[k]], *dj = &W.Jd[4 * B.bj[k]], *e = &W.Je[8 * B.be[k]];
        const bool jh = B.bj[k] > B.bi[k];
        for (int q = 0; q < 4; ++q) {
          di[q] += o[q];
          dj[q] += o[12 + q];
          e[q] += jh ? o[8 + q] : o[4 + q];
          e[4 + q] += jh ? o[4 + q] : o[8 + q];
        }
      }
    for (int s = 0; s < lu.ns; ++s) {
      panel(W, s);
      lu.front(s, W.f.data(), nullptr, &W.cb, W.pan[s], W.cb[s], W.Jd.data(), W.Je.data());
    }
  }
  // Overloads that need the optimizer anyway? Cheap ones do not keep the shunts from being used.
  bool overloaded(const Work& W, const double* F, int out) const {
    const double tl = go::PB[0] / N.base;
    for (int l = 0; l < nl; ++l)
      if (l != out) {
        const double ri = rc[l] * (B.line[l] ? W.v[B.bi[l]] : 1) + tl, rj = rc[l] * (B.line[l] ? W.v[B.bj[l]] : 1) + tl;
        if (F[l] * F[l] + F[nl + l] * F[nl + l] > ri * ri ||
            F[2 * nl + l] * F[2 * nl + l] + F[3 * nl + l] * F[3 * nl + l] > rj * rj)
          return true;
      }
    return false;
  }
  double collapse = 0.05;             // voltage violation (p.u.) beyond which a power flow counts as unsolved
  static constexpr int maxbad = 200;  // more violated limits than this are not repaired
  // Change of the voltage of bus i with the reactive power at each shunt, in the base case; computed once when first
  // needed.
  mutable vector<std::atomic<double*>> resp0;
  mutable vector<std::unique_ptr<double[]>> own0;
  mutable std::mutex mx0;
  const double* response(int i) const {
    double* p = resp0[i].load(std::memory_order_acquire);
    if (p) return p;
    vector<double> z(2 * nb, 0.0);
    z[2 * i + 1] = 1;
    lu.solve_t(z.data());
    std::unique_ptr<double[]> w(new double[shunt.size()]);
    for (size_t e = 0; e < shunt.size(); ++e) w[e] = z[2 * shunt[e] + 1];
    std::lock_guard<std::mutex> l(mx0);
    p = resp0[i].load();
    if (p) return p;
    p = w.get();
    own0.push_back(std::move(w));
    resp0[i].store(p, std::memory_order_release);
    return p;
  }
  // Move the shunts so that voltages return within their limits; false if there is nothing to repair or no way to.
  // Least change, weighted by range, subject to the limits as inequalities: coordinate ascent on their multipliers.
  // feeble: a shunt is not driven to its bound for less effect than this (p.u. voltage per p.u. power).
  bool repair(Work& W, double feeble) const {
    if (shunt.empty()) return false;
    const double eps = 2e-6, aim = 1e-5, guard = 1e-3;
    vector<std::pair<double, int>> bad;
    int nbad = 0;
    for (int i = 0; i < nb; ++i)
      if (W.type[i] != PV) {
        const double e = std::max(W.v[i] - vkh[i], vkl[i] - W.v[i]);
        if (e > -guard) {
          bad.push_back({-e, i});
          nbad += e > eps;
        }
      }
    if (!nbad || nbad > maxbad) return false;
    std::sort(bad.begin(), bad.end());
    if (bad.size() > 256) bad.resize(256);  // the buses near a limit are there so that they are not pushed out
    const int n = (int)bad.size(), m = (int)shunt.size();
    vector<const double*> Z(n);
    vector<double> own, z, room(n), sg(n), mu(n, 0.0), sum(m, 0.0), lo(m), hi(m), dq(m, 0.0);
    int nown = 0;
    for (auto& q : bad) nown += type0[q.second] != W.type[q.second];
    own.resize((size_t)nown * m);
    nown = 0;
    for (int q = 0; q < n; ++q) {
      const int i = bad[q].second;
      const bool up = W.v[i] - vkh[i] > vkl[i] - W.v[i];
      room[q] = bad[q].first - (bad[q].first < -eps ? aim : 0);
      sg[q] = up ? 1 : -1;
      if (type0[i] == W.type[i]) {
        Z[q] = response(i);
        continue;
      }  // a bus that has changed sides needs the factors of the outage
      z.assign(2 * nb, 0.0);
      z[2 * i + 1] = 1;
      lu.solve_t(z.data(), &W.pan);
      double* w = &own[(size_t)nown++ * m];
      for (int e = 0; e < m; ++e) w[e] = z[2 * shunt[e] + 1];
      Z[q] = w;
    }
    for (int e = 0; e < m; ++e) {
      const int i = shunt[e];
      const double v2 = W.v[i] * W.v[i];
      lo[e] = std::min(0.0, (B.blo[i] - W.b[i]) * v2);
      hi[e] = std::max(0.0, (B.bhi[i] - W.b[i]) * v2);
    }
    // limits out of reach are given up
    vector<double> cap(n);
    for (int q = 0; q < n; ++q) {
      double t = 1e-9;
      for (int e = 0; e < m; ++e) t = std::max(t, std::fabs(Z[q][e]));
      cap[q] = std::min(10 / t, 1 / feeble);
    }
    double left = 0;
    for (int pass = 0; pass < 60; ++pass) {
      left = 0;
      for (int q = 0; q < n; ++q) {
        const double* y = Z[q];
        for (int in = 0; in < 4; ++in) {
          double g = 0, sl = 0;
          for (int e = 0; e < m; ++e) {
            g += y[e] * dq[e];
            sl += dq[e] > lo[e] && dq[e] < hi[e] ? y[e] * y[e] * (hi[e] - lo[e]) : 0;
          }
          g = sg[q] * g - room[q];
          if (in == 0 && mu[q] < cap[q]) left = std::max(left, g);
          if (std::fabs(g) < 1e-7 || (g < 0 && mu[q] == 0) || (g > 0 && mu[q] == cap[q])) break;
          const double was = mu[q];
          mu[q] = std::min(std::max(0.0, was + g / std::max(sl, 1e-9)), cap[q]);
          const double d = mu[q] - was;
          if (d == 0) break;
          for (int e = 0; e < m; ++e) {
            sum[e] += d * sg[q] * y[e];
            dq[e] = std::min(std::max(-(hi[e] - lo[e]) * sum[e], lo[e]), hi[e]);
          }
        }
      }
      if (left < 1e-6) break;
    }
    double now = 0, then = 0;  // total violation, and what would be left of it
    for (int q = 0; q < n; ++q) {
      double g = 0;
      for (int e = 0; e < m; ++e) g += Z[q][e] * dq[e];
      now += std::max(0.0, -bad[q].first - eps);
      then += std::max(0.0, sg[q] * g - bad[q].first - eps);
    }
    if (then > 0.9 * now) return false;
    for (int e = 0; e < m; ++e) {
      const int i = shunt[e];
      W.b[i] = std::min(std::max(W.b[i] + dq[e] / (W.v[i] * W.v[i]), B.blo[i]), B.bhi[i]);
    }
    return true;
  }
  // back to the state before the last repair
  void undo(Work& W, int out) const {
    W.th = W.th1;
    W.v = W.v1;
    W.b = W.b1;
    W.type = W.type1;
    W.flips = W.flips1;
    newton(W, out);
  }
  // Bring voltages back within their limits, and regulating units back into their range, with reactive power that is
  // paid for as imbalance at the buses concerned. False if nothing is left to do. ql, qh: reactive range of each bus.
  // Where: over all buses that move the voltages concerned, cheapest first. With a price y per p.u. for each limit, bus
  // i sees the price sum y X and sells what its penalty blocks offer at that price; y rises until the limits hold.
  static double offer(double pr, double base,
                      double soft) {  // amount sold at price pr, the steps smoothed over +- soft
    const double a = std::fabs(pr) / base;
    double s = 0;
    for (int n = 0; n < 2; ++n) {
      const double f = (a / go::PC[n] - 1 + soft) / (2 * soft);
      s += std::min(std::max(f, 0.0), 1.0) * go::PB[n] / base;
    }
    s += std::max(a / go::PC[2] - 1 + soft, 0.0) * 10;
    return pr < 0 ? -s : s;
  }
  // How the voltage of bus i follows the reactive power at each bus; solved once as long as the factors stay the same.
  const vector<float>& follows(Work& W, int i) const {
    auto [q, fresh] = W.sens.try_emplace(i);
    if (!fresh) return q->second;
    if (W.rhs.size() != 2 * (size_t)nb) W.rhs.resize(2 * nb);
    std::fill(W.rhs.begin(), W.rhs.end(), 0.0);
    W.rhs[2 * i + 1] = 1;
    lu.solve_t(W.rhs.data(), &W.pan);
    q->second.resize(nb);
    for (int j = 0; j < nb; ++j) q->second[j] = (float)W.rhs[2 * j + 1];
    return q->second;
  }
  template <class L, class H>
  bool buy(Work& W, L ql, H qh) const {
    if (!W.spread) return buy_there(W, ql, qh);
    const double base = N.base;
    vector<std::pair<int, double>> had;
    had.swap(W.slk);
    if (W.own.size() != (size_t)nb) W.own.assign(nb, 0.0);
    double ch = 0, sum = 0;
    for (auto& q : had) W.own[q.first] = q.second;
    vector<int> bad;
    vector<int> sg;
    const double aim = 1e-5;
    bool out_ = false;  // aim: violation that is left, well within what valid() accepts
    for (int i = 0; i < nb; ++i) {
      if (W.type[i] != PV) {
        const double hi = W.v[i] - vkh[i], lo = vkl[i] - W.v[i];
        bool in = std::max(hi, lo) > aim;
        for (auto& q : W.pay) in |= q.first == i;
        if (in) {
          bad.push_back(i);
          sg.push_back(hi > lo ? -1 : 1);
          out_ |= std::max(hi, lo) > 2 * aim;
        }
        continue;
      }
      const double o = W.own[i], need = o - W.r[2 * i + 1],
                   x = need > qh(i)   ? need - qh(i)
                       : need < ql(i) ? need - ql(i)
                                      : 0;
      if (std::fabs(x) > 1e-7) {
        W.slk.push_back({i, x});
        sum += std::fabs(x);
      }
      if (std::fabs(x - o) > 1e-7) ch = std::max(ch, std::fabs(x - o));
    }
    const int n = (int)bad.size();
    bool ok = n <= 300;
    if (ok && n) {
      vector<vector<std::pair<int, double>>> X(n);
      vector<double> need(n), y(n, 0.0), pr(nb, 0.0);
      vector<int> at;
      vector<char> seen(nb, 0);
      for (int a = 0; a < n; ++a) {
        const int i = bad[a];
        const float* z = follows(W, i).data();
        const double cut = 0.02 * z[i];
        need[a] = (sg[a] > 0 ? vkl[i] - W.v[i] : W.v[i] - vkh[i]) - 0.5 * aim;
        for (int j = 0; j < nb; ++j)
          if (W.type[j] != PV && (z[j] > cut || W.own[j] != 0)) {
            X[a].push_back({j, sg[a] * (double)z[j]});
            need[a] += sg[a] * (double)z[j] * W.own[j];
            if (!seen[j]) {
              seen[j] = 1;
              at.push_back(j);
            }
          }
        for (auto& q : W.pay)
          if (q.first == i) y[a] = q.second;
        for (auto& q : X[a]) pr[q.first] += y[a] * q.second;
      }
      const double soft = 0.03;
      for (int it = 0; it < 60; ++it) {
        double d = 0;
        for (int a = 0; a < n; ++a) {
          auto got = [&](double t) {
            double g = 0;
            for (auto& q : X[a]) g += q.second * offer(pr[q.first] + t * q.second, base, soft);
            return g;
          };
          const double g0 = got(0);
          if (std::fabs(g0 - need[a]) < 2e-7 || (y[a] == 0 && g0 >= need[a])) continue;
          double lo = -y[a], hi = 0;
          if (g0 < need[a]) {
            lo = 0;
            hi = std::max(0.1 * y[a], 1e3);
            while (got(hi) < need[a] && hi < 1e14) {
              lo = hi;
              hi *= 4;
            }
          } else if (got(lo) >= need[a])
            hi = lo;
          for (int q = 0; q < 40 && hi - lo > 1e-9 * (y[a] + hi); ++q) {
            const double m = 0.5 * (lo + hi);
            (got(m) >= need[a] ? hi : lo) = m;
          }
          d = std::max(d, std::fabs(g0 - need[a]));
          y[a] += hi;
          for (auto& q : X[a]) pr[q.first] += hi * q.second;
        }
        if (d < 1e-6) break;
      }
      W.pay.clear();
      for (int a = 0; a < n; ++a)
        if (y[a] > 0) W.pay.push_back({bad[a], y[a]});
      for (int j : at) {
        const double x = offer(pr[j], base, soft);
        ch = std::max(ch, std::fabs(x - W.own[j]));
        if (x != 0) {
          W.slk.push_back({j, x});
          sum += std::fabs(x);
        }
      }
    }
    for (auto& q : had) W.own[q.first] = 0;
    if (ok && ch > (out_ ? 1e-6 : 1e-4) && sum < 50) return true;
    W.slk = had;
    return false;  // the state in W belongs to the last purchase
  }
  template <class L, class H>
  bool buy_there(Work& W, L ql, H qh) const {
    vector<std::pair<int, double>> had;
    had.swap(W.slk);
    double ch = 0;
    auto old = [&](int i) {
      for (auto& q : had)
        if (q.first == i) return q.second;
      return 0.0;
    };
    vector<int> bad;
    for (int i = 0; i < nb; ++i) {
      if (W.type[i] != PV) {
        if (std::max(W.v[i] - vkh[i], vkl[i] - W.v[i]) > 1e-5 || old(i) != 0) bad.push_back(i);
        continue;
      }
      const double o = old(i), need = o - W.r[2 * i + 1],
                   x = need > qh(i)   ? need - qh(i)
                       : need < ql(i) ? need - ql(i)
                                      : 0;
      if (std::fabs(x) > 1e-7) W.slk.push_back({i, x});
      if (std::fabs(x - o) > 1e-7) ch = std::max(ch, std::fabs(x - o));
    }
    if (bad.size() > 60) return false;
    const int n = (int)bad.size();
    vector<double> X((size_t)n * n), need(n), x(n, 0.0);
    vector<int> sg(n);
    for (int a = 0; a < n; ++a) {
      const int i = bad[a];
      const double o = old(i);
      const auto& z = follows(W, i);
      for (int b_ = 0; b_ < n; ++b_) X[(size_t)a * n + b_] = z[bad[b_]];
      sg[a] = o != 0 ? (o > 0 ? 1 : -1) : W.v[i] < vkl[i] ? 1 : -1;
      x[a] = o;
      need[a] = sg[a] > 0 ? vkl[i] + 5e-6 - W.v[i] : vkh[i] - 5e-6 - W.v[i];
    }
    // for the total, not the change
    for (int a = 0; a < n; ++a)
      for (int b_ = 0; b_ < n; ++b_) need[a] += X[(size_t)a * n + b_] * x[b_];
    for (int it = 0; it < 100; ++it) {
      double d = 0;
      for (int a = 0; a < n; ++a) {
        const double xx = X[(size_t)a * n + a];
        if (xx < 1e-6) continue;
        double t = need[a];
        for (int b_ = 0; b_ < n; ++b_) t -= X[(size_t)a * n + b_] * x[b_];
        double y = x[a] + t / xx;
        if (y * sg[a] < 0) y = 0;
        d = std::max(d, std::fabs(y - x[a]));
        x[a] = y;
      }
      if (d < 1e-7) break;
    }
    for (int a = 0; a < n; ++a) {
      ch = std::max(ch, std::fabs(x[a] - old(bad[a])));
      if (x[a] != 0) W.slk.push_back({bad[a], x[a]});
    }
    double sum = 0;
    for (auto& q : W.slk) sum += std::fabs(q.second);
    return ch > 1e-6 && sum < 1;
  }
  void prepare(Work& W) const {
    W.r.resize(2 * nb);
    W.f.resize((size_t)lu.dmax * lu.dmax);
    W.F.resize(4 * nl);
    W.pan.assign(lu.ns, nullptr);
    W.cb.assign(lu.ns, nullptr);
    W.mark.assign(lu.ns, 0);
    W.flips.assign(nb, 0);
    W.arena.resize(lu.P.size() + lu.C.size() + 16);
  }
  // The state of a solved power flow, so that it need not be solved again.
  struct State {
    vector<double> th, v, b, r, p;
    vector<char> type;
    GridLU::Delta D;
    bool full = false;
    double delta = 0;
  };
  static void save(const Work& W, double delta, State& z) {
    z.delta = delta;
    z.th = W.th;
    z.v = W.v;
    z.b = W.b;
    z.r = W.r;
    z.p = W.p;
    z.type = W.type;
    z.D = W.D;
    z.full = W.full;
  }
  // Back to it; factor: also the matrix there, as rows() needs it.
  void restore(int k, Work& W, const State& z, bool factor) const {
    W.th = z.th;
    W.v = z.v;
    W.b = z.b;
    W.r = z.r;
    W.p = z.p;
    W.type = z.type;
    W.slk.clear();
    W.pay.clear();
    W.spread = false;
    if (!factor) return;
    for (int s : W.gens) W.pan[s] = W.cb[s] = nullptr;
    W.gens.clear();
    W.used = 0;
    W.D = z.D;
    W.chg.clear();
    if (z.full)
      newton(W, N.ctg[k].br >= 0 ? B.pos[N.ctg[k].br] : -1);
    else {
      for (auto& q : W.D.d) W.chg.push_back(q.first);
      if (!W.chg.empty()) refactor(W, false);
    }
  }
  // Solve outage k from the base state; W then holds the state. Voltages beyond their limits are reported, not
  // repaired. pay: repair them with unbalanced reactive power if the shunts cannot (1: at the buses concerned, 2:
  // spread over all, slower). from_: its power flow, already solved.
  CtgOut run(int k, Work& W, int pay = 0, const State* from_ = nullptr) const {
    W.spread = pay == 2;
    W.sens.clear();
    CtgOut R;
    const auto& K = N.ctg[k];
    double before = 1e300;
    bool mend = !shunt.empty();
    int level = 0;
    W.th = th0;
    W.v = v0;
    W.b = b0;
    W.type = type0;
    W.p = p0;
    W.used = 0;
    W.slk.clear();
    W.pay.clear();
    int npay = 0;
    W.D.d.clear();
    W.D.e.clear();
    W.chg.clear();
    for (int s : W.gens) W.pan[s] = W.cb[s] = nullptr;
    W.gens.clear();
    std::fill(W.flips.begin(), W.flips.end(), 0);
    const int out = K.br >= 0 ? B.pos[K.br] : -1, gout = K.gen >= 0 && N.gen[K.gen].on ? K.gen : -1,
              gb = gout >= 0 ? B.ls.iperm[N.gen[gout].bus] : -1;
    double gql = 0, gqh = 0, gqf = 0;
    if (gout >= 0) {
      const auto& g = N.gen[gout];
      if (g.qh - g.ql > 1e-9) {
        gql = g.ql;
        gqh = g.qh;
      } else
        gqf = g.ql;
      W.p[gout] = 0;
    }
    auto qlo = [&](int i) { return qmin[i] - (i == gb ? gql : 0); };
    auto qhi = [&](int i) { return qmax[i] - (i == gb ? gqh : 0); };
    auto dfix = [&](int i, double x) {
      for (auto& q : W.D.d)
        if (q.first == i) {
          q.second[3] += x;
          return;
        }
      W.D.d.push_back({i, {0, 0, 0, x}});
    };
    if (gb >= 0 && type0[gb] == PV && qhi(gb) - qlo(gb) < 1e-9) {
      W.type[gb] = PQ;
      dfix(gb, -BIG);
      W.chg.push_back(gb);
    }
    if (out >= 0) {
      double o[16];
      jac(&Gb[12 * out], o);
      const int i = B.bi[out], j = B.bj[out];
      const bool jh = j > i;
      auto add = [&](int b_, const double* x) {
        for (auto& q : W.D.d)
          if (q.first == b_) {
            for (int z = 0; z < 4; ++z) q.second[z] -= x[z];
            return;
          }
        W.D.d.push_back({b_, {-x[0], -x[1], -x[2], -x[3]}});
      };
      add(i, o);
      add(j, o + 12);
      std::array<double, 8> e;
      for (int q = 0; q < 4; ++q) {
        e[q] = -(jh ? o[8 + q] : o[4 + q]);
        e[4 + q] = -(jh ? o[4 + q] : o[8 + q]);
      }
      W.D.e.push_back({B.be[out], e});
      W.chg.push_back(i);
      W.chg.push_back(j);
    }
    int ar[2];
    areas(k, ar);
    double delta = 0;
    auto gone = [&](int g_) {
      return !K.dead.empty() && std::find(K.dead.begin(), K.dead.end(), N.gen[g_].bus) != K.dead.end();
    };
    if (from_) {
      const bool sp = W.spread;
      restore(k, W, *from_, true);
      W.spread = sp;
      W.chg.clear();
      delta = from_->delta;
      mend = false;
    }
    if (!W.chg.empty()) {
      refactor(W, false);
      ++R.nref;
    }
    double last = 1e300, prev = 1e300;
    const double* F = W.F.data();
    bool full = from_ && from_->full;
    bool cyc = false;
    int ncyc = 0, since_full = 0, it0 = 0;
    for (int it = 0;; ++it) {
      flows(W, W.F.data());
      if (out >= 0)
        for (int q = 0; q < 4; ++q) W.F[q * nl + out] = 0;
      // mismatch: injection minus withdrawal
      for (int i = 0; i < nb; ++i) {
        const double v2 = W.v[i] * W.v[i];
        W.r[2 * i] = pinj[i] - B.pd[i] - B.gs[i] * v2;
        W.r[2 * i + 1] = qfix[i] - B.qd[i] + (B.bs[i] + W.b[i]) * v2;
      }
      for (int l = 0; l < nl; ++l) {
        W.r[2 * B.bi[l]] -= F[l];
        W.r[2 * B.bi[l] + 1] -= F[nl + l];
        W.r[2 * B.bj[l]] -= F[2 * nl + l];
        W.r[2 * B.bj[l] + 1] -= F[3 * nl + l];
      }
      if (gout >= 0) {
        W.r[2 * gb] -= p0[gout];
        W.r[2 * gb + 1] -= gqf;
      }
      for (auto& q : W.slk) W.r[2 * q.first + 1] += q.second;
      auto bury = [&] {
        for (int b : K.dead) {
          const int i = B.ls.iperm[b];
          W.r[2 * i] = W.r[2 * i + 1] = 0;
          W.type[i] = type0[i];
        }
      };
      bury();
      // bus types; more reluctant to change once a bus has gone back and forth
      W.chg.clear();
      double worst = 0, sum = 0;
      auto side = [&](int i, double& by) {  // the type bus i should have, and by how much it is off
        const double need = -W.r[2 * i + 1], eps = 1e-7;
        const char ty = W.type[i];
        by = 0;
        if (ty == PV) {
          if (need > qhi(i) + eps) {
            by = need - qhi(i);
            return QMAX;
          }
          if (need < qlo(i) - eps) {
            by = qlo(i) - need;
            return QMIN;
          }
          return PV;
        }
        by = ty == QMAX ? W.v[i] - v0[i] : v0[i] - W.v[i];
        if (by > eps) {
          by *= 20;
          return PV;
        }
        return (decltype(PV))ty;
      };
      // buses may go back and forth a few times while the residual falls; those still on the wrong side at the end
      // change one at a time, the worst first
      if (it > 0) {
        auto flip = [&](int i, char ty) {
          const char was = W.type[i];
          W.type[i] = ty;
          ++W.flips[i];
          dfix(i, ty == PV ? BIG : was == PV ? -BIG : 0);
          W.chg.push_back(i);
          if (ty == PV) W.v[i] = v0[i];
        };
        double by, top_ = 2e-5;
        int one = -1;
        for (int i = 0; i < nb; ++i)
          if (type0[i] == PV && qhi(i) - qlo(i) > 1e-9) {
            if (!K.dead.empty() && std::find(K.dead.begin(), K.dead.end(), B.ls.perm[i]) != K.dead.end()) continue;
            const char ty = (char)side(i, by);
            if (ty == W.type[i] || (hold[i] && W.type[i] == PV)) continue;
            if (npay) {
              if (ty == PV) flip(i, ty);
            }  // paying: what regulates keeps regulating
            else if (!cyc && (W.flips[i] < 2 || (prev < 1e-2 && W.flips[i] < 4) || (prev < 1e-4 && W.flips[i] < 6)))
              flip(i, ty == PV || W.type[i] == PV ? ty : (char)PV);
            else if (W.flips[i] < 8 && by > top_) {
              top_ = by;
              one = i;
            }
          }
        if (!npay && one >= 0 && W.chg.empty() && prev < 1e-5 && ncyc < 25) {
          if (!cyc) {
            cyc = true;
            it0 = it;
          }
          ++ncyc;
          it0 = std::max(it0, it - 20);
          flip(one, (char)side(one, by));
        }
      }
      for (int i = 0; i < nb; ++i) {
        if (W.type[i] == QMAX)
          W.r[2 * i + 1] += qhi(i);
        else if (W.type[i] == QMIN)
          W.r[2 * i + 1] += qlo(i);
      }
      // system response; r then includes it
      {
        double tot = 0, sl = 0;
        for (int i = 0; i < nb; ++i) {
          tot += loss[2 * i] * W.r[2 * i];
          if (W.type[i] != PV) tot += loss[2 * i + 1] * W.r[2 * i + 1];
        }
        auto resp = [&](double D, double* slope) {
          double s = 0, sl_ = 0;
          for (int a : ar)
            if (a >= 0)
              for (const GB& g : agen[a])
                if (g.g != gout && !gone(g.g)) {
                  const double x = p0[g.g] + g.alpha * D, c = std::min(std::max(x, g.lo), g.hi),
                               l = loss[2 * B.ls.iperm[N.gen[g.g].bus]];
                  s += l * (c - p0[g.g]);
                  if (x > g.lo && x < g.hi) sl_ += l * g.alpha;
                }
          *slope = sl_;
          return s;
        };
        double lo = -1e6, hi = 1e6, g = 0;
        for (int q = 0; q < 60; ++q) {
          g = resp(delta, &sl) + tot;
          if (std::fabs(g) < 1e-12) break;
          (g > 0 ? hi : lo) = delta;
          double nx = sl > 1e-12 ? delta - g / sl
                                 : (g > 0 ? (lo > -1e5 ? 0.5 * (lo + hi) : std::min(2 * delta - 1e-3, -1e-3))
                                          : (hi < 1e5 ? 0.5 * (lo + hi) : std::max(2 * delta + 1e-3, 1e-3)));
          if (!(nx > lo && nx < hi)) nx = 0.5 * (lo + hi);
          if (std::fabs(nx) > 1e5) break;
          delta = nx;
        }
        R.lack = std::fabs(g) > 1e-9 ? -g : 0;  // real power that no generator can supply
        for (int a : ar)
          if (a >= 0)
            for (const GB& g_ : agen[a])
              if (g_.g != gout && !gone(g_.g)) {
                const double c = std::min(std::max(p0[g_.g] + g_.alpha * delta, g_.lo), g_.hi);
                W.p[g_.g] = c;
                W.r[2 * B.ls.iperm[N.gen[g_.g].bus]] += c - p0[g_.g];
              }
      }
      for (int i = 0; i < nb; ++i) {
        const double a = i == B.ref && R.lack != 0 ? 0 : std::fabs(W.r[2 * i]),
                     c = W.type[i] == PV ? 0 : std::fabs(W.r[2 * i + 1]);
        worst = std::max({worst, a, c});
        sum += a + c;
      }
      R.its = it;
      const bool done = worst < tol && W.chg.empty();
      if (done || (it > 1 && sum < 2e-3 && W.chg.empty() && mend && R.nrep < 4)) {
        if (mend && !npay && R.nrep < 8) {
          double vm = 0, vs = 0;
          for (int i = 0; i < nb; ++i)
            if (W.type[i] != PV) {
              const double e = std::max(W.v[i] - vkh[i], vkl[i] - W.v[i]);
              if (e > 2e-6) {
                vm = std::max(vm, e);
                vs += e;
              }
            }
          if (done && R.nrep && vm > 2e-6 && vs > before) {
            undo(W, out);
            mend = false;
            full = true;
            since_full = 0;
            ++R.nfull;
            last = prev = 1e300;
            it0 = it;
            continue;
          }
          if (vm > 2e-6 && (R.nrep || !overloaded(W, F, out))) {
            static const double feeble[3] = {0.008, 0.002, 0.0005};  // the shunts close by first
            W.th1 = W.th;
            W.v1 = W.v;
            W.b1 = W.b;
            W.type1 = W.type;
            W.flips1 = W.flips;
            while (level < 3 && !repair(W, feeble[level])) ++level;
            if (level < 3) {
              before = vs;
              ++R.nrep;
              last = prev = 1e300;
              it0 = it;
              continue;
            }
          }
        }
      }
      if (done) {
        if (pay && npay < 8 && buy(W, qlo, qhi)) {
          ++npay;
          last = prev = 1e300;
          it0 = it;
          continue;
        }
        R.status = 0;
        break;
      }
      // the repair went wrong
      if (R.nrep && mend && (it >= it0 + 20 || !std::isfinite(sum))) {
        undo(W, out);
        mend = false;
        full = true;
        since_full = 0;
        ++R.nfull;
        last = prev = 1e300;
        it0 = it;
        continue;
      }
      if (it >= it0 + 40 || !std::isfinite(sum)) {
        R.status = 1;
        break;
      }
      if (((it > it0 + 5 && W.chg.empty() && sum > 0.3 * last) || it == it0 + 12) && !(full && since_full < 1)) {
        newton(W, out);
        full = true;
        since_full = 0;
        ++R.nfull;
      } else if (full && ++since_full >= 2 && sum > 0.1 * last && (W.chg.empty() || since_full >= 6)) {
        newton(W, out);
        since_full = 0;
        ++R.nfull;
      } else if (!W.chg.empty()) {
        refactor(W, full);
        ++R.nref;
      }
      last = sum;
      prev = worst;
      if (W.f.size() < 2 * (size_t)nb) W.f.resize(2 * nb);
      double* d = W.f.data();
      for (int i = 0; i < nb; ++i) {
        d[2 * i] = W.r[2 * i];
        d[2 * i + 1] = W.type[i] == PV ? 0 : W.r[2 * i + 1];
      }
      d[2 * B.ref] = 0;
      lu.solve(d, &W.pan);
      for (int b : K.dead) {
        const int i = B.ls.iperm[b];
        d[2 * i] = d[2 * i + 1] = 0;
      }
      double mx = 0;
      for (int i = 0; i < nb; ++i) mx = std::max(mx, std::fabs(d[2 * i + 1]) * 2);
      for (int l = 0; l < nl; ++l)
        if (l != out) mx = std::max(mx, std::fabs(d[2 * B.bi[l]] - d[2 * B.bj[l]]));
      if (!std::isfinite(mx)) {
        R.status = 2;
        break;
      }
      const double al = mx > 0.6 ? 0.6 / mx : 1;
      for (int i = 0; i < nb; ++i) {
        W.th[i] += al * d[2 * i];
        if (W.type[i] != PV) W.v[i] += al * d[2 * i + 1];
      }
      W.th[B.ref] = th0[B.ref];
    }
    R.delta = delta;
    W.full = full;
    // score and limits
    const double base = N.base;
    for (int i = 0; i < nb; ++i) {
      R.nsw += W.type[i] >= QMAX;
      R.bal += go::penalty(std::fabs(W.r[2 * i]), base) +
               (W.type[i] == PV ? 0 : go::penalty(std::fabs(W.r[2 * i + 1]), base));
      if (W.type[i] == QMAX)
        R.vio = std::max(R.vio, W.v[i] - v0[i]);
      else if (W.type[i] == QMIN)
        R.vio = std::max(R.vio, v0[i] - W.v[i]);
      else if (W.type[i] == PV)
        R.vio = std::max({R.vio, -W.r[2 * i + 1] - qhi(i), qlo(i) + W.r[2 * i + 1]});
      const double up = W.v[i] - vkh[i], dn = vkl[i] - W.v[i];
      R.vio = std::max({R.vio, up, dn});
      if (W.type[i] != PV && (up > -vmargin || dn > -vmargin)) R.vhit.push_back({i, up > dn, W.v[i], std::max(up, dn)});
    }
    for (auto& q : W.slk) R.bal += go::penalty(std::fabs(q.second), base);
    R.pen = R.bal;
    for (int l = 0; l < nl; ++l) {
      if (l == out) continue;
      const double ri = rc[l] * (B.line[l] ? W.v[B.bi[l]] : 1), rj = rc[l] * (B.line[l] ? W.v[B.bj[l]] : 1),
                   a2 = F[l] * F[l] + F[nl + l] * F[nl + l],
                   b2 = F[2 * nl + l] * F[2 * nl + l] + F[3 * nl + l] * F[3 * nl + l];
      const double mi = ri - margin, mj = rj - margin;
      if ((mi > 0 && a2 < mi * mi) && (mj > 0 && b2 < mj * mj)) continue;
      const double oi = std::sqrt(a2) - ri, oj = std::sqrt(b2) - rj;
      const int s = oj > oi;
      const double ov = std::max(oi, oj);
      R.pen += go::penalty(ov, base);
      R.hit.push_back({l, s, F[(2 * s) * nl + l], F[(2 * s + 1) * nl + l], W.v[s ? B.bj[l] : B.bi[l]], ov});
    }
    if (R.status == 0 && R.vio > (go::strict_limits ? 0.5 : collapse))
      R.status = 3;  // a solution, but not one to build on
    return R;
  }
  // Outage k as an optimization problem: sides of the voltage rule fixed as in W (the last power flow), then
  // improved from the multipliers. S is a private solver object. Returns the best state found and its exact score.
  struct Opt {
    bool quick = false;
    vector<std::array<int, 3>> act;
    vector<double> ya;
    Point x;
    go::Score s;
    int its = 0, rounds = 0, status = 0;
    double pf = 0;
    vector<char> type;
    vector<double> yh, yv;
  };  // yh, yv: prices (USD/h per p.u.) of the limits in R.hit, R.vhit
  // Start number t of the optimization of outage k, W holding its power flow R. 0: from the solution of the previous
  // round if there is one, else from the power flow. 1, 2: from the base case, for outages that stay expensive. 3: from
  // the state with its violations bought off. 4: first without the voltage rule, which shows the side of it each unit
  // belongs to. enough: a penalty not worth improving
  Opt optimise(int k, Work& W, const CtgOut& R, BaseIpm& S, const Point& base, double enough, const Opt* prev, int t,
               bool rough, const State* state = nullptr) const {
    if (t == 3) {  // from the power flow with its violations bought off
      const auto R2 = run(k, W, 2, state);
      if (!valid(R2) || W.slk.empty()) return Opt{};
      const auto slk = W.slk;
      return from(k, W, R2, S, base, enough, rough ? 2 : 4, true, omu3, nullptr, &slk);
    }
    // first without the voltage rule
    if (t == 4) return from(k, W, R, S, base, enough, rough ? 3 : 5, false, 1.0, nullptr, nullptr, true);
    if (t > 0) return from(k, W, R, S, base, enough, 10, false, t == 1 ? (R.status ? 0.1 : 1.0) : 10.0);
    if (R.status == 0) prev = nullptr;  // the power flow is the better start: far fewer solves fail
    if (prev && !prev->type.empty()) return from(k, W, R, S, base, enough, rough ? 2 : 4, false, omu2, prev);
    return from(k, W, R, S, base, enough, rough ? 2 : R.status ? 10 : 4, R.status == 0, R.status ? 1.0 : omu);
  }
  int high(const Work& W, int i) const { return W.v[i] > 0.5 * (vkl[i] + vkh[i]); }  // which limit of bus i is near
  // Is the power flow itself a valid state?
  static bool valid(const CtgOut& R) { return R.status == 0 && R.vio < 5e-5 && std::fabs(R.lack) < 1e-6; }
  Opt from(int k, Work& W, const CtgOut& R, BaseIpm& S, const Point& base, double enough, int maxround, bool ok,
           double mu0, const Opt* prev = nullptr, const vector<std::pair<int, double>>* paid = nullptr,
           bool relax = false) const {
    Opt O;
    const auto& K = N.ctg[k];
    const int out = K.br >= 0 ? B.pos[K.br] : -1, gout = K.gen >= 0 && N.gen[K.gen].on ? K.gen : -1,
              gb = gout >= 0 ? B.ls.iperm[N.gen[gout].bus] : -1;
    S.cm = true;
    S.unit.clear();
    double keepA[4], keepC[4], keepS[4];
    for (int i = 0; i < nl; ++i) S.ra[i] = rc[i];
    if (out >= 0) {
      for (int q = 0; q < 4; ++q) {
        keepA[q] = S.A[q][out];
        keepC[q] = S.C[q][out];
        keepS[q] = S.S[q][out];
        S.A[q][out] = S.C[q][out] = S.S[q][out] = 0;
      }
      S.ra[out] = 100;
    }
    vector<double> gp(nb, 0.0), gq(qfix), lo(qmin), hi(qmax), qw(nb);
    int ar[2];
    areas(k, ar);
    for (size_t g = 0; g < N.gen.size(); ++g)
      if (N.gen[g].on && (int)g != gout) {
        const auto& u = N.gen[g];
        const int i = B.ls.iperm[u.bus];
        const bool in = u.alpha != 0 && (area[i] == ar[0] || area[i] == ar[1]);
        if (in)
          S.unit.push_back({i, base.p[g], u.alpha, u.pl, u.ph});
        else
          gp[i] += base.p[g];
      }
    if (gout >= 0) {
      const auto& u = N.gen[gout];
      if (u.qh - u.ql > 1e-9) {
        lo[gb] -= u.ql;
        hi[gb] -= u.qh;
      } else
        gq[gb] -= u.ql;
    }
    vector<char> ty = prev ? prev->type : ok ? W.type : type0;
    vector<int> P2(nb);
    for (int i = 0; i < nb; ++i) P2[i] = B.ls.perm[i];
    Point x;
    x.th.resize(nb);
    x.v.resize(nb);
    x.b.resize(nb);
    x.p = base.p;
    x.q.assign(N.gen.size(), 0.0);
    for (int i = 0; i < nb; ++i) {
      x.th[P2[i]] = ok ? W.th[i] : th0[i];
      x.v[P2[i]] = ok ? W.v[i] : v0[i];
      x.b[P2[i]] = ok ? W.b[i] : b0[i];
    }
    S.D = ok ? R.delta : 0;
    S.q0.assign(nb, 0.0);
    for (int i = 0; i < nb; ++i) {
      const bool c = type0[i] == PV && hi[i] - lo[i] > 1e-9;
      if (!c)
        ty[i] = PQ;
      else {
        if (ty[i] == PQ) ty[i] = PV;
        S.q0[i] = ok && ty[i] == PV ? -W.r[2 * i + 1] - lo[i] : 0.5 * (hi[i] - lo[i]);
      }
    }
    if (prev) {
      const Point& z = prev->x;
      x.th = z.th;
      x.v = z.v;
      x.b = z.b;
      S.D = z.delta;
      std::fill(S.q0.begin(), S.q0.end(), 0.0);
      for (size_t g = 0; g < N.gen.size(); ++g) {
        const auto& u = N.gen[g];
        if (u.on && (int)g != gout && u.qh - u.ql > 1e-9) S.q0[B.ls.iperm[u.bus]] += z.q[g] - u.ql;
      }
    }
    double best = 1e300, was = 1e300;
    for (int round = 0; round < maxround; ++round) {
      for (int i = 0; i < nb; ++i) {
        S.vlo[i] = vkl[i];
        S.vhi[i] = vkh[i];
        qw[i] = 0;
        double q = gq[i];
        S.fixv[i] = 0;
        if (ty[i] == PV) {
          if (!relax || round) {
            S.vlo[i] = S.vhi[i] = v0[i];
            S.fixv[i] = 1;
          }
          q += lo[i];
          qw[i] = hi[i] - lo[i];
        } else if (ty[i] == QMAX) {
          S.vhi[i] = std::min(vkh[i], v0[i]);
          q += hi[i];
        } else if (ty[i] == QMIN) {
          S.vlo[i] = std::max(vkl[i], v0[i]);
          q += lo[i];
        }
        if (!S.fixv[i] && S.vhi[i] - S.vlo[i] < 1e-6) {
          S.fixv[i] = 1;
          S.vlo[i] = S.vhi[i] = 0.5 * (S.vlo[i] + S.vhi[i]);
        }
        S.gfix[2 * i] = gp[i];
        S.gfix[2 * i + 1] = q;
      }
      S.outage_segments(qw);
      S.o.agap = std::max(0.5, ogap * enough) * S.fs;
      S.o.gap = 1e-4;
      S.o.push = ok || prev ? opush : 0.1;
      S.o.pushv = ok ? 1e-3 : -1;
      S.o.max_iter = 80;
      S.o.priced = true;
      S.o.done = 0.5 * enough;
      S.start(x, round ? omu2 : mu0, round ? nullptr : paid);
      const int st = S.solve();
      O.its += S.iters;
      ++O.rounds;
      const bool late = Clock::now() > S.o.until;
      Point z = S.point();
      z.delta = S.D;
      for (size_t g = 0; g < N.gen.size(); ++g) {
        const auto& u = N.gen[g];
        z.p[g] = 0;
        z.q[g] = 0;
        if (!u.on || (int)g == gout) continue;
        const int i = B.ls.iperm[u.bus];
        z.p[g] = u.alpha != 0 && (area[i] == ar[0] || area[i] == ar[1])
                     ? std::min(std::max(base.p[g] + u.alpha * S.D, u.lo()), u.hi())
                     : base.p[g];
        if (u.qh - u.ql <= 1e-9) {
          z.q[g] = u.ql;
          continue;
        }
        const double fr = ty[i] == QMAX ? 1 : ty[i] == QMIN ? 0 : S.t[S.sbeg[2 * i + 2] - 1] / qw[i];
        z.q[g] = u.ql + fr * (u.qh - u.ql);
      }
      const auto sc = go::score(N, z, k, &base);
      if (round == 0) {
        O.status = st;
        O.pf = sc.pen;
      }
      if (relax && !round) {                          // no valid state yet, but it shows the side each unit belongs to
        if (late || !(sc.pen < 200 * enough)) break;  // dear even without the rule: nothing to be gained here
        for (int i = 0; i < nb; ++i)
          if (ty[i] == PV) {
            const double d = S.v[i] - v0[i];
            if (d < -1e-4)
              ty[i] = QMAX;
            else if (d > 1e-4)
              ty[i] = QMIN;
            else
              S.q0[i] = S.t[S.sbeg[2 * i + 2] - 1];
          }
        x = z;
        continue;
      }
      if (sc.hard < 9e-5 && sc.pen < best) {
        best = sc.pen;
        O.x = z;
        O.s = sc;
        O.type = ty;
        O.yh.clear();
        O.yv.clear();
        for (auto& h : R.hit) O.yh.push_back((S.ry[2 * h.br] + S.ry[2 * h.br + 1]) / S.fs);
        O.act.clear();
        O.ya.clear();  // limits that cost something, with their prices
        for (int l = 0; l < nl; ++l)
          if (l != out)
            for (int e = 0; e < 2; ++e)
              if (S.ry[2 * l + e] / S.fs > 1e3) {
                O.act.push_back({0, l, e});
                O.ya.push_back(S.ry[2 * l + e] / S.fs);
              }
        for (int i = 0; i < nb; ++i)
          if (!S.fixv[i]) {
            if (S.vhi[i] == vkh[i] && S.zvu[i] / S.fs > 1e3) {
              O.act.push_back({1, i, 1});
              O.ya.push_back(S.zvu[i] / S.fs);
            }
            if (S.vlo[i] == vkl[i] && S.zvl[i] / S.fs > 1e3) {
              O.act.push_back({1, i, 0});
              O.ya.push_back(S.zvl[i] / S.fs);
            }
          }
        for (auto& h : R.vhit) O.yv.push_back(S.fixv[h.bus] ? 0 : (h.up ? S.zvu[h.bus] : S.zvl[h.bus]) / S.fs);
      } else if (round)
        break;
      if (late || round + 1 == maxround || !std::isfinite(sc.pen) || best < enough ||
          best > (maxround > 4 ? 0.999 : 0.98) * was)
        break;
      was = best;
      // other side of the voltage rule where the multipliers ask for it
      int ch = 0;
      const double tl = 0.5;  // scaled price per p.u.
      for (int i = 0; i < nb; ++i) {
        if (type0[i] != PV || ty[i] == PQ) continue;
        const double lq = S.lam[2 * i + 1], g = S.res_g[2 * i + 1];
        if (ty[i] == PV) {
          const double fr = S.t[S.sbeg[2 * i + 2] - 1] / qw[i];
          if (fr > 0.999 && lq > tl && g > tl && v0[i] > vkl[i] + 1e-6) {
            ty[i] = QMAX;
            ++ch;
          } else if (fr < 0.001 && lq < -tl && g < -tl && v0[i] < vkh[i] - 1e-6) {
            ty[i] = QMIN;
            ++ch;
          }
        } else if (ty[i] == QMAX) {
          if (v0[i] - S.v[i] < 1e-5 && lq < -tl) {
            ty[i] = PV;
            S.q0[i] = hi[i] - lo[i];
            ++ch;
          }
        } else if (ty[i] == QMIN) {
          if (S.v[i] - v0[i] < 1e-5 && lq > tl) {
            ty[i] = PV;
            S.q0[i] = 0;
            ++ch;
          }
        }
      }
      if (!ch) break;
      x = z;
    }
    if (out >= 0)
      for (int q = 0; q < 4; ++q) {
        S.A[q][out] = keepA[q];
        S.C[q][out] = keepC[q];
        S.S[q][out] = keepS[q];
      }
    return O;
  }
  // Limits of outage k as rows of the base problem, linearized at the power flow state in W. Duals from O if it was
  // optimized. Only limits that are violated (or within the tight margins), and those in old, the rows of the last base
  // problem.
  double omu3 = 1e-1, omu = 1e-2, omu2 = 1e-2, opush = 0.01, ogap = 0.1;  // start of the outage optimizer
  double tight = 0.002, vtight = 2e-5, weak = 0.03;  // weak: share of the lost flow that reaches the limit
  // Sensitivities of single limits in the base case, to tell weak couplings without a solve per outage.
  struct Sens {
    std::map<std::array<int, 3>, int> at;
    vector<vector<float>> z;
  };
  static std::array<int, 3> key(const Hit& h) { return {0, h.br, h.side}; }
  static std::array<int, 3> key(const VHit& h) { return {1, h.bus, h.up}; }
  bool wants(const Hit& h, const vector<Row>& old) const {
    if (h.over >= -tight) return true;
    for (auto& q : old)
      if (q.br == B.id[h.br] && q.side == h.side) return true;
    return false;
  }
  bool wants(const VHit& h, const vector<Row>& old) const {
    if (h.over >= -vtight) return true;
    for (auto& q : old)
      if (q.br < 0 && q.bus == B.ls.perm[h.bus] && (q.sg > 0) == h.up) return true;
    return false;
  }
  void gradient(const Hit& h, const double* g, double dP, double dQ, double* z) const {
    const int l = h.br, i = B.bi[l], j = B.bj[l];
    const double *gp = g + 6 * h.side, *gq = gp + 3;
    double c[3];
    for (int e = 0; e < 3; ++e) c[e] = dP * gp[e] + dQ * gq[e];
    if (B.line[l]) c[1 + h.side] -= rc[l];
    std::fill(z, z + 2 * nb, 0.0);
    z[2 * i] = c[0];
    z[2 * j] = -c[0];
    z[2 * i + 1] = c[1];
    z[2 * j + 1] = c[2];
  }
  void prepare_sens(const vector<CtgOut>& R, const vector<vector<Row>>& old, Sens& S) const {
    vector<std::array<int, 3>> ks;
    vector<double> dir;
    auto add = [&](const std::array<int, 3>& q, double a, double b_) {
      if (S.at.try_emplace(q, (int)ks.size()).second) {
        ks.push_back(q);
        dir.push_back(a);
        dir.push_back(b_);
      }
    };
    for (size_t k = 0; k < R.size(); ++k)
      if (!R[k].status) {
        for (auto& h : R[k].hit)
          if (wants(h, old[k])) {
            const double a = std::max(std::hypot(h.P, h.Q), 1e-6);
            add(key(h), h.P / a, h.Q / a);
          }
        for (auto& h : R[k].vhit)
          if (wants(h, old[k])) add(key(h), 0, 0);
      }
    S.z.resize(ks.size());
#pragma omp parallel
    {
      vector<double> z(2 * nb);
#pragma omp for schedule(dynamic, 4)
      for (int q = 0; q < (int)ks.size(); ++q) {
        if (ks[q][0] == 0) {
          Hit h{};
          h.br = ks[q][1];
          h.side = ks[q][2];
          gradient(h, &Gb[12 * h.br], dir[2 * q], dir[2 * q + 1], z.data());
        } else {
          std::fill(z.begin(), z.end(), 0.0);
          z[2 * ks[q][1] + 1] = 1;
        }
        lu.solve_t(z.data());
        S.z[q].assign(z.begin(), z.end());
      }
    }
  }
  // Rows of an outage whose power flow has no usable solution: linearized at the optimized state O instead. What O pays
  // is spread over the limits that cause it, as the violation there would be without the payment.
  void rows_at(int k, Work& W, const Opt& O, const vector<Row>& old, vector<Row>& L) const {
    if (O.x.v.empty() || O.act.empty() || O.act.size() > 200 || (int)O.type.size() != nb || O.ya.size() != O.act.size())
      return;
    const auto& K = N.ctg[k];
    const int out = K.br >= 0 ? B.pos[K.br] : -1;
    Opt Q;
    CtgOut R;
    R.delta = O.x.delta;
    if ((int)W.th.size() != nb || W.D.d.empty()) run(k, W);  // a thread that has not solved an outage yet
    for (int i = 0; i < nb; ++i) {
      const int e = B.ls.perm[i];
      W.th[i] = O.x.th[e];
      W.v[i] = O.x.v[e];
      W.b[i] = O.x.b[e];
      W.type[i] = O.type[i];
    }
    newton(W, out);
    for (size_t q = 0; q < O.act.size(); ++q) {
      const auto [kind, i, e] = O.act[q];
      const double y = std::max(O.ya[q], 1e-3 * go::PC[0] * N.base), paid = O.s.pen / (y * O.act.size());
      if (!std::isfinite(y) || !std::isfinite(paid)) continue;
      if (kind == 0) {
        double f[4], g[12];
        grad(i, W.th[B.bi[i]] - W.th[B.bj[i]], W.v[B.bi[i]], W.v[B.bj[i]], f, g);
        const double v = W.v[e ? B.bj[i] : B.bi[i]];
        const double a = std::hypot(f[2 * e], f[2 * e + 1]), lim = rc[i] * (B.line[i] ? v : 1),
                     over = std::max(a - lim, std::min(paid, 0.5)), up = (lim + over) / std::max(a, 1e-6);
        R.hit.push_back({i, e, up * f[2 * e], up * f[2 * e + 1], v, over});
        Q.yh.push_back(y);
      } else {
        const double over = std::min(paid, 0.05);
        R.vhit.push_back({i, (bool)e, e ? vkh[i] + over : vkl[i] - over, over});
        Q.yv.push_back(y);
      }
    }
    static const Sens none;
    rows(k, W, R, &Q, none, true, old, L, true);
  }
  // ready: W holds the state of outage k; otherwise it is computed if a strong coupling needs it
  // own: only sensitivities from the factors in W are used
  void rows(int k, Work& W, const CtgOut& R, const Opt* O, const Sens& S, bool ready, const vector<Row>& old,
            vector<Row>& L, bool own = false) const {
    if (R.status) return;
    const auto& K = N.ctg[k];
    const int out = K.br >= 0 ? B.pos[K.br] : -1, gb = K.gen >= 0 ? B.ls.iperm[N.gen[K.gen].bus] : -1;
    if (out < 0 && (K.gen < 0 || !N.gen[K.gen].on)) return;
    int ar[2];
    areas(k, ar);
    double la = 0;
    vector<std::pair<int, double>> al;
    for (int a : ar)
      if (a >= 0)
        for (const GB& g : agen[a])
          if (g.g != K.gen &&
              (K.dead.empty() || std::find(K.dead.begin(), K.dead.end(), N.gen[g.g].bus) == K.dead.end())) {
            const double x = p0[g.g] + g.alpha * R.delta;
            if (x > g.lo && x < g.hi) {
              const int i = B.ls.iperm[N.gen[g.g].bus];
              al.push_back({i, g.alpha});
              la += g.alpha * loss[2 * i];
            }
          }
    const double b1 = go::PC[0] * N.base, b2 = go::PC[1] * N.base, b3 = go::PC[2] * N.base, w1 = go::PB[0] / N.base;
    vector<double> z(2 * nb);
    auto adj = [&](Row& q, int base) {  // base: index of the base case sensitivity, or -1 for the outage's own
      if (base < 0)
        lu.solve_t(z.data(), &W.pan);
      else
        std::copy(S.z[base].begin(), S.z[base].end(), z.begin());
      double za = 0;
      for (auto& e : al) za += e.second * z[2 * e.first];
      const double f = std::fabs(la) > 1e-9 ? za / la : 0;
      auto P = [&](int i) { return (i == B.ref ? 0 : z[2 * i]) - f * loss[2 * i]; };
      auto Q = [&](int i) { return z[2 * i + 1] - f * loss[2 * i + 1]; };
      if (out >= 0) {
        const int i = B.bi[out], j = B.bj[out];
        q.m[0] = P(i) - P(j);
        q.m[1] = Q(i) - Q(j);
        q.u0[0] = F0[4 * out];
        q.u0[1] = F0[4 * out + 1];
      } else {
        q.m[0] = -P(gb);
        q.m[1] = 0;
        q.u0[0] = p0[K.gen];
        q.u0[1] = 0;
      }
    };
    for (size_t h = 0; h < R.hit.size(); ++h) {
      const Hit& H = R.hit[h];
      if (!wants(H, old)) continue;
      const int l = H.br, i = B.bi[l], j = B.bj[l], sd = H.side;
      const double y = O && !O->yh.empty() ? O->yh[h] : 0;
      Row q{};
      q.n = 1;
      q.k = k;
      q.br = B.id[l];
      q.side = sd;
      q.bus = -1;
      q.R = rc[l];
      q.cP = H.P - F0[4 * l + 2 * sd];
      q.cQ = H.Q - F0[4 * l + 2 * sd + 1];
      q.cv = H.v - v0[sd ? j : i];
      const double a = std::max(std::hypot(H.P, H.Q), 1e-6);
      q.dP = H.P / a;
      q.dQ = H.Q / a;
      auto small = [&] { return std::max(std::fabs(q.m[0]), std::fabs(q.m[1])) < weak; };
      if (!own) adj(q, S.at.at(key(H)));
      if (own || !small()) {
        if (!ready) {
          run(k, W);
          ready = true;
        }
        double f[4], g[12];
        grad(l, W.th[i] - W.th[j], W.v[i], W.v[j], f, g);
        gradient(H, g, q.dP, q.dQ, z.data());
        adj(q, -1);
      }
      q.w[0] = w1;
      q.weak = small();
      if (go::strict_limits) {
        q.c[0] = q.c[1] = q.c[2] = go::PC[0] * N.base;
        q.w[1] = 5 * w1;
      } else if (O && y > b2) {
        q.c[0] = b1;
        q.c[1] = b2;
        q.w[1] = std::max(0.5 * H.over, w1);
        q.c[2] = std::min(y, b3);
      } else if (O) {
        const double y2 = std::max(y, 0.02 * b1);
        q.c[0] = std::min(b1, y2);
        q.c[1] = y2;
        q.w[1] = std::max(H.over - w1, 0.0) + w1;
        q.c[2] = std::max(y2, H.over > 0 ? std::min(b2, 1.5 * y2) : 2 * b1);
      } else {
        q.c[0] = b1;
        q.c[1] = 2 * b1;
        q.w[1] = 5 * w1;
        q.c[2] = b2;
      }
      L.push_back(q);
    }
    for (size_t h = 0; h < R.vhit.size(); ++h) {
      const VHit& H = R.vhit[h];
      if (!wants(H, old)) continue;
      const bool in = H.over < -vtight;
      const int i = H.bus;
      const double y = O && !O->yv.empty() ? O->yv[h] : 0;
      Row q{};
      q.n = 1;
      q.k = k;
      q.br = -1;
      q.bus = B.ls.perm[i];
      q.sg = H.up ? 1 : -1;
      q.cv = H.v - v0[i];
      q.lim = H.up ? vkh[i] : vkl[i];
      if (!own) adj(q, S.at.at(key(H)));
      if (!ready && std::max(std::fabs(q.m[0]), std::fabs(q.m[1])) >= weak * std::max(z[2 * i + 1], 1e-3)) {
        run(k, W);
        ready = true;
      }
      if (ready) {
        std::fill(z.begin(), z.end(), 0.0);
        z[2 * i + 1] = 1;
        adj(q, -1);
      }
      const double X = std::max(z[2 * i + 1], 1e-3), c1 = b1 / X, c2 = b2 / X;
      q.w[0] = w1 * X;
      q.weak = std::max(std::fabs(q.m[0]), std::fabs(q.m[1])) < weak * X;
      if (go::strict_limits) {
        q.c[0] = q.c[1] = q.c[2] = go::PC[0] * N.base;
        q.w[0] = w1;
        q.w[1] = 5 * w1;
      } else if (O && y > c2) {
        q.c[0] = c1;
        q.c[1] = c2;
        q.w[1] = std::max(0.5 * H.over, q.w[0]);
        q.c[2] = std::min(y, b3 / X);
      } else if (O && y > 1e-3 * c1) {
        const double y2 = std::min(y, c2);
        q.c[0] = std::min(c1, y2);
        q.c[1] = y2;
        q.w[1] = std::max(H.over, 0.0) + q.w[0];
        q.c[2] = std::min(c2, 2 * std::max(y2, c1));
      } else if (!O) {  // the outage may move its shunts: count on most of their range
        double rl = 0;  // nothing if the repair has already failed
        if (H.over < 2e-5)
          for (int e : shunt) {
            const double ve = ready ? W.v[e] : v0[e], be = ready ? W.b[e] : b0[e], d = z[2 * e + 1] * ve * ve;
            rl += std::max(d, 0.0) * (H.up ? be - B.blo[e] : B.bhi[e] - be);
          }
        q.lim += q.sg * 0.8 * rl;
        if (H.over - 0.8 * rl < -vtight && !in) continue;
        q.c[0] = c1;
        q.c[1] = 2 * c1;
        q.w[1] = 5 * q.w[0];
        q.c[2] = c2;
      }
      // shunts repair it for free
      else {
        if (H.over > 0) q.lim += q.sg * H.over;
        q.c[0] = c1;
        q.c[1] = 2 * c1;
        q.w[1] = q.w[0];
        q.c[2] = c2;
      }
      L.push_back(q);
    }
  }
  // areas whose generators respond to outage k
  void areas(int k, int* ar) const {
    const auto& K = N.ctg[k];
    ar[0] = ar[1] = -1;
    if (K.gen >= 0) {
      ar[0] = area[B.ls.iperm[N.gen[K.gen].bus]];
      return;
    }
    if (K.br >= 0) {
      ar[0] = area[B.ls.iperm[N.br[K.br].i]];
      const int z = area[B.ls.iperm[N.br[K.br].j]];
      if (z != ar[0]) ar[1] = z;
    }
  }
  // state of the last run in the numbering of the net
  Point point(const Work& W, const CtgOut& R, int k) const {
    Point x;
    x.th.resize(nb);
    x.v.resize(nb);
    x.b.resize(nb);
    x.p = W.p;
    x.q.assign(N.gen.size(), 0.0);
    x.delta = R.delta;
    const int gout = N.ctg[k].gen;
    for (int i = 0; i < nb; ++i) {
      const int q = B.ls.perm[i];
      x.th[q] = W.th[i];
      x.v[q] = W.v[i];
      x.b[q] = W.b[i];
      double lo = 0, hi = 0;  // units with a free reactive output
      for (int g : gat[i])
        if (g != gout) {
          const auto& u = N.gen[g];
          if (u.qh - u.ql > 1e-9) {
            lo += u.ql;
            hi += u.qh;
          } else
            x.q[g] = u.ql;
        }
      if (hi - lo < 1e-9) continue;
      const char ty = W.type[i];
      const double fr = ty == PV     ? std::min(std::max((-W.r[2 * i + 1] - lo) / (hi - lo), 0.0), 1.0)
                        : ty == QMAX ? 1
                                     : 0;
      for (int g : gat[i])
        if (g != gout) {
          const auto& u = N.gen[g];
          if (u.qh - u.ql > 1e-9) x.q[g] = u.ql + fr * (u.qh - u.ql);
        }
    }
    return x;
  }
};
}  // namespace scopf
