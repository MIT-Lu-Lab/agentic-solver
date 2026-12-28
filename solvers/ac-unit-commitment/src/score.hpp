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

// Exact evaluation of a solution, term by term as the official evaluator does it (C3DataUtilities, evaluation.py).
#pragma once
#include "secure.hpp"

namespace uc {
struct Score {
  double z = 0, value = 0, cost = 0, on = 0, su = 0, sd = 0, sus = 0, sw = 0, over = 0, res = 0, busp = 0, busq = 0,
         zres = 0, qres = 0, energy = 0, worst = 0, mean = 0;
  double maxp = 0, maxq = 0, viol = 0;
  std::string what;
  bool ok = true;
  vector<double> zt;
  double zone[8] = {};
  void print() const {
    std::printf(
        "z %.6f  %s  viol %.2e %s | value %.2f cost %.2f on %.2f su %.2f sd %.2f sus %.2f sw %.2f | over %.2f res %.2f "
        "busP %.4f (max %.1e) busQ %.4f (max %.1e) zone %.2f (rgu %.0f rgd %.0f scr %.0f nsc %.0f rru %.0f rrd %.0f) "
        "qzone %.2f energy %.2f ctg worst %.2f mean %.2f\n",
        z, ok ? "FEASIBLE" : "INFEASIBLE", viol, what.c_str(), value, cost, on, su, sd, sus, sw, over, res, busp, maxp,
        busq, maxq, zres, zone[0], zone[1], zone[2], zone[3], zone[4], zone[5], qres, energy, worst, mean);
  }
};
// Power that a unit produces while starting up or shutting down, for one device's on/off schedule.
inline void trajectory(const Problem& P, int j, const signed char* u, double* psu, double* psd) {
  const Dev& d = P.dev[j];
  const int T = P.T;
  for (int t = 0; t < T; ++t) psu[t] = psd[t] = 0;
  for (int s = 0; s < T; ++s) {
    const int b = s ? u[s - 1] : d.u0;
    if (u[s] > b)
      for (int t = s - 1; t >= 0; --t) {
        const double p = P.pmin[P.at(j, s)] - d.rsu * (P.tb[s] - P.tb[t]);
        if (p <= 0) break;
        psu[t] += p;
      }
    if (u[s] < b) {
      const double p1 = s ? P.pmin[P.at(j, s - 1)] : d.p0;
      for (int t = s; t < T; ++t) {
        const double p = p1 - d.rsd * (P.tb[t] - P.ta[s]);
        if (p <= 0) break;
        psd[t] += p;
      }
    }
  }
}
// pf qf pt qt
inline void branch_flow(const Branch& b, double tm, double ta, double vi, double vj, double d, double* f) {
  const double dl = d - ta, c = std::cos(dl), s = std::sin(dl), ii = vi * vi / (tm * tm), jj = vj * vj,
               ij = vi * vj / tm;
  f[0] = (b.g + b.gf * 1) * ii - ij * (b.g * c + b.b * s);
  f[1] = -(b.b + b.bf) * ii - ij * (b.g * s - b.b * c);
  f[2] = (b.g + b.gt) * jj - ij * (b.g * c - b.b * s);
  f[3] = -(b.b + b.bt) * jj + ij * (b.g * s + b.b * c);
}
struct Evaluated {
  vector<double> inj, qm;
};
inline Score evaluate(const Problem& P, const Solution& S, const Security& sec, Security::Out* so = nullptr,
                      double keep = 1e300, Evaluated* ev = nullptr, bool checkctg = true) {
  const int T = P.T, nb = (int)P.bus.size(), nd = (int)P.dev.size(), nl = (int)P.br.size();
  Score R;
  R.zt.assign(T, 0.0);
  auto bad = [&](double v, const char* w, const std::string& u, int t) {
    if (v > R.viol) {
      R.viol = v;
      R.what = std::string(w) + " " + u + " t=" + std::to_string(t);
    }
    if (v > 1e-8) R.ok = false;
  };
  auto add = [&](double& term, int t, double x, double sg) {
    term += x;
    R.z += sg * x;
    R.zt[t] += sg * x;
  };
  vector<double> bp((size_t)nb * T, 0.0), bq = bp, inj((size_t)nb * T, 0.0), pt((size_t)nd * T);
  vector<double> psu(T), psd(T);
  const double tol = Problem::TE;
  vector<double> req(P.pz.size() * T * 2, 0.0);
  for (int j = 0; j < nd; ++j) {
    const Dev& d = P.dev[j];
    const signed char* u = &S.u[P.at(j, 0)];
    trajectory(P, j, u, psu.data(), psd.data());
    double up = d.up0, dn = d.dn0, pl = d.p0;
    vector<int> starts(T, 0);
    for (int t = 0; t < T; ++t) {
      const size_t i = P.at(j, t);
      const double dt = P.dt[t];
      const int b = t ? u[t - 1] : d.u0, U = u[t], su = U > b, sd = U < b;
      const double pon = S.pon[i], p = pon + psu[t] + psd[t], q = S.q[i], pm = P.pmax[i], pn = P.pmin[i];
      double r[NRES];
      for (int k = 0; k < NRES; ++k) r[k] = S.r[k][i];
      pt[i] = p;
      starts[t] = su;
      bad(U - P.uhi[i], "on_max", d.uid, t);
      bad(P.ulo[i] - U, "on_min", d.uid, t);
      if (U != 0 && U != 1) bad(1, "integer", d.uid, t);
      if (sd && up < d.upmin - tol) bad(1, "min_up", d.uid, t);
      if (su && dn < d.dnmin - tol) bad(1, "min_down", d.uid, t);
      if (su) {
        add(R.su, t, d.csu, -1);
        double c = 0;
        for (auto& s : d.sus)
          if (dn <= s.second + tol) c = std::min(c, s.first);
        add(R.sus, t, c, -1);
      }
      if (sd) add(R.sd, t, d.csd, -1);
      if (U) add(R.on, t, d.con * dt, -1);
      if (U) {
        up += dt;
        dn = 0;
      } else {
        dn += dt;
        up = 0;
      }
      const double e = P.energy(j, t, p) * dt;
      if (d.pr)
        add(R.cost, t, e, -1);
      else
        add(R.value, t, e, 1);
      {
        double w = 0;
        for (int k = P.bp[i]; k < P.bp[i + 1]; ++k) w += P.blk[k].w;
        bad(p - w, "energy blocks", d.uid, t);
      }
      bad(p - pl - dt * (d.ru * (U - su) + d.rsu * (1 - U + su)), "ramp_up", d.uid, t);
      bad(pl - p - dt * (d.rd * U + d.rsd * (1 - U)), "ramp_down", d.uid, t);
      pl = p;
      double rc = 0;
      for (int k = 0; k < NRES; ++k) {
        bad(-r[k], "reserve_nonneg", d.uid, t);
        rc += r[k] * P.rc[k][i];
      }
      add(R.res, t, rc * dt, -1);
      const int off = 1 - U;
      const double* c = d.cap;
      bad(r[RGU] - c[0] * U, "rgu", d.uid, t);
      bad(r[RGD] - c[1] * U, "rgd", d.uid, t);
      bad(r[RGU] + r[SCR] - c[2] * U, "scr", d.uid, t);
      bad(r[NSC] - c[3] * off, "nsc", d.uid, t);
      bad(r[RGU] + r[SCR] + r[RRU] - c[4] * U, "rru_on", d.uid, t);
      bad(r[NSC] + r[RUF] - c[6] * off, "rru_off", d.uid, t);
      bad(r[RGD] + r[RRD] - c[5] * U, "rrd_on", d.uid, t);
      bad(r[RDF] - c[7] * off, "rrd_off", d.uid, t);
      const double upr = r[RGU] + r[SCR] + r[RRU], dnr = r[RGD] + r[RRD], ps = psu[t] + psd[t];
      if (d.pr) {
        bad(pon + upr - pm * U, "p_on_max", d.uid, t);
        bad(pn * U - pon + dnr, "p_on_min", d.uid, t);
        bad(ps + r[NSC] + r[RUF] - pm * off, "p_off_max", d.uid, t);
        bad(r[RDF], "rrd_off producer", d.uid, t);
      } else {
        bad(pon + dnr - pm * U, "p_on_max", d.uid, t);
        bad(pn * U - pon + upr, "p_on_min", d.uid, t);
        bad(ps + r[RDF] - pm * off, "p_off_max", d.uid, t);
        bad(r[NSC] + r[RUF], "nsc consumer", d.uid, t);
      }
      const double a = d.pr ? r[QRU] : r[QRD], z = d.pr ? r[QRD] : r[QRU];
      const int A = U + (psu[t] > 0) + (psd[t] > 0);
      bad(q + a - P.qmax[i] * A, "q_max", d.uid, t);
      bad(P.qmin[i] * A - q + z, "q_min", d.uid, t);
      if (d.cone_hi) {
        bad(q + a - d.q0h * A - d.bh * p, "q_p_max", d.uid, t);
        bad(d.q0l * A + d.bl * p - q + z, "q_p_min", d.uid, t);
      }
      if (d.lin) {
        bad(std::fabs(q - d.q0h * A - d.bh * p), "q_p_lin", d.uid, t);
        bad(a + z, "q_p_lin_res", d.uid, t);
      }
      const double sg = d.pr ? 1 : -1;
      bp[(size_t)d.bus * T + t] += sg * p;
      bq[(size_t)d.bus * T + t] += sg * q;
      inj[(size_t)d.bus * T + t] += sg * p;
      for (int y : P.bus[d.bus].pz) {
        double* o = &req[((size_t)y * T + t) * 2];
        if (d.pr)
          o[1] = std::max(o[1], p);
        else
          o[0] += p;
      }
    }
    for (auto& w : d.starts) {
      int n = 0;
      for (int t = 0; t < T; ++t)
        if (w.a - tol <= P.ta[t] && P.ta[t] < w.b - tol) n += starts[t];
      bad(n - w.lim, "max_startups", d.uid, 0);
    }
    for (int s = 0; s < 2; ++s)
      for (auto& w : s ? d.emin : d.emax) {
        double e = 0;
        for (int t = 0; t < T; ++t) {
          const double m = 0.5 * (P.ta[t] + P.tb[t]);
          if (w.a + tol < m && m <= w.b + tol) e += P.dt[t] * pt[P.at(j, t)];
        }
        const double v = s ? w.lim - e : e - w.lim;
        if (v > 0) {
          R.energy += P.ce * v;
          R.z -= P.ce * v;
        }
      }
  }
  for (size_t y = 0; y < P.pz.size(); ++y) {
    const Zone& Z = P.pz[y];
    for (int t = 0; t < T; ++t) {
      double s[NRES] = {};
      for (int j : Z.dev)
        for (int k = 0; k < 8; ++k) s[k] += S.r[k][P.at(j, t)];
      const double cs = req[(y * T + t) * 2], mx = req[(y * T + t) * 2 + 1];
      double a = Z.s[0] * cs - s[RGU];
      const double dt = P.dt[t];
      auto z = [&](int k, double sh) {
        const double x = std::max(sh, 0.0) * Z.c[k] * dt;
        R.zone[k] += x;
        add(R.zres, t, x, -1);
      };
      z(0, a);
      z(1, Z.s[1] * cs - s[RGD]);
      a += Z.s[2] * mx - s[SCR];
      z(2, a);
      a += Z.s[3] * mx - s[NSC];
      z(3, a);
      z(4, Z.req[0][t] - s[RRU] - s[RUF]);
      z(5, Z.req[1][t] - s[RRD] - s[RDF]);
    }
  }
  for (auto& Z : P.qz)
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < 2; ++k) {
        double s = 0;
        for (int j : Z.dev) s += S.r[QRU + k][P.at(j, t)];
        add(R.qres, t, std::max(Z.req[k][t] - s, 0.0) * Z.c[k] * P.dt[t], -1);
      }
  for (int i = 0; i < nb; ++i)
    for (int t = 0; t < T; ++t) {
      const double v = S.v[(size_t)i * T + t];
      bad(v - P.bus[i].hi, "v_max", P.bus[i].uid, t);
      bad(P.bus[i].lo - v, "v_min", P.bus[i].uid, t);
    }
  for (size_t h = 0; h < P.sh.size(); ++h) {
    const Shunt& s = P.sh[h];
    for (int t = 0; t < T; ++t) {
      const int k = S.step[h * T + t];
      bad(k - s.hi, "shunt", s.uid, t);
      bad(s.lo - k, "shunt", s.uid, t);
      const double v = S.v[(size_t)s.bus * T + t], p = s.g * k * v * v;
      bp[(size_t)s.bus * T + t] -= p;
      inj[(size_t)s.bus * T + t] -= p;
      bq[(size_t)s.bus * T + t] += s.b * k * v * v;
    }
  }
  for (size_t h = 0; h < P.dc.size(); ++h) {
    const Dc& d = P.dc[h];
    for (int t = 0; t < T; ++t) {
      const size_t i = h * T + t;
      const double p = S.pdc[i];
      bad(std::fabs(p) - d.P, "pdc", d.uid, t);
      bad(S.qdf[i] - d.qfh, "qdc", d.uid, t);
      bad(d.qfl - S.qdf[i], "qdc", d.uid, t);
      bad(S.qdt[i] - d.qth, "qdc", d.uid, t);
      bad(d.qtl - S.qdt[i], "qdc", d.uid, t);
      bp[(size_t)d.f * T + t] -= p;
      bp[(size_t)d.t * T + t] += p;
      bq[(size_t)d.f * T + t] -= S.qdf[i];
      bq[(size_t)d.t * T + t] -= S.qdt[i];
    }
  }
  vector<double> qm((size_t)nl * T, 0.0);
  for (int k = 0; k < nl; ++k) {
    const Branch& b = P.br[k];
    for (int t = 0; t < T; ++t) {
      const size_t i = (size_t)k * T + t;
      const int o = S.on[i], l = t ? S.on[i - 1] : b.on0;
      if (o != l) add(R.sw, t, o > l ? b.con : b.coff, -1);
      if (o != 0 && o != 1) bad(1, "integer", b.uid, t);
      if (b.xf) {
        bad(S.tm[i] - b.tmhi, "tau", b.uid, t);
        bad(b.tmlo - S.tm[i], "tau", b.uid, t);
        bad(S.ta[i] - b.tahi, "phi", b.uid, t);
        bad(b.talo - S.ta[i], "phi", b.uid, t);
      }
      if (!o) continue;
      double f[4];
      branch_flow(b, S.tm[i], S.ta[i], S.v[(size_t)b.f * T + t], S.v[(size_t)b.t * T + t],
                  S.th[(size_t)b.f * T + t] - S.th[(size_t)b.t * T + t], f);
      bp[(size_t)b.f * T + t] -= f[0];
      bq[(size_t)b.f * T + t] -= f[1];
      bp[(size_t)b.t * T + t] -= f[2];
      bq[(size_t)b.t * T + t] -= f[3];
      qm[i] = std::max(std::fabs(f[1]), std::fabs(f[3]));
      add(R.over, t,
          std::max(0.0, std::sqrt(std::max(f[0] * f[0] + f[1] * f[1], f[2] * f[2] + f[3] * f[3])) - b.S) * P.cs *
              P.dt[t],
          -1);
    }
  }
  for (int i = 0; i < nb; ++i)
    for (int t = 0; t < T; ++t) {
      const double p = std::fabs(bp[(size_t)i * T + t]), q = std::fabs(bq[(size_t)i * T + t]);
      R.maxp = std::max(R.maxp, p);
      R.maxq = std::max(R.maxq, q);
      add(R.busp, t, p * P.cp * P.dt[t], -1);
      add(R.busq, t, q * P.cq * P.dt[t], -1);
    }
  if (checkctg) {
    Security& sm = const_cast<Security&>(sec);
    sm.dcp = S.pdc;
    for (size_t h = 0; h < P.dc.size(); ++h)
      for (int t = 0; t < T; ++t) {
        inj[(size_t)P.dc[h].f * T + t] -= S.pdc[h * T + t];
        inj[(size_t)P.dc[h].t * T + t] += S.pdc[h * T + t];
      }
    // the slack is spread before the dc flows are taken off; they sum to zero, so the order does not matter
    {
      std::string last;
      for (int t = 0; t < T; ++t) {
        std::string s(nl, 0);
        for (int k = 0; k < nl; ++k) s[k] = S.on[(size_t)k * T + t];
        if (s != last && !sec.connected(reinterpret_cast<const signed char*>(s.data()), 1))
          bad(1, "disconnected", "", t);
        last = s;
      }
    }
    Security::Out o = sec.run(S.on.data(), inj, S.ta, qm, so != nullptr, keep);
    if (o.island > 0) bad(1, "contingency disconnects", "", 0);
    for (int t = 0; t < T; ++t) {
      add(R.worst, t, o.worst[t], -1);
      add(R.mean, t, o.mean[t], -1);
    }
    if (so) *so = std::move(o);
  }
  if (ev) {
    ev->inj = inj;
    ev->qm = qm;
  }
  return R;
}
}  // namespace uc
