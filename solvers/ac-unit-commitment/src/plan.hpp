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

// On/off schedules of the devices and what they mean for each period: bounds, trajectories, pieces of the cost.
#pragma once
#include "opf.hpp"
#include "score.hpp"

namespace uc {
struct Plan {
  vector<signed char> u;
  vector<double> traj, plo, phi;
  vector<signed char> act;  // [device * T + t]: status; power while starting or stopping; range of p_on
  void init(const Problem& P) {
    const size_t n = P.dev.size() * P.T;
    u.assign(n, 0);
    traj.assign(n, 0.0);
    plo = phi = traj;
    act.assign(n, 0);
  }
  // bounds that follow from the schedule of one device: capacity, start-up and shut-down ramps
  void bounds(const Problem& P, int j) {
    const Dev& d = P.dev[j];
    const int T = P.T;
    const size_t b = P.at(j, 0);
    const signed char* U = &u[b];
    static thread_local vector<double> a, c;
    a.resize(T);
    c.resize(T);
    trajectory(P, j, U, a.data(), c.data());
    for (int t = 0; t < T; ++t) {
      const size_t i = b + t;
      traj[i] = a[t] + c[t];
      act[i] = (signed char)(U[t] + (a[t] > 0) + (c[t] > 0));
      if (!U[t]) {
        plo[i] = phi[i] = 0;
        continue;
      }
      double lo = P.pmin[i], hi = P.pmax[i];
      const int up = t ? U[t - 1] : d.u0;
      {
        double w = 0;
        for (int k = P.bp[i]; k < P.bp[i + 1]; ++k) w += P.blk[k].w;
        hi = std::min(hi, w);
      }
      if (!up)
        hi = std::min(hi, (t ? a[t - 1] + c[t - 1] : d.p0) + P.dt[t] * d.rsu);
      else if (t == 0)
        hi = std::min(hi, d.p0 + P.dt[0] * d.ru);
      if (up && t == 0) lo = std::max(lo, d.p0 - P.dt[0] * d.rd);
      if (t + 1 < T && !U[t + 1]) hi = std::min(hi, a[t + 1] + c[t + 1] + P.dt[t + 1] * d.rsd);
      plo[i] = lo;
      phi[i] = std::max(hi, lo);
    }
  }
};
// Lower convex hull of { off } and { on, cost of being on + cost of p }: pieces from 0, and the output where the unit
// is fully on.
inline double hull(const Problem& P, int j, int t, double extra, vector<Block>& out) {
  const size_t i = P.at(j, t);
  const double F = P.dev[j].con + extra, lo = P.pmin[i], hi = P.pmax[i];
  double best = 1e300, ps = 0, p = 0, c = 0;
  auto look = [&](double q, double e) {
    if (q > 1e-9 && q >= lo - 1e-12 && (F + e) / q < best - 1e-12) {
      best = (F + e) / q;
      ps = q;
    }
  };
  look(lo, P.energy(j, t, lo));
  for (int k = P.bp[i]; k < P.bp[i + 1]; ++k) {
    const double w = std::min(P.blk[k].w, hi - p);
    if (w <= 0) break;
    p += w;
    c += w * P.blk[k].c;
    look(p, c);
  }
  if (ps <= 0) return 0;
  out.push_back({best, ps});
  p = 0;
  for (int k = P.bp[i]; k < P.bp[i + 1]; ++k) {
    const double a = std::max(p, ps), e = std::min(p + P.blk[k].w, hi);
    if (e > a + 1e-12) out.push_back({P.blk[k].c, e - a});
    p += P.blk[k].w;
  }
  return ps;
}
// relax: producers that may be off get the hull above (commit[j]: extra cost per hour of being on)
// own: relaxed producers get a status of their own instead of the hull
inline void make_spec(const Problem& P, const Plan& pl, int t, bool relax, Spec& s,
                      const vector<double>* extra = nullptr, bool own = false) {
  const int nd = (int)P.dev.size(), nb = (int)P.bus.size();
  s.t = t;
  for (auto* v : {&s.lo, &s.hi, &s.fix, &s.pstar}) v->assign(nd, 0.0);
  s.mode.assign(nd, 0);
  s.act.assign(nd, 0);
  s.bp.assign(nd + 1, 0);
  s.blk.clear();
  for (int j = 0; j < nd; ++j) {
    const Dev& d = P.dev[j];
    const size_t i = P.at(j, t);
    if (relax && own && d.pr && !P.ulo[i] && P.uhi[i] && P.pmax[i] > 1e-6) {
      s.mode[j] = 3;
      s.act[j] = 1;
      s.lo[j] = 0;
      s.ucost.resize(nd, 0.0);
      s.ucost[j] = d.con + (extra ? (*extra)[j] : 0);
      double x = 0;
      for (int k = P.bp[i]; k < P.bp[i + 1] && x < P.pmax[i] - 1e-10; ++k) {
        const double w = std::min(P.blk[k].w, P.pmax[i] - x);
        s.blk.push_back({P.blk[k].c, w});
        x += w;
      }
      s.hi[j] = x;
    } else if (relax && d.pr && !P.ulo[i] && P.uhi[i]) {
      const size_t b = s.blk.size();
      const double ps = hull(P, j, t, extra ? (*extra)[j] : 0, s.blk);
      if (ps > 0) {
        s.mode[j] = 2;
        s.act[j] = 1;
        s.lo[j] = 0;
        double w = 0;
        for (size_t k = b; k < s.blk.size(); ++k) w += s.blk[k].w;
        s.hi[j] = w;
        s.pstar[j] = ps;
      } else {
        s.mode[j] = 1;
        s.act[j] = 1;
      }
    } else if (relax ? P.uhi[i] : pl.u[i]) {
      s.mode[j] = 1;
      s.act[j] = 1;
      const double lo = relax ? P.pmin[i] : pl.plo[i], hi = relax ? P.pmax[i] : pl.phi[i];
      s.lo[j] = lo;
      s.hi[j] = hi;
      double p = 0;
      double end = lo;
      for (int k = P.bp[i]; k < P.bp[i + 1] && p < hi; ++k) {
        const double a = std::max(p, lo), e = std::min(p + P.blk[k].w, hi);
        if (e > a + 1e-10) {
          s.blk.push_back({d.pr ? P.blk[k].c : -P.blk[k].c, e - a});
          end = e;
        }
        p += P.blk[k].w;
      }
      s.hi[j] = std::max(lo, end);
    } else if (!relax) {
      s.fix[j] = pl.traj[i];
      s.act[j] = pl.act[i];
    }
    s.bp[j + 1] = (int)s.blk.size();
  }
  s.blo.assign(nb, 0.0);
  s.bhi = s.pd = s.qd = s.blo;
  for (auto& h : P.sh) {
    const double a = h.b * h.lo, b = h.b * h.hi;
    s.blo[h.bus] += std::min(a, b);
    s.bhi[h.bus] += std::max(a, b);
  }
}
inline void first_state(const Problem& P, State& s) {
  const size_t nb = P.bus.size(), nd = P.dev.size(), nl = P.br.size();
  s.ok = false;
  s.th.assign(nb, 0.0);
  s.v.resize(nb);
  s.b.assign(nb, 0.0);
  for (size_t i = 0; i < nb; ++i)
    s.v[i] = std::min(std::max(1.0, P.bus[i].lo + 0.4 * (P.bus[i].hi - P.bus[i].lo)), P.bus[i].hi);
  for (auto& h : P.sh) s.b[h.bus] += h.b * h.s0;
  s.tm.resize(nl);
  s.ta.resize(nl);
  for (size_t k = 0; k < nl; ++k) {
    s.tm[k] = P.br[k].tm0;
    s.ta[k] = P.br[k].ta0;
  }
  s.p.assign(nd, 0.0);
  s.q = s.p;
  s.lp.assign(nb, 0.0);
  s.lq = s.lp;
  for (auto& r : s.r) r.assign(nd, 0.0);
}
}  // namespace uc
