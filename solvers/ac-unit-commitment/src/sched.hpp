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

// Best schedule of one device against prices: dynamic program over its on/off runs. Inside a run the value of the
// output p is a concave piecewise linear function that is carried from period to period through the ramp limits.
// Prices move with the device's own output: d(price) = -kappa (p - pref), so that leaving pref costs
// kappa/2 (p - pref)^2.
#pragma once
#include "plan.hpp"

namespace uc {
struct Pw {  // concave: value v at a, then slopes s over widths w, falling
  double a = 0, v = 0;
  int n = 0;
  static constexpr int MAX = 160;
  double s[MAX], w[MAX];
  bool ok = false;
  Pw() {}
  Pw(const Pw& o) { *this = o; }
  // only the pieces in use
  Pw& operator=(const Pw& o) {
    if (this == &o) return *this;
    a = o.a;
    v = o.v;
    n = o.n;
    ok = o.ok;
    std::copy(o.s, o.s + n, s);
    std::copy(o.w, o.w + n, w);
    return *this;
  }
  double end() const {
    double b = a;
    for (int i = 0; i < n; ++i) b += w[i];
    return b;
  }
  double best(double* at = nullptr) const {
    double x = a, y = v;
    for (int i = 0; i < n && s[i] > 0; ++i) {
      x += w[i];
      y += s[i] * w[i];
    }
    if (at) *at = x;
    return y;
  }
  void clip(double l, double h) {  // restrict to [l, h]
    if (!ok) return;
    double b = end();
    if (l > b + 1e-9 || h < a - 1e-9 || h < l - 1e-9) {
      ok = false;
      return;
    }
    l = std::min(l, b);
    h = std::max(h, a);
    if (h < l) h = l;
    int i = 0;
    while (i < n && a + w[i] <= l) {
      v += s[i] * w[i];
      a += w[i];
      ++i;
    }
    if (i < n && l > a) {
      v += s[i] * (l - a);
      w[i] -= l - a;
      a = l;
    }
    if (i) {
      for (int k = i; k < n; ++k) {
        s[k - i] = s[k];
        w[k - i] = w[k];
      }
      n -= i;
    }
    double x = a;
    for (i = 0; i < n; ++i) {
      if (x + w[i] >= h) {
        w[i] = h - x;
        n = w[i] > 1e-12 ? i + 1 : i;
        break;
      }
      x += w[i];
    }
  }
  void widen(double dn, double up) {  // max over p' in [p - up, p + dn]
    if (!ok) return;
    int i = 0;
    while (i < n && s[i] > 0) ++i;
    if (n + 1 > MAX) {
      squeeze();
      i = 0;
      while (i < n && s[i] > 0) ++i;
    }
    for (int k = n; k > i; --k) {
      s[k] = s[k - 1];
      w[k] = w[k - 1];
    }
    s[i] = 0;
    w[i] = dn + up;
    ++n;
    a -= dn;
  }
  void squeeze() {  // join the narrowest pieces
    while (n > MAX / 2) {
      int b = 0;
      double q = 1e300;
      for (int i = 0; i + 1 < n; ++i) {
        const double e = (s[i] - s[i + 1]) * w[i] * w[i + 1] / (w[i] + w[i + 1]);
        if (e < q && !(s[i] > 0 && s[i + 1] < 0)) {
          q = e;
          b = i;
        }
      }
      const double z = w[b] + w[b + 1];
      s[b] = (s[b] * w[b] + s[b + 1] * w[b + 1]) / z;
      w[b] = z;
      for (int k = b + 1; k + 1 < n; ++k) {
        s[k] = s[k + 1];
        w[k] = w[k + 1];
      }
      --n;
    }
  }
  double at(double p) const {
    double x = a, y = v;
    for (int i = 0; i < n; ++i) {
      if (x + w[i] >= p) return y + s[i] * (p - x);
      x += w[i];
      y += s[i] * w[i];
    }
    return y;
  }
};
inline void plus(const Pw& f, const Pw& g, Pw& r) {  // sum on the common domain
  r.ok = false;
  if (!f.ok || !g.ok) return;
  const double l = std::max(f.a, g.a), h = std::min(f.end(), g.end());
  if (h < l - 1e-9) return;
  r.ok = true;
  r.a = l;
  r.v = f.at(l) + g.at(l);
  r.n = 0;
  int i = 0, j = 0;
  double xf = f.a, xg = g.a, x = l;
  while (i < f.n && xf + f.w[i] <= l + 1e-13) xf += f.w[i++];
  while (j < g.n && xg + g.w[j] <= l + 1e-13) xg += g.w[j++];
  while (x < h - 1e-12 && i < f.n && j < g.n) {
    const double e = std::min(std::min(xf + f.w[i], xg + g.w[j]), h);
    if (e > x + 1e-13) {
      if (r.n >= Pw::MAX - 2) r.squeeze();
      r.s[r.n] = f.s[i] + g.s[j];
      r.w[r.n++] = e - x;
    }
    x = std::max(x, e);
    if (xf + f.w[i] <= x + 1e-13) xf += f.w[i++];
    if (xg + g.w[j] <= x + 1e-13) xg += g.w[j++];
  }
}

// How the price level of one period moves with extra supply x: the offers and bids of the devices that are on, relative
// to the prices at their buses.
struct Market {
  struct Bid {
    double d, q;
    int j;
  };  // relative price, amount
  vector<Bid> up, dn;
  vector<double> cu, iu, cd, id;
  // up: more supply once the level rises to d >= 0, ascending; dn: less supply once it falls to d <= 0, descending
  double cap = 1e6;
  void index() {
    auto run = [](const vector<Bid>& b, vector<double>& c, vector<double>& i) {
      c.assign(1, 0.0);
      i.assign(1, 0.0);
      for (auto& e : b) {
        c.push_back(c.back() + e.q);
        i.push_back(i.back() + e.q * e.d);
      }
    };
    run(up, cu, iu);
    run(dn, cd, id);
  }
  void finish() {
    std::sort(up.begin(), up.end(), [](const Bid& a, const Bid& b) { return a.d < b.d; });
    std::sort(dn.begin(), dn.end(), [](const Bid& a, const Bid& b) { return a.d > b.d; });
    index();
  }
  int seen = 0;                                    // how many of the devices switched off since were taken out
  void sync(const vector<char>& off, int count) {  // off[j]: device j no longer bids
    if (seen == count) return;
    seen = count;
    auto rm = [&](vector<Bid>& b) {
      const size_t n = b.size();
      b.erase(std::remove_if(b.begin(), b.end(), [&](const Bid& e) { return e.j >= 0 && off[e.j]; }), b.end());
      return b.size() != n;
    };
    const bool a = rm(up), c = rm(dn);
    if (a || c) index();
  }
  double level(double x) const {
    if (x >= 0) {
      const size_t k = std::upper_bound(cd.begin(), cd.end(), x) - cd.begin();
      return k > dn.size() ? -cap : dn[k - 1].d;
    }
    const size_t k = std::upper_bound(cu.begin(), cu.end(), -x) - cu.begin();
    return k > up.size() ? cap : up[k - 1].d;
  }
  double area(double x) const {  // integral of the level from 0 to x
    if (x >= 0) {
      const size_t k = std::upper_bound(cd.begin(), cd.end(), x) - cd.begin();
      return id[k - 1] + (x - cd[k - 1]) * (k > dn.size() ? -cap : dn[k - 1].d);
    }
    const size_t k = std::upper_bound(cu.begin(), cu.end(), -x) - cu.begin();
    return -(iu[k - 1] + (-x - cu[k - 1]) * (k > up.size() ? cap : up[k - 1].d));
  }
};
struct Prices {  // for one device, T entries each
  vector<double> lam, kap, pref, qv;
  vector<std::array<double, 6>> pi;
  vector<double> mu;
  vector<const Market*> mk;
  vector<double> X, big, bigc;  // big: largest output of the zones, bigc: price of raising it
  vector<std::array<double, 6>> raw,
      top;  // reserve prices before they are limited to [0, price of a shortage], and that limit
  // what a surplus is worth for other changes of the schedule: value of one more unit (below 0: too much already), its
  // fall per unit (0 if there is none), its limit
  vector<std::array<double, 6>> worth, wk, wtop;
  // reserves (rows 1 and 2) that one more unit of the largest output calls for; empty: only their present price counts
  vector<std::array<double, 2>> req;
  vector<double>
      low;  // output below which the largest one of the zones does not fall any further, because others stay on
  vector<std::array<double, 6>> rk, rref;  // fall of the reserve prices per unit supplied, supply they refer to
  // price of power, its slope, reference output; value of reactive power; reserve prices; price of the largest output
};
struct Path {
  bool ok = false;
  double value = -1e300;
  vector<signed char> u;
  vector<double> p;
};  // p: total output

struct Scheduler {
  const Problem& P;
  int T;
  vector<Pw> f;
  vector<double> voff;
  vector<Pw> run;
  double sw = 0;                     // f: value when on, by period
  const signed char* ban = nullptr;  // periods in which the device has to stay off
  explicit Scheduler(const Problem& p) : P(p), T(p.T), f(p.T), voff(p.T) {}
  // Value of the reserves of a device with headroom up and dn (off: up is its capacity left), and what it supplies to
  // each reserve row. Caps are nested, so the dearest product comes first; prices fall with the amount, which scales
  // the offer. rise: how much the largest output goes up
  double reserve(const Dev& d, const Prices& w, int t, size_t i, bool on, double up, double dn, double* out = nullptr,
                 double rise = 0) const {
    const auto &K = w.rk[t], &R0 = w.rref[t], &raw = w.raw[t], &top = w.top[t], &B = w.worth[t], &KB = w.wk[t],
               &VB = w.wtop[t];
    const double* c = d.cap;
    up = std::max(up, 0.0);
    dn = std::max(dn, 0.0);
    double R[6] = {}, paid = 0;
    const auto cost = [&](int r) { return P.rc[r][i]; };
    // free capacity is offered at a price of zero as well
    const auto price = [&](int k, double x) {
      return std::min(std::max(raw[k] - K[k] * (x - R0[k]), 0.0), top[k]) + 1e-9 * top[k] +
             (KB[k] > 0 ? std::min(std::max(B[k] - KB[k] * (x - R0[k]), 0.0), VB[k]) : 0.0);
    };
    // f falls
    const auto root = [&](double hi, auto&& f) {
      if (hi <= 0 || f(0.0) <= 0) return 0.0;
      if (f(hi) >= 0) return hi;
      double a = 0, b = hi;
      for (int q = 0; q < 16; ++q) {
        const double m = 0.5 * (a + b);
        (f(m) > 0 ? a : b) = m;
      }
      return a;
    };
    // two products that share tot; without a difference in price near the present amounts
    const auto split = [&](int kx, double cx, double mx, int ky, double cy, double tot, double& x, double& y) {
      const double e = 1e-7 * (top[kx] + top[ky] + 1);
      x = root(std::min(mx, tot),
               [&](double v) { return price(kx, v) - cx - std::max(0.0, price(ky, tot - v) - cy) - e * (v - R0[kx]); });
      y = root(tot - x, [&](double v) { return price(ky, v) - cy; });
    };
    if (on) {
      const double tot = std::min(up, c[4]), m0 = std::min(c[0], c[2]), dc = cost(RGU) - cost(SCR),
                   e = 1e-7 * (top[1] + top[2] + top[3] + 1);
      const auto extra = [&](double g) { return g < m0 ? std::max(0.0, price(0, g) - dc) : 0.0; };
      const double y = root(std::min(c[2], tot),
                            [&](double v) {
                              return price(1, v) + price(2, v) - cost(SCR) + extra(v) -
                                     std::max(0.0, price(3, tot - v) - cost(RRU)) - e * (v - R0[1]);
                            }),
                   g = root(std::min(m0, y), [&](double v) { return price(0, v) - dc; });
      const double r = root(tot - y, [&](double v) { return price(3, v) - cost(RRU); });
      R[0] = g;
      R[1] = R[2] = y;
      R[3] = r;
      paid = g * cost(RGU) + (y - g) * cost(SCR) + r * cost(RRU);
      split(4, cost(RGD), c[1], 5, cost(RRD), std::min(dn, c[5]), R[4], R[5]);
      paid += R[4] * cost(RGD) + R[5] * cost(RRD);
    } else if (d.pr) {
      split(2, cost(NSC), c[3], 3, cost(RUF), std::min(c[6], up), R[2], R[3]);
      paid = R[2] * cost(NSC) + R[3] * cost(RUF);
    } else {
      R[5] = root(std::min(c[7], up), [&](double v) { return price(5, v) - cost(RDF); });
      paid = R[5] * cost(RDF);
    }
    if (out) std::copy(R, R + 6, out);
    if (rise > 0 && !w.req.empty()) {
      R[1] -= w.req[t][0] * rise;
      R[2] -= w.req[t][1] * rise;
    }
    double v = -paid;
    for (int k = 0; k < 6; ++k)
      if (top[k] > 0)
        v += w.pi[t][k] * R0[k] + gain(raw[k], K[k], top[k], R[k] - R0[k]) +
             (KB[k] > 0 ? gain(B[k], KB[k], VB[k], R[k] - R0[k]) : 0.0);
    return v;
  }
  // value of x more units when the price is raw - K x, limited to [0, top]
  static double gain(double raw, double K, double top, double x) {
    if (K < 1e-9) return std::min(std::max(raw, 0.0), top) * x;
    const double x0 = (raw - top) / K, x1 = raw / K;
    auto F = [&](double y) {
      if (y <= x0) return top * (y - x0);
      const double z = std::min(y, x1);
      return (z - x0) * (top - 0.5 * K * (z - x0));
    };
    return F(x) - F(0);
  }
  // the same at output p (off: power of a start-up or shut-down)
  double reserves_at(int j, int t, double p, bool on, const Prices& w, double* out = nullptr) const {
    const Dev& d = P.dev[j];
    const size_t i = P.at(j, t);
    return on ? reserve(d, w, t, i, true, d.pr ? P.pmax[i] - p : p - P.pmin[i], d.pr ? p - P.pmin[i] : P.pmax[i] - p,
                        out, d.pr ? p - w.big[t] : 0)
              : reserve(d, w, t, i, false, P.pmax[i] - p, 0, out, d.pr ? p - w.big[t] : 0);
  }
  double sell(int j, int t, double p,
              const Prices& w) const {  // value of the output p itself, relative to nothing sold at pref
    const double s = P.dev[j].pr ? 1 : -1, x = p - w.pref[t];
    double z = 0;
    if (w.mk[t]) z = w.mk[t]->area(w.X[t] + s * x) - w.mk[t]->area(w.X[t]);
    return z + s * w.lam[t] * p - 0.5 * w.kap[t] * x * x - s * P.energy(j, t, p) -
           (P.dev[j].pr ? (w.req.empty() ? w.mu[t] * std::max(p, w.low[t]) +
                                               (w.mu[t] < 0.5 * w.bigc[t] ? w.bigc[t] * std::max(0.0, p - w.big[t]) : 0)
                                         : w.mu[t] * std::max(std::min(p, w.big[t]), w.low[t]))
                        : 0);
  }
  double on_value(int j, int t, double p, const Prices& w) const {
    return sell(j, t, p, w) + reserves_at(j, t, p, true, w);
  }
  void prepare(int j, const Prices& w) {
    const Dev& d = P.dev[j];
    const double s = d.pr ? 1 : -1;
    double pt[96], y[96];
    for (int t = 0; t < T; ++t) {
      const size_t i = P.at(j, t);
      const double dt = P.dt[t];
      voff[t] = dt * (sell(j, t, 0, w) + reserves_at(j, t, 0, false, w));
      Pw& F = f[t];
      F.ok = P.uhi[i];
      if (!F.ok) continue;
      double wd = 0;
      for (int k = P.bp[i]; k < P.bp[i + 1]; ++k) wd += P.blk[k].w;
      const double lo = P.pmin[i], hi = std::max(lo, std::min(P.pmax[i], wd));
      int n = 0;
      auto put = [&](double q) {
        if (q > lo && q < hi && n < 90) pt[n++] = q;
      };
      pt[n++] = lo;
      if (hi > lo) pt[n++] = hi;
      // where the price meets the cost of this piece
      double x = 0;
      for (int k = P.bp[i]; k < P.bp[i + 1] && x < hi && n < 60; ++k) {
        const double e = x + P.blk[k].w;
        put(e);
        auto net = [&](double p) {
          return s * (w.lam[t] + (w.mk[t] ? w.mk[t]->level(w.X[t] + s * (p - w.pref[t])) : 0) - P.blk[k].c) -
                 w.kap[t] * (p - w.pref[t]) - (d.pr && p > w.low[t] ? w.mu[t] : 0);
        };
        double a = std::max(x, lo), b = std::min(e, hi);
        if (b > a + 1e-7 && net(a + 1e-9) > 0 && net(b - 1e-9) < 0) {
          for (int q = 0; q < 30 && b - a > 1e-7; ++q) {
            const double m = 0.5 * (a + b);
            (net(m) > 0 ? a : b) = m;
          }
          put(a);
        }
        x = e;
      }
      for (int k = 1; k < 5; ++k) put(lo + k * 0.2 * (hi - lo));
      put(w.pref[t]);
      if (d.pr && w.big[t] < 1e29) {
        put(w.big[t]);
        put(w.low[t]);
      }
      const double* c = d.cap;
      bool ru = false, rd = false;
      for (int k = 0; k < 4; ++k) ru |= w.pi[t][k] > 0;
      rd = w.pi[t][4] > 0 || w.pi[t][5] > 0;
      if (ru)
        for (int k : {0, 2, 4}) put(d.pr ? P.pmax[i] - c[k] : lo + c[k]);
      if (rd)
        for (int k : {1, 5}) put(d.pr ? lo + c[k] : P.pmax[i] - c[k]);
      std::sort(pt, pt + n);
      n = (int)(std::unique(pt, pt + n, [](double a, double b) { return b - a < 1e-9; }) - pt);
      for (int k = 0; k < n; ++k) y[k] = on_value(j, t, pt[k], w);
      const double q0 = d.pr || true ? w.qv[t] : 0;
      F.a = pt[0];
      F.v = dt * (y[0] - d.con + q0);
      F.n = 0;
      for (int k = 1; k < n; ++k) {
        double sl = dt * (y[k] - y[k - 1]) / (pt[k] - pt[k - 1]);
        F.s[F.n] = F.n ? std::min(sl, F.s[F.n - 1]) : sl;
        F.w[F.n++] = pt[k] - pt[k - 1];
      }
    }
  }
  // extra: price per unit of energy (energy windows); fixed: only the given status is allowed; force: cost per start on
  // top
  Path solve(int j, const Prices& w, const signed char* fixed = nullptr, double force = 0) {
    const Dev& d = P.dev[j];
    prepare(j, w);
    const double tol = Problem::TE;
    const size_t b0 = P.at(j, 0);
    auto may = [&](int t, int v) {
      return (v ? P.uhi[b0 + t] && !(ban && ban[t]) : !P.ulo[b0 + t]) && (!fixed || fixed[t] == v);
    };
    vector<double> coff(T + 1, 0.0);
    vector<int> lastbad(T + 1, -1);
    for (int t = 0; t < T; ++t) {
      coff[t + 1] = coff[t] + voff[t];
      lastbad[t + 1] = may(t, 0) ? lastbad[t] : t;
    }
    auto offok = [&](int a, int b) { return lastbad[b] < a; };  // periods [a, b) may all be off
    const double NO = -1e300;
    vector<double> A(T + 1, NO), B(T + 1, NO);
    vector<int> from(T + 1, -2), rs(T + 1, -2);  // A[s]: best before a start at s; B[e]: best with a run that ends at e
    double end = NO;
    int eend = -1;
    Pw V, W, G_, Q_;
    // power while starting before s, and while stopping from e on
    auto su = [&](int s, int t) { return P.pmin[b0 + s] - d.rsu * (P.tb[s] - P.tb[t]); };
    auto sdp = [&](int e, int t) { return (e ? P.pmin[b0 + e - 1] : d.p0) - d.rsd * (P.tb[t] - P.ta[e]); };
    vector<double> suv(T, 0.0), sdv(T + 1, 0.0);
    vector<int> suf(T, 0), sdl(T + 1, 0);
    for (int s = 0; s < T; ++s) {
      suf[s] = s;
      for (int t = s - 1; t >= 0; --t) {
        const double p = su(s, t);
        if (p <= 1e-12) break;
        suv[s] += P.dt[t] * (sell(j, t, p, w) - sell(j, t, 0, w));
        suf[s] = t;
      }
    }
    for (int e = 0; e <= T; ++e) {
      sdl[e] = e;
      if (e < T && (e || d.u0))
        for (int t = e; t < T; ++t) {
          const double p = sdp(e, t);
          if (p <= 1e-12) break;
          sdv[e] += P.dt[t] * (sell(j, t, p, w) - sell(j, t, 0, w));
          sdl[e] = t + 1;
        }
    }
    auto start_cost = [&](double dn) {
      double c = 0;
      for (auto& q : d.sus)
        if (dn <= q.second + tol) c = std::min(c, q.first);
      return d.csu + c + force;
    };
    if (!d.u0 && offok(0, T)) {
      end = coff[T];
      eend = -1;
    }
    // extend a run that starts at s through all its ends; hist: only follow the run until upto and keep its functions
    auto run_from = [&](int s, bool initial, double base, int upto, vector<Pw>* hist) {
      double up = initial ? d.up0 : 0;
      V.ok = false;
      for (int t = s; t < upto && may(t, 1); ++t) {
        const double dt = P.dt[t];
        if (!f[t].ok) break;
        W = f[t];
        if (t == s) {
          const double pb = initial ? d.p0 : (s ? std::max(0.0, su(s, s - 1)) : d.p0);
          if (initial)
            W.clip(d.p0 - dt * d.rd, d.p0 + dt * d.ru);
          else
            W.clip(W.a, pb + dt * d.rsu);
        }
        // the best output before allows all of this period: just add
        else {
          double x;
          const double y = V.best(&x);
          if (x + dt * d.ru >= f[t].end() - 1e-12 && x - dt * d.rd <= f[t].a + 1e-12)
            W.v += y;
          else {
            G_ = V;
            G_.widen(dt * d.rd, dt * d.ru);
            plus(G_, f[t], W);
          }
        }
        if (!W.ok) break;
        V = W;
        if (hist) {
          hist->push_back(V);
          continue;
        }
        up += dt;
        const int e = t + 1;
        if (e == T) {
          const double z = base + V.best();
          if (z > end) {
            end = z;
            eend = T;
            rs[T] = initial ? -1 : s;
          }
        } else if (up >= d.upmin - tol && may(e, 0)) {
          Pw& Q = Q_;
          Q = V;
          Q.clip(Q.a, std::max(0.0, sdp(e, e)) + P.dt[e] * d.rsd);
          if (Q.ok) {
            const double z = base + Q.best() - d.csd + sdv[e];
            if (z > B[e]) {
              B[e] = z;
              rs[e] = initial ? -1 : s;
            }
          }
        }
      }
    };
    if (d.u0) {
      run_from(0, true, 0.0, T, nullptr);
      if (may(0, 0) && d.up0 >= d.upmin - tol && T > 0) {
        B[0] = -d.csd + sdv[0];
        rs[0] = -3;
      }
    }
    for (int s = 0; s < T; ++s) {
      if (B[s] > NO && offok(s, T) && B[s] + coff[T] - coff[s] > end) {
        end = B[s] + coff[T] - coff[s];
        eend = s;
      }
      if (!may(s, 1)) continue;
      double best = NO;
      int bf = -2;
      const bool ramp0 = suf[s] > 0 || s == 0 || su(s, 0) <= d.p0 + P.dt[0] * d.rsu + 1e-12;
      if (!d.u0 && offok(0, s) && d.dn0 + P.ta[s] >= d.dnmin - tol && ramp0) {
        best = coff[s] - start_cost(d.dn0 + P.ta[s]);
        bf = -1;
      }
      for (int e = 0; e < s; ++e)
        if (B[e] > NO && offok(e, s) && P.ta[s] - P.ta[e] >= d.dnmin - tol && sdl[e] <= s && suf[s] >= e) {
          const double z = B[e] + coff[s] - coff[e] - start_cost(P.ta[s] - P.ta[e]);
          if (z > best) {
            best = z;
            bf = e;
          }
        }
      if (bf == -2) continue;
      A[s] = best + suv[s];
      from[s] = bf;
      run_from(s, false, A[s], T, nullptr);
    }
    Path r;
    if (end <= NO) return r;
    r.ok = true;
    r.value = end;
    r.u.assign(T, 0);
    r.p.assign(T, 0.0);
    // read the schedule back from the end
    auto back = [&](int e) {  // the run that ends at e; returns its start
      const int s = rs[e] == -1 ? 0 : rs[e];
      vector<Pw> h;
      h.reserve(e - s);
      run_from(s, rs[e] == -1, 0.0, e, &h);
      double hi = 1e300, lo = -1e300;
      for (int t = e - 1; t >= s; --t) {
        Pw& G = h[t - s];
        if (t == e - 1 && e < T)
          G.clip(G.a, std::max(0.0, sdp(e, e)) + P.dt[e] * d.rsd);
        else if (t < e - 1)
          G.clip(lo, hi);
        double x;
        G.best(&x);
        r.u[t] = 1;
        r.p[t] = x;
        lo = x - P.dt[t] * d.ru;
        hi = x + P.dt[t] * d.rd;
      }
      return s;
    };
    int e = eend;
    while (e >= 0) {
      if (e < T)
        for (int t = e; t < sdl[e]; ++t) r.p[t] += sdp(e, t);
      if (rs[e] == -3) break;
      const int s = back(e);
      if (rs[e] == -1) break;
      for (int t = suf[s]; t < s; ++t) r.p[t] += su(s, t);
      e = from[s];
      if (e < 0) break;
    }
    return r;
  }
  // gain of the output path b over a in the periods with status 1
  double better(int j, const Prices& w, const signed char* u, const double* b, const double* a) const {
    double s = 0;
    for (int t = 0; t < T; ++t)
      if (u[t]) s += P.dt[t] * (on_value(j, t, b[t], w) - on_value(j, t, a[t], w));
    return s;
  }
  // starts within the windows of the device
  bool windows_ok(int j, const signed char* u) const {
    const Dev& d = P.dev[j];
    for (auto& w : d.starts) {
      int n = 0;
      for (int t = 0; t < T; ++t)
        if (w.a - Problem::TE <= P.ta[t] && P.ta[t] < w.b - Problem::TE) n += u[t] && !(t ? u[t - 1] : d.u0);
      if (n > w.lim) return false;
    }
    return true;
  }
  double overrun(int j, const double* p) const {
    double v = 0;
    const Dev& d = P.dev[j];
    for (auto& w : d.emax) {
      double e = -w.lim;
      for (int t = 0; t < T; ++t) {
        const double m = 0.5 * (P.ta[t] + P.tb[t]);
        if (w.a + Problem::TE < m && m <= w.b + Problem::TE) e += P.dt[t] * p[t];
      }
      v = std::max(v, e);
    }
    return v;
  }
  bool within(const Window& w, int t) const {
    const double m = 0.5 * (P.ta[t] + P.tb[t]);
    return w.a + Problem::TE < m && m <= w.b + Problem::TE;
  }
  // best schedule that respects the start limits and the energy limits
  Path plan(int j, const Prices& w, const signed char* fixed = nullptr) {
    const Dev& d = P.dev[j];
    double force = 0;
    Path r;
    for (int it = 0; it < 12; ++it) {
      r = energy(j, w, fixed, force);
      if (!r.ok || fixed || windows_ok(j, r.u.data())) break;
      force = force == 0 ? std::max(1.0, 0.1 * d.csu + 100) : force * 4;
      if (it == 11) r.ok = false;
    }
    if (force > 0 && r.ok) {
      int n = 0;
      for (int t = 0; t < T; ++t) n += r.u[t] && !(t ? r.u[t - 1] : d.u0);
      r.value += n * force;
    }
    return r;
  }
  Path energy(int j, const Prices& w, const signed char* fixed, double force) {
    Path r = solve(j, w, fixed, force);
    if (!r.ok || P.dev[j].emax.empty() || overrun(j, r.p.data()) <= 1e-9) return r;
    const Window& W0 = P.dev[j].emax[0];
    double lo = 0, hi = 0;
    for (int t = 0; t < T; ++t) hi = std::max(hi, 2 * std::fabs(w.lam[t]) + 100);
    Prices q = w;
    Path b;
    double lb = hi;
    for (int it = 0; it < 30; ++it) {
      const double m = it == 0 ? hi : 0.5 * (lo + hi);
      for (int t = 0; t < T; ++t)
        if (within(W0, t)) q.lam[t] = w.lam[t] - m;
      Path c = solve(j, q, fixed, force);
      if (!c.ok) return r;
      if (overrun(j, c.p.data()) <= 1e-9) {
        b = c;
        lb = m;
        hi = m;
      } else {
        if (it == 0) return c;
        lo = m;
      }
      if (hi - lo < 1e-4 * hi) break;
    }
    for (int t = 0; t < T; ++t)
      if (within(W0, t)) b.value += P.dt[t] * lb * b.p[t];
    b.ok = true;
    return b;
  }
};
}  // namespace uc
