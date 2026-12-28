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

// GO Competition Challenge 3 (arXiv 2411.12033): problem reader, solution, solution writer.
// Everything is per unit; costs are per hour as in the file, durations in hours. Device data is stored as
// [device * T + t].
#pragma once
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <omp.h>

namespace uc {
using std::string_view;
using std::vector;

// ------------------------------------------------------------------- JSON --
// Values are found by skipping over their siblings; nothing is stored. Good enough because every record is visited
// once.
struct Js {
  const char *p = nullptr, *e = nullptr;  // the text of this value
  explicit operator bool() const { return p != nullptr; }
  static const char* ws(const char* p) {
    while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r' || *p == ',' || *p == ':') ++p;
    return p;
  }
  static const char* str(const char* p) {
    for (++p; *p != '"'; ++p)
      if (*p == '\\') ++p;
    return p + 1;
  }
  static const char* skip(const char* p) {
    if (*p == '"') return str(p);
    if (*p != '{' && *p != '[') {
      while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
      return p;
    }
    int d = 0;
    for (;;) {
      const char c = *p;
      if (c == '"') {
        p = str(p);
        continue;
      }
      if (c == '{' || c == '[')
        ++d;
      else if (c == '}' || c == ']') {
        if (--d == 0) return p + 1;
      } else if (!c)
        throw std::runtime_error("JSON ends early");
      ++p;
    }
  }
  template <class F>
  void each(F f) const {  // elements of an array
    if (!p || *p != '[') return;
    for (const char* q = ws(p + 1); *q != ']'; q = ws(q)) {
      const char* z = skip(q);
      f(Js{q, z});
      q = z;
    }
  }
  template <class F>
  void fields(F f) const {  // members of an object
    if (!p || *p != '{') return;
    for (const char* q = ws(p + 1); *q != '}'; q = ws(q)) {
      const char* k = str(q);
      const string_view n(q + 1, k - q - 2);
      q = ws(k);
      const char* z = skip(q);
      f(n, Js{q, z});
      q = z;
    }
  }
  Js operator[](string_view k) const {
    Js r;
    fields([&](string_view n, Js v) {
      if (n == k) r = v;
    });
    return r;
  }
  string_view text() const { return p && *p == '"' ? string_view(p + 1, e - p - 2) : string_view(p, e - p); }
  static double number(const char*& p) {  // up to 19 digits through 80-bit arithmetic
    static const long double T[28] = {1e0L,  1e1L,  1e2L,  1e3L,  1e4L,  1e5L,  1e6L,  1e7L,  1e8L,  1e9L,
                                      1e10L, 1e11L, 1e12L, 1e13L, 1e14L, 1e15L, 1e16L, 1e17L, 1e18L, 1e19L,
                                      1e20L, 1e21L, 1e22L, 1e23L, 1e24L, 1e25L, 1e26L, 1e27L};
    const char* s = p;
    const bool neg = *p == '-';
    if (neg) ++p;
    uint64_t m = 0;
    int nd = 0, x = 0;
    for (; *p >= '0' && *p <= '9'; ++p) {
      if (nd < 19) {
        m = m * 10 + (*p - '0');
        nd += m > 0;
      } else
        ++x;
    }
    if (*p == '.')
      for (++p; *p >= '0' && *p <= '9'; ++p)
        if (nd < 19) {
          m = m * 10 + (*p - '0');
          nd += m > 0;
          --x;
        }
    if (*p == 'e' || *p == 'E') {
      ++p;
      const bool en = *p == '-';
      if (*p == '-' || *p == '+') ++p;
      int q = 0;
      while (*p >= '0' && *p <= '9') q = q * 10 + (*p++ - '0');
      x += en ? -q : q;
    }
    if (x < -27 || x > 27) {
      char* z;
      const double v = std::strtod(s, &z);
      p = z;
      return v;
    }
    const long double v = x < 0 ? (long double)m / T[-x] : (long double)m * T[x];
    return neg ? -(double)v : (double)v;
  }
  double num(double dflt = 0) const {
    if (!p || *p == 'n') return dflt;
    if (*p == 't') return 1;
    if (*p == 'f') return 0;
    const char* q = p;
    return number(q);
  }
  vector<double> nums() const {
    vector<double> r;
    if (!p) return r;
    for (const char* q = ws(p + 1); *q != ']'; q = ws(q)) r.push_back(number(q));
    return r;
  }
};

// ---------------------------------------------------------------- problem --
struct Window {
  double a, b, lim;
};  // over [a, b): largest number of starts, or most / least energy
struct Dev {
  std::string uid;
  bool pr;
  int bus;
  double con, csu, csd, ru, rd, rsu, rsd, upmin, dnmin, p0, q0, up0, dn0;
  int u0;
  double cap[8];                                       // rgu rgd scr nsc rru_on rrd_on rru_off rrd_off: largest amounts
  bool cone_hi = false, cone_lo = false, lin = false;  // q + qru <= q0h + bh p; q - qrd >= q0l + bl p; q = q0h + bh p
  double q0h = 0, bh = 0, q0l = 0, bl = 0;
  vector<Window> starts, emax, emin;
  vector<std::pair<double, double>> sus;  // start-up states: (cost, longest downtime)
};
struct Branch {
  std::string uid;
  int f, t;
  bool xf;
  double g, b, gf, bf, gt, bt, S, Sc, con, coff, tm0, ta0, tmlo, tmhi, talo, tahi;
  int on0;
};  // bf, bt include half the charging
struct Shunt {
  std::string uid;
  int bus;
  double g, b;
  int lo, hi, s0;
};
struct Dc {
  std::string uid;
  int f, t;
  double P, qfl, qfh, qtl, qth, p0, qf0, qt0;
};
struct Zone {
  std::string uid;
  double s[4], c[6];
  vector<double> req[2];
  vector<int> dev;
};  // active: s = rgu rgd scr nsc shares; c = rgu rgd scr nsc rru rrd; req = rru, rrd
struct QZone {
  std::string uid;
  double c[2];
  vector<double> req[2];
  vector<int> dev;
};  // reactive: up, down
struct Bus {
  std::string uid;
  double lo, hi, v0, th0;
  vector<int> pz, qz;
};
struct Ctg {
  std::string uid;
  int br = -1, dc = -1;
};
enum {
  RGU,
  RGD,
  SCR,
  NSC,
  RRU,
  RRD,
  RUF,
  RDF,
  QRU,
  QRD,
  NRES
};  // reserve products by device (RUF, RDF: ramping, offline)
struct Block {
  double c, w;
};

struct Problem {
  int T = 0;
  double cp, cq, cs, ce;
  vector<double> dt, ta, tb;  // durations, start and end times
  vector<Bus> bus;
  vector<Branch> br;
  int nac = 0;
  vector<Shunt> sh;
  vector<Dc> dc;
  vector<Dev> dev;
  vector<Zone> pz;
  vector<QZone> qz;
  vector<Ctg> ctg;
  vector<double> pmin, pmax, qmin, qmax, rc[NRES];
  vector<signed char> ulo, uhi;
  vector<int> bp;
  vector<Block>
      blk;  // blocks of (j, t): blk[bp[j T + t] .. bp[j T + t + 1]), cheapest first (consumers: dearest first)
  static constexpr double TE = 1e-6;  // tolerance of time comparisons
  size_t at(int j, int t) const { return (size_t)j * T + t; }
  double energy(int j, int t, double p) const {  // cost of a producer, value of a consumer, per hour
    double z = 0;
    for (int k = bp[at(j, t)]; k < bp[at(j, t) + 1]; ++k) {
      const double x = std::min(p, blk[k].w);
      z += blk[k].c * x;
      p -= x;
      if (p <= 0) break;
    }
    return z;
  }
  void read(const char* fn);
};

inline std::string slurp(const char* fn) {
  FILE* f = std::fopen(fn, "rb");
  if (!f) throw std::runtime_error(std::string("cannot open ") + fn);
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::rewind(f);
  std::string s((size_t)n, 0);
  if (std::fread(&s[0], 1, (size_t)n, f) != (size_t)n) {
    std::fclose(f);
    throw std::runtime_error("cannot read the file");
  }
  std::fclose(f);
  return s;
}

inline void Problem::read(const char* fn) {
  const std::string text = slurp(fn);
  const Js root{Js::ws(text.c_str()), text.c_str() + text.size()};
  Js net, tsi, rel, gen, tsd, tpz, tqz;
  root.fields([&](string_view k, Js v) {
    if (k == "network") net = v;
    if (k == "time_series_input") tsi = v;
    if (k == "reliability") rel = v;
  });
  tsi.fields([&](string_view k, Js v) {
    if (k == "general") gen = v;
    if (k == "simple_dispatchable_device") tsd = v;
    if (k == "active_zonal_reserve") tpz = v;
    if (k == "reactive_zonal_reserve") tqz = v;
  });
  dt = gen["interval_duration"].nums();
  T = (int)dt.size();
  double a = 0;
  for (double d : dt) {
    ta.push_back(a);
    a += d;
    tb.push_back(a);
  }
  std::unordered_map<string_view, int> ib, id, iz, iq;
  std::unordered_map<string_view, int> il, idc;
  std::unordered_map<string_view, Js> S;
  net.fields([&](string_view k, Js v) { S[k] = v; });
  auto rec = [](Js r) {
    std::unordered_map<string_view, Js> m;
    r.fields([&](string_view k, Js v) { m[k] = v; });
    return m;
  };
  {
    auto m = rec(S["violation_cost"]);
    cp = m["p_bus_vio_cost"].num();
    cq = m["q_bus_vio_cost"].num();
    cs = m["s_vio_cost"].num();
    ce = m["e_vio_cost"].num();
  }
  S["active_zonal_reserve"].each([&](Js r) {
    auto m = rec(r);
    Zone z;
    z.uid = m["uid"].text();
    iz[m["uid"].text()] = (int)pz.size();
    const char* s[4] = {"REG_UP", "REG_DOWN", "SYN", "NSYN"};
    for (int k = 0; k < 4; ++k) z.s[k] = m[s[k]].num();
    const char* c[6] = {"REG_UP_vio_cost", "REG_DOWN_vio_cost",           "SYN_vio_cost",
                        "NSYN_vio_cost",   "RAMPING_RESERVE_UP_vio_cost", "RAMPING_RESERVE_DOWN_vio_cost"};
    for (int k = 0; k < 6; ++k) z.c[k] = m[c[k]].num();
    pz.push_back(z);
  });
  S["reactive_zonal_reserve"].each([&](Js r) {
    auto m = rec(r);
    QZone z;
    z.uid = m["uid"].text();
    iq[m["uid"].text()] = (int)qz.size();
    z.c[0] = m["REACT_UP_vio_cost"].num();
    z.c[1] = m["REACT_DOWN_vio_cost"].num();
    qz.push_back(z);
  });
  tpz.each([&](Js r) {
    auto m = rec(r);
    auto& z = pz[iz.at(m["uid"].text())];
    z.req[0] = m["RAMPING_RESERVE_UP"].nums();
    z.req[1] = m["RAMPING_RESERVE_DOWN"].nums();
  });
  tqz.each([&](Js r) {
    auto m = rec(r);
    auto& z = qz[iq.at(m["uid"].text())];
    z.req[0] = m["REACT_UP"].nums();
    z.req[1] = m["REACT_DOWN"].nums();
  });
  S["bus"].each([&](Js r) {
    auto m = rec(r);
    Bus b;
    b.uid = m["uid"].text();
    ib[m["uid"].text()] = (int)bus.size();
    b.lo = m["vm_lb"].num();
    b.hi = m["vm_ub"].num();
    auto i = rec(m["initial_status"]);
    b.v0 = i["vm"].num(1);
    b.th0 = i["va"].num();
    m["active_reserve_uids"].each([&](Js x) { b.pz.push_back(iz.at(x.text())); });
    m["reactive_reserve_uids"].each([&](Js x) { b.qz.push_back(iq.at(x.text())); });
    bus.push_back(b);
  });
  S["shunt"].each([&](Js r) {
    auto m = rec(r);
    Shunt s;
    s.uid = m["uid"].text();
    s.bus = ib.at(m["bus"].text());
    s.g = m["gs"].num();
    s.b = m["bs"].num();
    s.lo = (int)m["step_lb"].num();
    s.hi = (int)m["step_ub"].num();
    s.s0 = (int)rec(m["initial_status"])["step"].num();
    sh.push_back(s);
  });
  for (int x = 0; x < 2; ++x) {
    S[x ? "two_winding_transformer" : "ac_line"].each([&](Js r) {
      auto m = rec(r);
      Branch b;
      b.uid = m["uid"].text();
      il[m["uid"].text()] = (int)br.size();
      b.xf = x;
      b.f = ib.at(m["fr_bus"].text());
      b.t = ib.at(m["to_bus"].text());
      const double R = m["r"].num(), X = m["x"].num(), D = R * R + X * X, ch = m["b"].num();
      b.g = R / D;
      b.b = -X / D;
      b.gf = b.gt = 0;
      b.bf = b.bt = ch / 2;
      if (m["additional_shunt"].num() != 0) {
        b.gf += m["g_fr"].num();
        b.bf += m["b_fr"].num();
        b.gt += m["g_to"].num();
        b.bt += m["b_to"].num();
      }
      b.S = m["mva_ub_nom"].num();
      b.Sc = m["mva_ub_em"].num(b.S);
      b.con = m["connection_cost"].num();
      b.coff = m["disconnection_cost"].num();
      auto i = rec(m["initial_status"]);
      b.on0 = (int)i["on_status"].num();
      b.tm0 = x ? i["tm"].num(1) : 1;
      b.ta0 = x ? i["ta"].num() : 0;
      b.tmlo = b.tmhi = b.tm0;
      b.talo = b.tahi = b.ta0;
      if (x) {
        const double tl = m["tm_lb"].num(), th = m["tm_ub"].num(), al = m["ta_lb"].num(), ah = m["ta_ub"].num();
        if (tl < th) {
          b.tmlo = tl;
          b.tmhi = th;
        }
        if (al < ah) {
          b.talo = al;
          b.tahi = ah;
        }
      }
      br.push_back(b);
    });
    if (!x) nac = (int)br.size();
  }
  S["dc_line"].each([&](Js r) {
    auto m = rec(r);
    Dc d;
    d.uid = m["uid"].text();
    idc[m["uid"].text()] = (int)dc.size();
    d.f = ib.at(m["fr_bus"].text());
    d.t = ib.at(m["to_bus"].text());
    d.P = m["pdc_ub"].num();
    d.qfl = m["qdc_fr_lb"].num();
    d.qfh = m["qdc_fr_ub"].num();
    d.qtl = m["qdc_to_lb"].num();
    d.qth = m["qdc_to_ub"].num();
    auto i = rec(m["initial_status"]);
    d.p0 = i["pdc_fr"].num();
    d.qf0 = i["qdc_fr"].num();
    d.qt0 = i["qdc_to"].num();
    dc.push_back(d);
  });
  auto wins = [](Js r) {
    vector<Window> w;
    r.each([&](Js x) {
      auto v = x.nums();
      w.push_back({v[0], v[1], v[2]});
    });
    return w;
  };
  S["simple_dispatchable_device"].each([&](Js r) {
    auto m = rec(r);
    Dev d;
    d.uid = m["uid"].text();
    id[m["uid"].text()] = (int)dev.size();
    d.pr = m["device_type"].text() == "producer";
    d.bus = ib.at(m["bus"].text());
    d.con = m["on_cost"].num();
    d.csu = m["startup_cost"].num();
    d.csd = m["shutdown_cost"].num();
    d.ru = m["p_ramp_up_ub"].num();
    d.rd = m["p_ramp_down_ub"].num();
    d.rsu = m["p_startup_ramp_ub"].num();
    d.rsd = m["p_shutdown_ramp_ub"].num();
    d.upmin = m["in_service_time_lb"].num();
    d.dnmin = m["down_time_lb"].num();
    auto i = rec(m["initial_status"]);
    d.p0 = i["p"].num();
    d.q0 = i["q"].num();
    d.u0 = (int)i["on_status"].num();
    d.up0 = i["accu_up_time"].num();
    d.dn0 = i["accu_down_time"].num();
    const char* c[8] = {"p_reg_res_up_ub",
                        "p_reg_res_down_ub",
                        "p_syn_res_ub",
                        "p_nsyn_res_ub",
                        "p_ramp_res_up_online_ub",
                        "p_ramp_res_down_online_ub",
                        "p_ramp_res_up_offline_ub",
                        "p_ramp_res_down_offline_ub"};
    for (int k = 0; k < 8; ++k) d.cap[k] = m[c[k]].num();
    if (m["q_linear_cap"].num() != 0) {
      d.lin = true;
      d.q0h = d.q0l = m["q_0"].num();
      d.bh = d.bl = m["beta"].num();
    }
    if (m["q_bound_cap"].num() != 0) {
      d.cone_hi = d.cone_lo = true;
      d.q0h = m["q_0_ub"].num();
      d.bh = m["beta_ub"].num();
      d.q0l = m["q_0_lb"].num();
      d.bl = m["beta_lb"].num();
    }
    d.starts = wins(m["startups_ub"]);
    d.emax = wins(m["energy_req_ub"]);
    d.emin = wins(m["energy_req_lb"]);
    m["startup_states"].each([&](Js x) {
      auto v = x.nums();
      d.sus.push_back({v[0], v[1]});
    });
    dev.push_back(d);
  });
  const int nd = (int)dev.size();
  const size_t N = (size_t)nd * T;
  for (auto* v : {&pmin, &pmax, &qmin, &qmax}) v->assign(N, 0.0);
  for (auto& v : rc) v.assign(N, 0.0);
  ulo.assign(N, 0);
  uhi.assign(N, 1);
  vector<Js> R;
  tsd.each([&](Js r) { R.push_back(r); });
  vector<vector<Block>> bl(nd);
  vector<vector<int>> bn(nd);
#pragma omp parallel for schedule(dynamic, 16)
  for (int q = 0; q < (int)R.size(); ++q) {
    int j = -1;
    R[q].fields([&](string_view k, Js v) {
      if (k == "uid") j = id.at(v.text());
    });
    const char* c[NRES] = {"p_reg_res_up_cost",
                           "p_reg_res_down_cost",
                           "p_syn_res_cost",
                           "p_nsyn_res_cost",
                           "p_ramp_res_up_online_cost",
                           "p_ramp_res_down_online_cost",
                           "p_ramp_res_up_offline_cost",
                           "p_ramp_res_down_offline_cost",
                           "q_res_up_cost",
                           "q_res_down_cost"};
    R[q].fields([&](string_view k, Js v) {
      auto put = [&](auto& dst) {
        const auto x = v.nums();
        for (int t = 0; t < T; ++t) dst[at(j, t)] = (typename std::decay_t<decltype(dst)>::value_type)x[t];
      };
      if (k == "p_lb")
        put(pmin);
      else if (k == "p_ub")
        put(pmax);
      else if (k == "q_lb")
        put(qmin);
      else if (k == "q_ub")
        put(qmax);
      else if (k == "on_status_lb")
        put(ulo);
      else if (k == "on_status_ub")
        put(uhi);
      else if (k == "cost")
        v.each([&](Js x) {
          const size_t b = bl[j].size();
          x.each([&](Js y) {
            auto z = y.nums();
            if (z[1] > 0) bl[j].push_back({z[0], z[1]});
          });
          std::stable_sort(bl[j].begin() + b, bl[j].end(),
                           [&](const Block& p, const Block& r) { return dev[j].pr ? p.c < r.c : p.c > r.c; });
          bn[j].push_back((int)(bl[j].size() - b));
        });
      else
        for (int r = 0; r < NRES; ++r)
          if (k == c[r]) put(rc[r]);
    });
  }
  bp.assign(N + 1, 0);
  for (int j = 0; j < nd; ++j)
    for (int t = 0; t < T; ++t) bp[at(j, t) + 1] = bp[at(j, t)] + bn[j][t];
  blk.resize(bp[N]);
  for (int j = 0; j < nd; ++j) std::copy(bl[j].begin(), bl[j].end(), blk.begin() + bp[at(j, 0)]);
  for (int j = 0; j < nd; ++j) {
    for (int z : bus[dev[j].bus].pz) pz[z].dev.push_back(j);
    for (int z : bus[dev[j].bus].qz) qz[z].dev.push_back(j);
  }
  rel["contingency"].each([&](Js r) {
    auto m = rec(r);
    Ctg c;
    c.uid = m["uid"].text();
    m["components"].each([&](Js x) {
      auto i = il.find(x.text());
      if (i != il.end())
        c.br = i->second;
      else
        c.dc = idc.at(x.text());
    });
    ctg.push_back(c);
  });
}

// --------------------------------------------------------------- solution --
struct Solution {
  int T = 0;
  vector<double> v, th, tm, ta, pdc, qdf, qdt, pon, q, r[NRES];
  vector<int> step;
  vector<signed char> u, on;
  void init(const Problem& P) {
    T = P.T;
    const size_t nd = P.dev.size() * T;
    auto fill = [&](vector<double>& x, size_t n, auto f) {
      x.resize(n * T);
      for (size_t i = 0; i < n; ++i)
        for (int t = 0; t < T; ++t) x[i * T + t] = f(i);
    };
    fill(v, P.bus.size(), [&](size_t i) { return std::min(std::max(P.bus[i].v0, P.bus[i].lo), P.bus[i].hi); });
    fill(th, P.bus.size(), [&](size_t i) { return P.bus[i].th0; });
    fill(tm, P.br.size(), [&](size_t i) { return P.br[i].tm0; });
    fill(ta, P.br.size(), [&](size_t i) { return P.br[i].ta0; });
    fill(pdc, P.dc.size(), [&](size_t) { return 0.0; });
    qdf = qdt = pdc;
    pon.assign(nd, 0.0);
    q = pon;
    for (auto& x : r) x = pon;
    u.assign(nd, 0);
    on.resize(P.br.size() * T);
    step.resize(P.sh.size() * T);
    for (size_t k = 0; k < P.br.size(); ++k)
      for (int t = 0; t < T; ++t) on[k * T + t] = (signed char)P.br[k].on0;
    for (size_t k = 0; k < P.sh.size(); ++k)
      for (int t = 0; t < T; ++t) step[k * T + t] = P.sh[k].s0;
  }
  bool write(const Problem& P, const char* fn) const;
  void read(const Problem& P, const char* fn);
};
static const char* const RNAME[NRES] = {"p_reg_res_up",
                                        "p_reg_res_down",
                                        "p_syn_res",
                                        "p_nsyn_res",
                                        "p_ramp_res_up_online",
                                        "p_ramp_res_down_online",
                                        "p_ramp_res_up_offline",
                                        "p_ramp_res_down_offline",
                                        "q_res_up",
                                        "q_res_down"};

inline bool Solution::write(const Problem& P, const char* fn) const {
  auto arr = [&](std::string& s, const char* k, const auto* x) {
    s += ",\"";
    s += k;
    s += "\":[";
    char b[32];
    for (int t = 0; t < T; ++t) {
      if (t) s += ',';
      if constexpr (std::is_same_v<std::decay_t<decltype(*x)>, double>) {
        if (x[t] == 0) {
          s += "0.0";
          continue;
        }
        s.append(b, std::to_chars(b, b + 32, x[t]).ptr);
      } else
        s.append(b, std::to_chars(b, b + 32, (int)x[t]).ptr);
    }
    s += ']';
  };
  auto list = [&](const char* k, size_t n, auto uid, auto body) {
    vector<std::string> part((n + 255) / 256);
#pragma omp parallel for schedule(dynamic)
    for (size_t c = 0; c < part.size(); ++c)
      for (size_t i = c * 256; i < std::min(n, c * 256 + 256); ++i) {
        auto& s = part[c];
        if (i) s += ",\n";
        s += "{\"uid\":\"";
        s += uid(i);
        s += '"';
        body(s, i);
        s += '}';
      }
    std::string h = std::string("\"") + k + "\":[";
    part.insert(part.begin(), h);
    part.push_back("]");
    return part;
  };
  const std::string tmp = std::string(fn) + ".part";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  bool ok = true;
  auto put = [&](const std::string& s) { ok = ok && std::fwrite(s.data(), 1, s.size(), f) == s.size(); };
  auto out = [&](const vector<std::string>& v_) {
    for (auto& s : v_) put(s);
  };
  const size_t nl = P.nac, nb = P.br.size(), T_ = T;
  put("{\"time_series_output\":{\n");
  out(list(
      "bus", P.bus.size(), [&](size_t i) { return P.bus[i].uid; },
      [&](std::string& s, size_t i) {
        arr(s, "va", &th[i * T_]);
        arr(s, "vm", &v[i * T_]);
      }));
  put(",\n");
  out(list(
      "shunt", P.sh.size(), [&](size_t i) { return P.sh[i].uid; },
      [&](std::string& s, size_t i) { arr(s, "step", &step[i * T_]); }));
  put(",\n");
  out(list(
      "simple_dispatchable_device", P.dev.size(), [&](size_t i) { return P.dev[i].uid; },
      [&](std::string& s, size_t i) {
        arr(s, "on_status", &u[i * T_]);
        arr(s, "p_on", &pon[i * T_]);
        arr(s, "q", &q[i * T_]);
        for (int k = 0; k < NRES; ++k) arr(s, RNAME[k], &r[k][i * T_]);
      }));
  put(",\n");
  out(list(
      "ac_line", nl, [&](size_t i) { return P.br[i].uid; },
      [&](std::string& s, size_t i) { arr(s, "on_status", &on[i * T_]); }));
  put(",\n");
  out(list(
      "two_winding_transformer", nb - nl, [&](size_t i) { return P.br[nl + i].uid; },
      [&](std::string& s, size_t i) {
        i += nl;
        arr(s, "on_status", &on[i * T_]);
        arr(s, "tm", &tm[i * T_]);
        arr(s, "ta", &ta[i * T_]);
      }));
  put(",\n");
  out(list(
      "dc_line", P.dc.size(), [&](size_t i) { return P.dc[i].uid; },
      [&](std::string& s, size_t i) {
        arr(s, "pdc_fr", &pdc[i * T_]);
        arr(s, "qdc_fr", &qdf[i * T_]);
        arr(s, "qdc_to", &qdt[i * T_]);
      }));
  put("\n}}\n");
  ok = (std::fclose(f) == 0) && ok;
  return ok && std::rename(tmp.c_str(), fn) == 0;
}
inline void Solution::read(const Problem& P, const char* fn) {
  init(P);
  const std::string text = slurp(fn);
  const Js o = Js{Js::ws(text.c_str()), text.c_str() + text.size()}["time_series_output"];
  auto list = [&](const char* k, size_t n, size_t off, auto uid, auto put) {
    std::unordered_map<std::string, size_t> ix;
    for (size_t i = 0; i < n; ++i) ix[uid(i + off)] = i + off;
    o[k].each([&](Js r_) {
      size_t i = 0;
      r_.fields([&](string_view q_, Js v_) {
        if (q_ == "uid") i = ix.at(std::string(v_.text()));
      });
      r_.fields([&](string_view q_, Js v_) {
        if (q_ != "uid") put(i, q_, v_.nums());
      });
    });
  };
  auto cp_ = [&](auto& d, size_t i, const vector<double>& x) {
    for (int t = 0; t < T; ++t) d[i * T + t] = (typename std::decay_t<decltype(d)>::value_type)x[t];
  };
  list(
      "bus", P.bus.size(), 0, [&](size_t i) { return P.bus[i].uid; },
      [&](size_t i, string_view k, const vector<double>& x) { cp_(k == "va" ? th : v, i, x); });
  list(
      "shunt", P.sh.size(), 0, [&](size_t i) { return P.sh[i].uid; },
      [&](size_t i, string_view, const vector<double>& x) { cp_(step, i, x); });
  auto branch = [&](size_t i, string_view k, const vector<double>& x) {
    if (k == "on_status")
      cp_(on, i, x);
    else
      cp_(k == "tm" ? tm : ta, i, x);
  };
  list("ac_line", P.nac, 0, [&](size_t i) { return P.br[i].uid; }, branch);
  list("two_winding_transformer", P.br.size() - P.nac, P.nac, [&](size_t i) { return P.br[i].uid; }, branch);
  list(
      "dc_line", P.dc.size(), 0, [&](size_t i) { return P.dc[i].uid; },
      [&](size_t i, string_view k, const vector<double>& x) {
        cp_(k == "pdc_fr" ? pdc : k == "qdc_fr" ? qdf : qdt, i, x);
      });
  list(
      "simple_dispatchable_device", P.dev.size(), 0, [&](size_t i) { return P.dev[i].uid; },
      [&](size_t i, string_view k, const vector<double>& x) {
        if (k == "on_status")
          cp_(u, i, x);
        else if (k == "p_on")
          cp_(pon, i, x);
        else if (k == "q")
          cp_(q, i, x);
        else
          for (int z = 0; z < NRES; ++z)
            if (k == RNAME[z]) cp_(r[z], i, x);
      });
}
}  // namespace uc
