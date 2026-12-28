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

// GO Competition Challenge 1 data (PSS/E raw, rop, inl, con), in per unit, and the exact score.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace go {
using std::string;
using std::vector;

struct Gen {
  int num = 0, bus = -1;
  string id;
  bool on = false;
  double pl = 0, ph = 0, ql = 0, qh = 0, p0 = 0, q0 = 0, alpha = 0;
  // limits after an outage, if they differ
  double cl = 1, ch = 0;
  double lo() const { return cl > ch ? pl : cl; }
  double hi() const { return cl > ch ? ph : ch; }
  bool quad = false;
  double q2 = 0, q1 = 0, qc = 0;  // exact cost in p.u. if quadratic; cx, cy then only approximate it
  vector<double> cx, cy;          // cost points: p.u., USD/h
};
// P_f = A0 vi^2 + (C0 cos + S0 sin) vi vj, then Q_f, P_t, Q_t; the angle is th_i - th_j
struct Branch {
  int i = -1, j = -1, ni = 0, nj = 0;
  string ckt;
  bool line = true, on = false;
  double A[4], C[4], S[4], ra = 0, rc = 0;
};
struct Ctg {
  string label;
  int gen = -1, br = -1;
  vector<int> dead;
};  // dead: buses without load that the outage cuts off

struct Net {
  double base = 100;
  vector<int> num, area;
  vector<double> vlo, vhi, vklo, vkhi, v0, th0, b0, pd, qd, gs, bs, blo, bhi;
  vector<Gen> gen;
  vector<Branch> br;
  vector<Ctg> ctg;
  int nb = 0;
};

inline string clean(string s) {
  string o;
  for (char c : s)
    if (c != '\'' && c != '"') o += c;
  size_t a = o.find_first_not_of(" \t\r"), b = o.find_last_not_of(" \t\r");
  return a == string::npos ? "" : o.substr(a, b - a + 1);
}
struct Lines {
  string buf;
  vector<char*> ln;
  bool read(const string& fn) {
    FILE* f = std::fopen(fn.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::rewind(f);
    buf.resize(n + 1);
    const size_t m = std::fread(&buf[0], 1, n, f);
    std::fclose(f);
    buf[m] = 0;
    for (char* p = &buf[0]; *p;) {
      ln.push_back(p);
      char* q = std::strchr(p, '\n');
      if (!q) break;
      *q = 0;
      if (q > p && q[-1] == '\r') q[-1] = 0;
      p = q + 1;
    }
    return true;
  }
};
// fields of one record; quotes protect commas
struct Rec {
  vector<string> f;
  explicit Rec(const char* s) {
    string c;
    char q = 0;
    for (; *s; ++s) {
      if (q) {
        if (*s == q) q = 0;
        c += *s;
      } else if (*s == '\'' || *s == '"') {
        q = *s;
        c += *s;
      } else if (*s == ',') {
        f.push_back(c);
        c.clear();
      } else if (*s == '/')
        break;
      else
        c += *s;
    }
    f.push_back(c);
  }
  double d(size_t i, double z = 0) const {
    if (i >= f.size()) return z;
    const char* p = f[i].c_str();
    char* e;
    const double v = std::strtod(p, &e);
    return e == p ? z : v;
  }
  int i(size_t k, int z = 0) const { return (int)d(k, z); }
  string s(size_t k) const { return k < f.size() ? clean(f[k]) : ""; }
};
inline bool ends(const char* p) {  // section terminator: a lone 0
  while (*p == ' ') ++p;
  if (*p != '0') return false;
  ++p;
  while (*p == ' ') ++p;
  return *p == 0 || *p == '/';
}

inline bool read(Net& N, const string& raw, const string& rop, const string& inl, const string& con, string& err) {
  Lines L;
  if (!L.read(raw) || L.ln.size() < 4) {
    err = "cannot read " + raw;
    return false;
  }
  N.base = Rec(L.ln[0]).d(1, 100);
  const double S = N.base, D2R = M_PI / 180;
  std::unordered_map<int, int> bm;
  std::map<std::pair<int, string>, int> gm;
  std::map<std::tuple<int, int, string>, int> brm;
  int sec = 0;
  for (size_t q = 3; q < L.ln.size(); ++q) {
    const char* p = L.ln[q];
    if (*p == 'Q') break;
    if (ends(p)) {
      ++sec;
      continue;
    }
    if (sec == 0) {
      Rec r(p);
      bm[r.i(0)] = N.nb++;
      N.num.push_back(r.i(0));
      N.area.push_back(r.i(4));
      N.v0.push_back(r.d(7));
      N.th0.push_back(r.d(8) * D2R);
      N.vhi.push_back(r.d(9));
      N.vlo.push_back(r.d(10));
      N.vkhi.push_back(r.d(11));
      N.vklo.push_back(r.d(12));
      for (auto* v : {&N.pd, &N.qd, &N.gs, &N.bs, &N.b0, &N.blo, &N.bhi}) v->push_back(0);
    } else if (sec == 1) {
      Rec r(p);
      if (r.i(2) > 0) {
        const int b = bm.at(r.i(0));
        N.pd[b] += r.d(5) / S;
        N.qd[b] += r.d(6) / S;
      }
    } else if (sec == 2) {
      Rec r(p);
      if (r.i(2) > 0) {
        const int b = bm.at(r.i(0));
        N.gs[b] += r.d(3) / S;
        N.bs[b] += r.d(4) / S;
      }
    } else if (sec == 3) {
      Rec r(p);
      Gen g;
      g.num = r.i(0);
      g.bus = bm.at(g.num);
      g.id = r.s(1);
      g.p0 = r.d(2) / S;
      g.q0 = r.d(3) / S;
      g.qh = r.d(4) / S;
      g.ql = r.d(5) / S;
      g.on = r.i(14) > 0;
      g.ph = r.d(16) / S;
      g.pl = r.d(17) / S;
      if (!g.on) g.p0 = g.q0 = g.pl = g.ph = g.ql = g.qh = 0;
      gm[{g.num, g.id}] = (int)N.gen.size();
      N.gen.push_back(g);
    } else if (sec == 4) {
      Rec r(p);
      Branch b;
      b.ni = r.i(0);
      b.nj = r.i(1);
      b.i = bm.at(b.ni);
      b.j = bm.at(b.nj);
      b.ckt = r.s(2);
      b.on = r.i(13) > 0;
      const double R = r.d(3), X = r.d(4), den = R * R + X * X, gg = R / den, bb = -X / den, ch = r.d(5) / 2;
      const double A[4] = {gg, -(bb + ch), gg, -(bb + ch)}, C[4] = {-gg, bb, -gg, bb}, Sn[4] = {-bb, -gg, bb, gg};
      std::copy(A, A + 4, b.A);
      std::copy(C, C + 4, b.C);
      std::copy(Sn, Sn + 4, b.S);
      b.ra = r.d(6) / S;
      b.rc = r.d(8) / S;
      brm[{b.ni, b.nj, b.ckt}] = (int)N.br.size();
      N.br.push_back(b);
    } else if (sec == 5) {
      if (q + 3 >= L.ln.size()) break;
      Rec r(p), r2(L.ln[q + 1]), r3(L.ln[q + 2]), r4(L.ln[q + 3]);
      q += 3;
      Branch b;
      b.line = false;
      b.ni = r.i(0);
      b.nj = r.i(1);
      b.i = bm.at(b.ni);
      b.j = bm.at(b.nj);
      b.ckt = r.s(3);
      b.on = r.i(11) > 0;
      const double R = r2.d(0), X = r2.d(1), den = R * R + X * X, gg = R / den, bb = -X / den, gm_ = r.d(7),
                   bm_ = r.d(8);
      const double t = r3.d(0) / r4.d(0), ph = r3.d(2) * D2R, c = std::cos(ph) / t, s = std::sin(ph) / t;
      const double A[4] = {gg / (t * t) + gm_, -(bb / (t * t) + bm_), gg, -bb};
      const double C[4] = {-gg * c + bb * s, bb * c + gg * s, -gg * c - bb * s, bb * c - gg * s};
      const double Sn[4] = {-gg * s - bb * c, bb * s - gg * c, -gg * s + bb * c, bb * s + gg * c};
      std::copy(A, A + 4, b.A);
      std::copy(C, C + 4, b.C);
      std::copy(Sn, Sn + 4, b.S);
      b.ra = r3.d(3) / S;
      b.rc = r3.d(5) / S;
      brm[{b.ni, b.nj, b.ckt}] = (int)N.br.size();
      N.br.push_back(b);
    } else if (sec == 16) {
      Rec r(p);
      if (r.i(3) <= 0) continue;
      const int b = bm.at(r.i(0));
      N.b0[b] += r.d(9) / S;
      for (int k = 0; k < 8; ++k) {
        const int n = r.i(10 + 2 * k);
        const double x = r.d(11 + 2 * k);
        if (n <= 0 || x == 0) break;
        (x < 0 ? N.blo : N.bhi)[b] += n * x / S;
      }
    }
  }
  Lines O;
  if (!O.read(rop)) {
    err = "cannot read " + rop;
    return false;
  }
  std::map<std::pair<int, string>, int> disp;
  std::map<int, int> tab;
  std::map<int, std::pair<vector<double>, vector<double>>> pwl;
  sec = 0;
  for (size_t q = 0; q < O.ln.size(); ++q) {
    const char* p = O.ln[q];
    if (*p == 'Q') break;
    if (ends(p)) {
      ++sec;
      continue;
    }
    if (sec == 5) {
      Rec r(p);
      disp[{r.i(0), r.s(1)}] = r.i(3);
    } else if (sec == 6) {
      Rec r(p);
      tab[r.i(0)] = r.i(6);
    } else if (sec == 10) {
      Rec r(p);
      auto& t = pwl[r.i(0)];
      const int n = r.i(2);
      for (int k = 0; k < n && q + 1 < O.ln.size(); ++k) {
        Rec z(O.ln[++q]);
        const double x = z.d(0) / S;
        if (t.first.empty() || x > t.first.back()) {
          t.first.push_back(x);
          t.second.push_back(z.d(1));
        }
      }
    }
  }
  for (auto& [k, d] : disp) {
    auto g = gm.find(k);
    if (g == gm.end()) continue;
    auto& t = pwl[tab[d]];
    N.gen[g->second].cx = t.first;
    N.gen[g->second].cy = t.second;
  }
  Lines I;
  if (!I.read(inl)) {
    err = "cannot read " + inl;
    return false;
  }
  for (char* p : I.ln) {
    if (ends(p) || *p == 'Q') break;
    Rec r(p);
    auto g = gm.find({r.i(0), r.s(1)});
    if (g != gm.end() && N.gen[g->second].on) N.gen[g->second].alpha = r.d(5);
  }
  Lines K;
  if (!K.read(con)) {
    err = "cannot read " + con;
    return false;
  }
  Ctg cur;
  bool in = false;
  for (char* p : K.ln) {
    vector<string> w;
    for (char* t = std::strtok(p, " \t"); t; t = std::strtok(nullptr, " \t")) w.push_back(clean(t));
    if (w.empty()) continue;
    if (w[0] == "CONTINGENCY") {
      cur = Ctg();
      cur.label = w.size() > 1 ? w[1] : "";
      in = true;
    } else if (w[0] == "END") {
      if (in) N.ctg.push_back(cur);
      in = false;
    } else if (w[0] == "OPEN" && w.size() >= 10) {
      const int a = std::atoi(w[4].c_str()), b = std::atoi(w[7].c_str());
      auto it = brm.find({a, b, w[9]});
      if (it == brm.end()) it = brm.find({b, a, w[9]});
      if (it == brm.end()) {
        err = "unknown branch in contingency " + cur.label;
        return false;
      }
      cur.br = it->second;
    } else if (w[0] == "REMOVE" && w.size() >= 6) {
      auto it = gm.find({std::atoi(w[5].c_str()), w[2]});
      if (it == gm.end()) {
        err = "unknown generator in contingency " + cur.label;
        return false;
      }
      cur.gen = it->second;
    }
  }
  for (auto& g : N.gen)
    if (g.on && g.cx.size() < 2) {
      err = "no cost curve for a generator at bus " + std::to_string(g.num);
      return false;
    }
  return true;
}

// Penalty blocks of the score, for a violation x in p.u.
inline bool strict_limits = false;                       // MATPOWER cases: limits are limits, not prices
inline double PB[2] = {2, 50}, PC[3] = {1e3, 5e3, 1e6};  // changed only for strict limits (mat.hpp)
inline double penalty(double x, double base) {
  x *= base;
  if (!(x > 0)) return 0;
  double c = PC[0] * std::min(x, PB[0]);
  x -= PB[0];
  if (x > 0) {
    c += PC[1] * std::min(x, PB[1]);
    x -= PB[1];
    if (x > 0) c += PC[2] * x;
  }
  return c;
}
inline double gen_cost(const Gen& g, double p) {
  if (g.quad) return (g.q2 * p + g.q1) * p + g.qc;
  const int n = (int)g.cx.size();
  int k = 0;
  while (k < n - 2 && p > g.cx[k + 1]) ++k;
  return g.cy[k] + (g.cy[k + 1] - g.cy[k]) / (g.cx[k + 1] - g.cx[k]) * (p - g.cx[k]);
}
struct Point {
  vector<double> th, v, b, p, q;
  double delta = 0;
};  // b: switched shunts; p, q per generator (0 if out)
inline void flow(const Branch& b, double vi, double vj, double d, double* f) {
  const double c = std::cos(d) * vi * vj, s = std::sin(d) * vi * vj;
  f[0] = b.A[0] * vi * vi + b.C[0] * c + b.S[0] * s;
  f[1] = b.A[1] * vi * vi + b.C[1] * c + b.S[1] * s;
  f[2] = b.A[2] * vj * vj + b.C[2] * c + b.S[2] * s;
  f[3] = b.A[3] * vj * vj + b.C[3] * c + b.S[3] * s;
}
// Penalties of one state (weight not included): k < 0 is the base case. Real power of the generators comes from x.p.
struct Score {
  double pen = 0, bal = 0, therm = 0, hard = 0;
};
inline Score score(const Net& N, const Point& x, int k, const Point* x0 = nullptr) {
  Score r;
  const int kg = k >= 0 ? N.ctg[k].gen : -1, kb = k >= 0 ? N.ctg[k].br : -1;
  vector<double> P(N.nb), Q(N.nb);
  for (int i = 0; i < N.nb; ++i) {
    const double v2 = x.v[i] * x.v[i];
    P[i] = -N.pd[i] - N.gs[i] * v2;
    Q[i] = -N.qd[i] + (N.bs[i] + x.b[i]) * v2;
    const double lo = k < 0 ? N.vlo[i] : N.vklo[i], hi = k < 0 ? N.vhi[i] : N.vkhi[i];
    r.hard = std::max({r.hard, lo - x.v[i], x.v[i] - hi, N.blo[i] - x.b[i], x.b[i] - N.bhi[i]});
  }
  for (size_t g = 0; g < N.gen.size(); ++g) {
    const Gen& G = N.gen[g];
    if (!G.on || (int)g == kg) continue;
    P[G.bus] += x.p[g];
    Q[G.bus] += x.q[g];
    r.hard = std::max(
        {r.hard, (k < 0 ? G.pl : G.lo()) - x.p[g], x.p[g] - (k < 0 ? G.ph : G.hi()), G.ql - x.q[g], x.q[g] - G.qh});
    if (x0) {
      const double dv = x.v[G.bus] - x0->v[G.bus];
      r.hard = std::max({r.hard, std::min(-dv, G.qh - x.q[g]), std::min(dv, x.q[g] - G.ql)});
    }
  }
  for (size_t e = 0; e < N.br.size(); ++e) {
    const Branch& b = N.br[e];
    if (!b.on || (int)e == kb) continue;
    double f[4];
    flow(b, x.v[b.i], x.v[b.j], x.th[b.i] - x.th[b.j], f);
    P[b.i] -= f[0];
    Q[b.i] -= f[1];
    P[b.j] -= f[2];
    Q[b.j] -= f[3];
    const double R = k < 0 ? b.ra : b.rc;
    r.therm += penalty(std::max(std::hypot(f[0], f[1]) - R * (b.line ? x.v[b.i] : 1),
                                std::hypot(f[2], f[3]) - R * (b.line ? x.v[b.j] : 1)),
                       N.base);
  }
  for (int i = 0; i < N.nb; ++i) r.bal += penalty(std::fabs(P[i]), N.base) + penalty(std::fabs(Q[i]), N.base);
  r.pen = r.bal + r.therm;
  return r;
}
inline double cost(const Net& N, const Point& x) {
  double c = 0;
  for (size_t g = 0; g < N.gen.size(); ++g)
    if (N.gen[g].on) c += gen_cost(N.gen[g], x.p[g]);
  return c;
}

inline void write_state(FILE* f, const Net& N, const Point& x, const char* label, int kg = -1) {
  const double S = N.base, R2D = 180 / M_PI;
  if (label) std::fprintf(f, "--contingency\nlabel\n%s\n", label);
  std::fprintf(f, "--bus section\ni, v(p.u.), theta(deg), bcs(MVAR at v = 1 p.u.)\n");
  for (int i = 0; i < N.nb; ++i)
    std::fprintf(f, "%d, %.12g, %.13g, %.10g\n", N.num[i], x.v[i], x.th[i] * R2D, x.b[i] * S);
  std::fprintf(f, "--generator section\ni, id, p(MW), q(MVAR)\n");
  for (size_t g = 0; g < N.gen.size(); ++g) {
    const bool z = !N.gen[g].on || (int)g == kg;
    std::fprintf(f, "%d, '%s', %.12g, %.12g\n", N.gen[g].num, N.gen[g].id.c_str(), z ? 0 : x.p[g] * S,
                 z ? 0 : x.q[g] * S);
  }
  if (label) std::fprintf(f, "--delta section\ndelta(MW)\n%.12g\n", x.delta * S);
}
// a scenario folder; files shared by all scenarios are one level up
inline bool read_dir(Net& N, const string& d, string& err) {
  string f[4];
  const char* e[4] = {"raw", "rop", "inl", "con"};
  for (int k = 0; k < 4; ++k) {
    f[k] = d + "/case." + e[k];
    if (FILE* t = std::fopen(f[k].c_str(), "rb"))
      std::fclose(t);
    else
      f[k] = d + "/../case." + e[k];
  }
  return read(N, f[0], f[1], f[2], f[3], err);
}
}  // namespace go
