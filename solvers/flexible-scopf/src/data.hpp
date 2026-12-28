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

// GO Competition Challenge 2: reader of case.raw, case.con and case.json, solutions, exact score, solution writer.
// Everything is in p.u. (powers over the MVA base) and dollars per hour; index 0 is the base case, 1 an outage.
#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace flex {
using std::string;
using std::string_view;
using std::vector;

struct Block {
  double w, c;  // width, price
};
struct Bus {
  int id;
  double v0, th0, lo[2], hi[2], gs = 0, bs = 0;
};
struct Load {
  int bus;
  string id;
  double p0, q0, tmin = 1, tmax = 1, ru[2] = {}, rd[2] = {};  // ramps over the response time
  vector<Block> blk;                                          // best price first
};
struct Gen {
  int bus;
  string id;
  double p0, q0, pl, ph, ql, qh, ru[2] = {}, rd[2] = {}, con = 0, csu = 0, csd = 0;
  bool on0, su[2] = {}, sd[2] = {};
  vector<Block> blk;  // cheapest first
};
struct Branch {
  int f, t;
  string id;
  bool line, on0, sw = false;
  double g, b, gm = 0, bm = 0, bt = 0;  // series admittance; shunt parts at the two ends
  double tau = 1, phi = 0;              // values of an uncontrolled transformer
  double R[2], csw = 0;
  int type = 0, nst = 0, st0 = 0;  // control: 1 ratio, 2 phase shift; steps on each side of the middle
  double mid = 0, step = 0;
  vector<std::pair<double, double>> corr;  // impedance correction: (ratio or phase, factor)
  double at(double st) const { return mid + step * st; }
  // factor and its slope
  void eta(double u, double& e, double& de) const {
    e = 1;
    de = 0;
    if (corr.empty()) return;
    if (u <= corr.front().first) {
      e = corr.front().second;
      return;
    }
    if (u >= corr.back().first) {
      e = corr.back().second;
      return;
    }
    size_t k = 0;
    while (u >= corr[k + 1].first) ++k;
    de = (corr[k + 1].second - corr[k].second) / (corr[k + 1].first - corr[k].first);
    e = corr[k].second + (u - corr[k].first) * de;
  }
};
// The same with rounded corners and second derivative, for a control that still moves
inline void eta_smooth(const Branch& b, double u, double& e, double& de, double& dde) {
  b.eta(u, e, de);
  dde = 0;
  const auto& C = b.corr;
  const int n = (int)C.size();
  for (int k = 0; k < n; ++k) {
    const double l = k ? C[k].first - C[k - 1].first : 1e9, r = k + 1 < n ? C[k + 1].first - C[k].first : 1e9,
                 h = 0.1 * std::min(l, r), x = u - C[k].first;
    if (std::fabs(x) >= h) continue;
    const double s0 = k ? (C[k].second - C[k - 1].second) / l : 0, s1 = k + 1 < n ? (C[k + 1].second - C[k].second) / r : 0,
                 m = 0.5 * (s0 + s1), d = 0.5 * (s1 - s0);
    e = C[k].second + m * x + d * (0.5 * x * x / h + 0.5 * h);
    de = m + d * x / h;
    dde = d / h;
    return;
  }
}
struct Shunt {
  int bus;
  double b0;
  vector<std::pair<int, double>> blk;           // steps, susceptance of each
  vector<std::pair<double, vector<int>>> comb;  // every value it can take, sorted
  double lo = 0, hi = 0;
  int nearest(double b) const {
    auto it = std::lower_bound(comb.begin(), comb.end(), b, [](const auto& x, double y) { return x.first < y; });
    int k = (int)(it - comb.begin());
    if (k == (int)comb.size()) return k - 1;
    if (k > 0 && b - comb[k - 1].first < comb[k].first - b) return k - 1;
    return k;
  }
};
struct Ctg {
  string label;
  int br = -1, gen = -1;
};

struct Net {
  double s = 100, dt[2], dr[2];
  vector<Bus> bus;
  vector<Load> load;
  vector<Gen> gen;
  vector<Branch> br;  // lines, then transformers
  int nline = 0;
  vector<Shunt> sh;
  vector<Ctg> ctg;
  vector<Block> pc, qc, sc;  // prices of imbalance; of overloads, widths relative to the limit
};

// One state of the grid with all decisions
struct Sol {
  vector<double> v, th, t, p, q;  // buses; loads; generators
  vector<char> on, sw;            // generators, branches
  vector<int> st, sh;             // steps of the transformers; value of each switched shunt (index into comb)
};

// ---- reading
struct Json {  // a small reader: objects keep the order of the file
  enum Kind { NUL, NUM, STR, ARR, OBJ } kind = NUL;
  double num = 0;
  string str;
  vector<Json> arr;
  vector<std::pair<string, Json>> obj;
  const Json& operator[](const char* k) const {
    for (auto& e : obj)
      if (e.first == k) return e.second;
    throw std::runtime_error(string("case.json: no ") + k);
  }
  bool has(const char* k) const {
    for (auto& e : obj)
      if (e.first == k) return true;
    return false;
  }
};
struct JsonReader {
  const char *p, *e;
  void ws() {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r' || *p == ',' || *p == ':')) ++p;
  }
  string text() {
    string r;
    ++p;
    while (p < e && *p != '"') {
      if (*p == '\\') ++p;
      r += *p++;
    }
    ++p;
    return r;
  }
  Json value() {
    ws();
    if (p >= e) throw std::runtime_error("case.json ends early");
    Json j;
    if (*p == '{') {
      j.kind = Json::OBJ;
      for (++p;;) {
        ws();
        if (p >= e || *p == '}') break;
        string k = text();
        j.obj.emplace_back(std::move(k), value());
      }
      ++p;
    } else if (*p == '[') {
      j.kind = Json::ARR;
      for (++p;;) {
        ws();
        if (p >= e || *p == ']') break;
        j.arr.push_back(value());
      }
      ++p;
    } else if (*p == '"') {
      j.kind = Json::STR;
      j.str = text();
    } else if (std::isalpha((unsigned char)*p)) {
      j.num = *p == 't';
      while (p < e && std::isalpha((unsigned char)*p)) ++p;
    } else {
      j.kind = Json::NUM;
      auto r = std::from_chars(*p == '+' ? p + 1 : p, e, j.num);
      if (r.ec != std::errc()) throw std::runtime_error("case.json: not a number");
      p = r.ptr;
    }
    return j;
  }
};
inline string slurp(const string& f) {
  std::ifstream in(f, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + f);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}
inline string trim(string_view x) {
  while (!x.empty() && std::isspace((unsigned char)x.front())) x.remove_prefix(1);
  while (!x.empty() && std::isspace((unsigned char)x.back())) x.remove_suffix(1);
  if (x.size() >= 2 && (x.front() == '\'' || x.front() == '"') && x.back() == x.front()) {
    x.remove_prefix(1);
    x.remove_suffix(1);
    while (!x.empty() && std::isspace((unsigned char)x.front())) x.remove_prefix(1);
    while (!x.empty() && std::isspace((unsigned char)x.back())) x.remove_suffix(1);
  }
  return string(x);
}
using Rec = vector<string>;
inline Rec fields(string_view l) {
  Rec r;
  size_t a = 0;
  bool q = false;
  for (size_t i = 0; i <= l.size(); ++i) {
    if (i < l.size() && l[i] == '\'') q = !q;
    if (i == l.size() || (l[i] == ',' && !q)) {
      r.push_back(trim(l.substr(a, i - a)));
      a = i + 1;
    }
  }
  return r;
}
inline double num(const Rec& r, size_t k) {
  if (k >= r.size() || r[k].empty()) return 0;
  return std::strtod(r[k].c_str(), nullptr);
}
inline int inum(const Rec& r, size_t k) { return (int)std::lround(num(r, k)); }

inline Net read_net(const string& raw, const string& con, const string& sup) {
  Net N;
  const string tx = slurp(raw);
  vector<vector<Rec>> sec(1);
  {
    size_t a = 0;
    int line = 0;
    while (a < tx.size()) {
      size_t b = tx.find('\n', a);
      if (b == string::npos) b = tx.size();
      const string_view l(tx.data() + a, b - a);
      a = b + 1;
      if (line++ < 3) {
        if (line == 1) N.s = num(fields(l), 1);
        continue;
      }
      const string t = trim(l);
      if (t.empty()) continue;
      if (t == "Q") break;
      if (t[0] == '0' && (t.size() == 1 || t[1] == ' ' || t[1] == '/')) {
        sec.emplace_back();
        continue;
      }
      sec.back().push_back(fields(l));
    }
    sec.resize(std::max<size_t>(sec.size(), 20));
  }
  const double s = N.s, rad = M_PI / 180;
  std::unordered_map<int, int> bi;
  for (auto& r : sec[0]) {
    Bus b;
    b.id = inum(r, 0);
    b.v0 = num(r, 7);
    b.th0 = num(r, 8) * rad;
    b.hi[0] = num(r, 9);
    b.lo[0] = num(r, 10);
    b.hi[1] = num(r, 11);
    b.lo[1] = num(r, 12);
    bi[b.id] = (int)N.bus.size();
    N.bus.push_back(b);
  }
  auto key = [](int i, const string& id) { return std::to_string(i) + "|" + id; };
  auto key3 = [](int i, int j, const string& id) { return std::to_string(i) + "|" + std::to_string(j) + "|" + id; };
  std::unordered_map<string, int> li, gi, bri;
  for (auto& r : sec[1]) {
    if (inum(r, 2) != 1) continue;
    Load l;
    l.bus = bi.at(inum(r, 0));
    l.id = r[1];
    l.p0 = num(r, 5) / s;
    l.q0 = num(r, 6) / s;
    li[key(inum(r, 0), l.id)] = (int)N.load.size();
    N.load.push_back(l);
  }
  for (auto& r : sec[2])
    if (inum(r, 2) == 1) {
      Bus& b = N.bus[bi.at(inum(r, 0))];
      b.gs += num(r, 3) / s;
      b.bs += num(r, 4) / s;
    }
  for (auto& r : sec[3]) {
    Gen g;
    g.bus = bi.at(inum(r, 0));
    g.id = r[1];
    g.p0 = num(r, 2) / s;
    g.q0 = num(r, 3) / s;
    g.qh = num(r, 4) / s;
    g.ql = num(r, 5) / s;
    g.on0 = inum(r, 14) != 0;
    g.ph = num(r, 16) / s;
    g.pl = num(r, 17) / s;
    gi[key(inum(r, 0), g.id)] = (int)N.gen.size();
    N.gen.push_back(g);
  }
  for (auto& r : sec[4]) {
    Branch b;
    b.line = true;
    b.f = bi.at(inum(r, 0));
    b.t = bi.at(inum(r, 1));
    b.id = r[2];
    const double R = num(r, 3), X = num(r, 4), z = R * R + X * X;
    b.g = R / z;
    b.b = -X / z;
    b.bm = b.bt = 0.5 * num(r, 5);
    b.R[0] = num(r, 6) / s;
    b.R[1] = num(r, 8) / s;
    b.on0 = inum(r, 13) != 0;
    bri[key3(inum(r, 0), inum(r, 1), b.id)] = (int)N.br.size();
    N.br.push_back(b);
  }
  N.nline = (int)N.br.size();
  std::map<int, vector<std::pair<double, double>>> tab;
  for (auto& r : sec[9]) {
    auto& t = tab[inum(r, 0)];
    for (size_t k = 1; k + 1 < r.size(); k += 2) {
      if (r[k].empty() || r[k + 1].empty()) break;
      t.push_back({num(r, k), num(r, k + 1)});
    }
    while (t.size() > 2 && t.back().first == 0 && t.back().second == 0) t.pop_back();
  }
  for (size_t k = 0; k + 3 < sec[5].size() + 0; k += 4) {
    const Rec &r = sec[5][k], &r2 = sec[5][k + 1], &r3 = sec[5][k + 2], &r4 = sec[5][k + 3];
    Branch b;
    b.line = false;
    b.f = bi.at(inum(r, 0));
    b.t = bi.at(inum(r, 1));
    b.id = r[3];
    b.gm = num(r, 7);
    b.bm = num(r, 8);
    b.on0 = inum(r, 11) != 0;
    const double R = num(r2, 0), X = num(r2, 1), z = R * R + X * X;
    b.g = R / z;
    b.b = -X / z;
    b.tau = num(r3, 0) / num(r4, 0);
    b.phi = num(r3, 2) * rad;
    b.R[0] = num(r3, 3) / s;
    b.R[1] = num(r3, 5) / s;
    const int cod = std::abs(inum(r3, 6)), ntp = inum(r3, 12), tb = inum(r3, 13);
    if (cod == 1 || cod == 3) {
      const double f = cod == 3 ? rad : 1, a = num(r3, 8) * f, c = num(r3, 9) * f;
      b.type = cod == 1 ? 1 : 2;
      b.mid = 0.5 * (a + c);
      b.step = ntp > 1 ? (a - c) / (ntp - 1) : 0;
      b.nst = b.step == 0 ? 0 : (int)std::lround(0.5 * (ntp - 1));
      const double q = cod == 1 ? b.tau : b.phi;
      if (b.nst) b.st0 = std::min(std::max((int)std::nearbyint((q - b.mid) / b.step), -b.nst), b.nst);
      if (tb > 0) {
        b.corr = tab.at(tb);
        for (auto& e : b.corr) e.first *= f;
      }
    }
    bri[key3(inum(r, 0), inum(r, 1), b.id)] = (int)N.br.size();
    N.br.push_back(b);
  }
  for (auto& r : sec[16]) {
    if (inum(r, 3) != 1) continue;
    Shunt h;
    h.bus = bi.at(inum(r, 0));
    h.b0 = num(r, 9) / s;
    for (size_t k = 10; k + 1 < r.size() && h.blk.size() < 8; k += 2) {
      if (num(r, k) == 0 || num(r, k + 1) == 0) break;
      h.blk.push_back({inum(r, k), num(r, k + 1) / s});
    }
    h.comb = {{0.0, vector<int>(h.blk.size(), 0)}};
    for (size_t a = 0; a < h.blk.size(); ++a) {
      vector<std::pair<double, vector<int>>> n;
      for (auto& c : h.comb)
        for (int x = 0; x <= h.blk[a].first; ++x) {
          auto d = c;
          d.first += x * h.blk[a].second;
          d.second[a] = x;
          n.push_back(d);
        }
      std::stable_sort(n.begin(), n.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
      h.comb.clear();
      for (auto& d : n)
        if (h.comb.empty() || d.first - h.comb.back().first > 1e-9) h.comb.push_back(std::move(d));
    }
    h.lo = h.comb.front().first;
    h.hi = h.comb.back().first;
    N.sh.push_back(h);
  }
  // outages
  {
    const string t = slurp(con);
    std::istringstream in(t);
    string l;
    Ctg c;
    while (std::getline(in, l)) {
      std::istringstream w(l);
      vector<string> x;
      for (string y; w >> y;) x.push_back(trim(y));
      if (x.empty()) continue;
      if (x[0] == "CONTINGENCY") {
        c = Ctg();
        c.label = x.at(1);
      } else if (x[0] == "OPEN") {  // OPEN BRANCH FROM BUS i TO BUS j CIRCUIT id
        const int i = std::stoi(x.at(4)), j = std::stoi(x.at(7));
        auto it = bri.find(key3(i, j, x.at(9)));
        if (it == bri.end()) it = bri.find(key3(j, i, x.at(9)));
        if (it == bri.end()) throw std::runtime_error("case.con: unknown branch in " + c.label);
        c.br = it->second;
      } else if (x[0] == "REMOVE") {  // REMOVE UNIT id FROM BUS i
        c.gen = gi.at(key(std::stoi(x.at(5)), x.at(2)));
      } else if (x[0] == "END" && !c.label.empty()) {
        N.ctg.push_back(c);
        c = Ctg();
      }
    }
  }
  // supplement
  const string js = slurp(sup);
  JsonReader jr{js.data(), js.data() + js.size()};
  const Json J = jr.value();
  const Json& Y = J["systemparameters"];
  N.dt[0] = Y["delta"].num;
  N.dt[1] = Y["deltactg"].num;
  N.dr[0] = Y["deltar"].num;
  N.dr[1] = Y["deltarctg"].num;
  auto idof = [](const Json& j) {
    return j.kind == Json::STR ? trim(j.str) : std::to_string((long)std::lround(j.num));
  };
  auto blocks = [&](const Json& j, const char* w, bool up) {
    vector<Block> r;
    for (auto& e : j.arr) r.push_back({e[w].num / s, e["c"].num * s});
    std::stable_sort(r.begin(), r.end(), [&](const Block& a, const Block& b) { return up ? a.c < b.c : a.c > b.c; });
    return r;
  };
  for (auto& j : J["loads"].arr) {
    auto it = li.find(key((int)j["bus"].num, idof(j["id"])));
    if (it == li.end()) continue;
    Load& l = N.load[it->second];
    l.tmin = j["tmin"].num;
    l.tmax = j["tmax"].num;
    l.ru[0] = j["prumax"].num / s * N.dr[0];
    l.rd[0] = j["prdmax"].num / s * N.dr[0];
    l.ru[1] = j["prumaxctg"].num / s * N.dr[1];
    l.rd[1] = j["prdmaxctg"].num / s * N.dr[1];
    l.blk = blocks(j["cblocks"], "pmax", false);
  }
  for (auto& j : J["generators"].arr) {
    Gen& g = N.gen[gi.at(key((int)j["bus"].num, idof(j["id"])))];
    g.ru[0] = j["prumax"].num / s * N.dr[0];
    g.rd[0] = j["prdmax"].num / s * N.dr[0];
    g.ru[1] = j["prumaxctg"].num / s * N.dr[1];
    g.rd[1] = j["prdmaxctg"].num / s * N.dr[1];
    g.con = j["oncost"].num;
    g.csu = j["sucost"].num;
    g.csd = j["sdcost"].num;
    g.su[0] = j["suqual"].num != 0;
    g.sd[0] = j["sdqual"].num != 0;
    g.su[1] = j["suqualctg"].num != 0;
    g.sd[1] = j["sdqualctg"].num != 0;
    g.blk = blocks(j["cblocks"], "pmax", true);
  }
  for (const char* k : {"lines", "transformers"})
    for (auto& j : J[k].arr) {
      Branch& b = N.br[bri.at(key3((int)j["origbus"].num, (int)j["destbus"].num, idof(j["id"])))];
      b.csw = j["csw"].num;
      b.sw = j["swqual"].num != 0;
    }
  N.pc = blocks(J["pcblocks"], "pmax", true);
  N.qc = blocks(J["qcblocks"], "qmax", true);
  for (auto& e : J["scblocks"].arr) N.sc.push_back({e["tmax"].num, e["c"].num * s});
  std::stable_sort(N.sc.begin(), N.sc.end(), [](const Block& a, const Block& b) { return a.c < b.c; });
  return N;
}

// ---- exact score
inline double cost_up(const vector<Block>& b, double x, double scale = 1) {  // convex cost of x >= 0
  double r = 0;
  for (size_t k = 0; k < b.size() && x > 0; ++k) {
    const double w = k + 1 == b.size() ? x : std::min(x, b[k].w * scale);
    r += w * b[k].c;
    x -= w;
  }
  return r;
}
struct Score {
  double z = 0;                                                         // dollars
  double benefit = 0, energy = 0, on = 0, start = 0, bus = 0, over = 0, sw = 0;  // its parts, dollars
  double viol = 0;                                                      // largest violation of a hard constraint
  string what;
  double maxp = 0, maxq = 0;  // largest imbalance
};
inline void branch_flow(const Branch& b, double u, double vi, double vj, double thi, double thj, double* f) {
  double tau = b.tau, phi = b.phi, e, de;
  if (b.type == 1) tau = u;
  if (b.type == 2) phi = u;
  b.eta(u, e, de);
  const double g = b.g / e, y = b.b / e, d = thi - thj - phi, c = std::cos(d) * vi * vj / tau,
               s = std::sin(d) * vi * vj / tau;
  f[0] = (g / (tau * tau) + b.gm) * vi * vi - g * c - y * s;
  f[1] = -(y / (tau * tau) + b.bm) * vi * vi + y * c - g * s;
  f[2] = g * vj * vj - g * c + y * s;
  f[3] = -(y + b.bt) * vj * vj + y * c + g * s;
}
// k: outage or -1; prior: the base case, for an outage (k = -1 is then the state without an outage)
inline Score score(const Net& N, const Sol& x, int k, const Sol* prior, bool switching = true) {
  Score r;
  const int c = prior != nullptr;
  const double dt = N.dt[c];
  const int bout = k >= 0 ? N.ctg[k].br : -1, gout = k >= 0 ? N.ctg[k].gen : -1;
  auto hard = [&](double v, const char* w, int i) {
    if (v > r.viol) {
      r.viol = v;
      r.what = string(w) + " " + std::to_string(i);
    }
  };
  vector<double> P(N.bus.size(), 0.0), Q(N.bus.size(), 0.0);
  for (size_t i = 0; i < N.bus.size(); ++i) {
    const Bus& b = N.bus[i];
    const double v2 = x.v[i] * x.v[i];
    hard(b.lo[c] - x.v[i], "voltage below its range at bus", b.id);
    hard(x.v[i] - b.hi[c], "voltage above its range at bus", b.id);
    P[i] = -b.gs * v2;
    Q[i] = b.bs * v2;
  }
  for (size_t j = 0; j < N.load.size(); ++j) {
    const Load& l = N.load[j];
    const double p = l.p0 * x.t[j], pp = c ? l.p0 * prior->t[j] : l.p0;
    hard(l.tmin - x.t[j], "load below its range", (int)j);
    hard(x.t[j] - l.tmax, "load above its range", (int)j);
    hard(p - pp - l.ru[c], "load up too fast", (int)j);
    hard(pp - p - l.rd[c], "load down too fast", (int)j);
    P[l.bus] -= p;
    Q[l.bus] -= l.q0 * x.t[j];
    double left = p, v = 0;
    for (auto& b : l.blk) {
      const double w = std::min(left, b.w);
      v += w * b.c;
      left -= w;
      if (left <= 0) break;
    }
    r.benefit += v;
  }
  for (size_t j = 0; j < N.gen.size(); ++j) {
    if ((int)j == gout) continue;
    const Gen& g = N.gen[j];
    const bool on = x.on[j], was = c ? prior->on[j] : g.on0;
    const double pp = c ? prior->p[j] : g.p0;
    const bool up = on && !was, dn = !on && was;
    if (up && !g.su[c]) hard(1, "unit may not start", (int)j);
    if (dn && !g.sd[c]) hard(1, "unit may not stop", (int)j);
    if (c && prior->on[j] != g.on0 && (up || dn)) hard(1, "unit starts and stops", (int)j);
    if (!on) hard(std::max(std::fabs(x.p[j]), std::fabs(x.q[j])), "output of a unit that is off", (int)j);
    if (on) {
      hard(g.pl - x.p[j], "output below its range", (int)j);
      hard(x.p[j] - g.ph, "output above its range", (int)j);
      hard(g.ql - x.q[j], "reactive output below its range", (int)j);
      hard(x.q[j] - g.qh, "reactive output above its range", (int)j);
      hard(x.p[j] - (up ? g.pl : pp) - g.ru[c], "unit up too fast", (int)j);
      if (!up) hard(pp - g.rd[c] - x.p[j], "unit down too fast", (int)j);
      r.energy += cost_up(g.blk, x.p[j]);
      r.on += g.con;
    }
    if (up) r.start += g.csu;
    if (dn) r.start += g.csd;
    P[g.bus] += x.p[j];
    Q[g.bus] += x.q[j];
  }
  for (size_t j = 0; j < N.br.size(); ++j) {
    if ((int)j == bout) continue;
    const Branch& b = N.br[j];
    const bool was = c ? prior->sw[j] : b.on0;
    if ((bool)x.sw[j] != was) {
      r.sw += b.csw;
      if (!b.sw || !switching) hard(1, "branch may not switch", (int)j);
    }
    if (std::abs(x.st[j]) > b.nst) hard(1, "tap out of range", (int)j);
    if (!x.sw[j]) continue;
    double f[4];
    branch_flow(b, b.at(x.st[j]), x.v[b.f], x.v[b.t], x.th[b.f], x.th[b.t], f);
    P[b.f] -= f[0];
    Q[b.f] -= f[1];
    P[b.t] -= f[2];
    Q[b.t] -= f[3];
    const double R = b.R[c], o = std::max(std::hypot(f[0], f[1]) - R * (b.line ? x.v[b.f] : 1),
                                          std::hypot(f[2], f[3]) - R * (b.line ? x.v[b.t] : 1));
    if (o > 0) r.over += cost_up(N.sc, o, R);
  }
  for (size_t h = 0; h < N.sh.size(); ++h) {
    const int i = N.sh[h].bus;
    Q[i] += N.sh[h].comb[x.sh[h]].first * x.v[i] * x.v[i];
  }
  for (size_t i = 0; i < N.bus.size(); ++i) {
    r.bus += cost_up(N.pc, std::fabs(P[i])) + cost_up(N.qc, std::fabs(Q[i]));
    r.maxp = std::max(r.maxp, std::fabs(P[i]));
    r.maxq = std::max(r.maxq, std::fabs(Q[i]));
  }
  for (double* q : {&r.benefit, &r.energy, &r.on, &r.bus, &r.over}) *q *= dt;
  r.z = r.benefit - r.energy - r.on - r.start - r.bus - r.over - r.sw;
  return r;
}

// The solution that the competition builds from the operating point before the base case
inline Sol prior_point(const Net& N, bool ctg) {
  Sol x;
  auto mid = [](double a, double l, double h) { return std::min(std::max(a, l), h); };
  for (auto& b : N.bus) {
    x.v.push_back(mid(b.v0, b.lo[ctg], b.hi[ctg]));
    x.th.push_back(b.th0);
  }
  for (auto& l : N.load) x.t.push_back(mid(1, l.tmin, l.tmax));
  for (auto& g : N.gen) {
    x.on.push_back(g.on0);
    x.p.push_back(g.on0 ? mid(g.p0, g.pl, g.ph) : 0);
    x.q.push_back(g.on0 ? mid(g.q0, g.ql, g.qh) : 0);
  }
  for (auto& b : N.br) {
    x.sw.push_back(b.on0);
    x.st.push_back(b.st0);
  }
  for (auto& h : N.sh) x.sh.push_back(h.nearest(h.b0));
  return x;
}

inline void write_sol(const Net& N, const Sol& x, int k, const string& dir) {
  string o;
  o.reserve(64 * (N.bus.size() + N.br.size() + N.load.size() + N.gen.size()));
  char buf[64];
  auto d = [&](double v) {
    auto r = std::to_chars(buf, buf + sizeof buf, v);
    o.append(buf, r.ptr);
  };
  auto n = [&](int v) {
    auto r = std::to_chars(buf, buf + sizeof buf, v);
    o.append(buf, r.ptr);
  };
  const int bout = k >= 0 ? N.ctg[k].br : -1, gout = k >= 0 ? N.ctg[k].gen : -1;
  o += "--bus section\ni, v, theta\n";
  for (size_t i = 0; i < N.bus.size(); ++i) {
    n(N.bus[i].id);
    o += ", ";
    d(x.v[i]);
    o += ", ";
    d(x.th[i]);
    o += '\n';
  }
  o += "--load section\ni, id, t\n";
  for (size_t j = 0; j < N.load.size(); ++j) {
    n(N.bus[N.load[j].bus].id);
    o += ", " + N.load[j].id + ", ";
    d(x.t[j]);
    o += '\n';
  }
  o += "--generator section\ni, id, p, q, x\n";
  for (size_t j = 0; j < N.gen.size(); ++j) {
    if ((int)j == gout) continue;
    n(N.bus[N.gen[j].bus].id);
    o += ", " + N.gen[j].id + ", ";
    d(x.p[j]);
    o += ", ";
    d(x.q[j]);
    o += x.on[j] ? ", 1\n" : ", 0\n";
  }
  for (int part = 0; part < 2; ++part) {
    o += part ? "--transformer section\niorig, idest, id, x, xst\n" : "--line section\niorig, idest, id, x\n";
    for (int j = part ? N.nline : 0; j < (part ? (int)N.br.size() : N.nline); ++j) {
      if (j == bout) continue;
      n(N.bus[N.br[j].f].id);
      o += ", ";
      n(N.bus[N.br[j].t].id);
      o += ", " + N.br[j].id + (x.sw[j] ? ", 1" : ", 0");
      if (part) {
        o += ", ";
        n(x.st[j]);
      }
      o += '\n';
    }
  }
  o += "--switched shunt section\ni, xst1, xst2, xst3, xst4, xst5, xst6, xst7, xst8\n";
  for (size_t h = 0; h < N.sh.size(); ++h) {
    n(N.bus[N.sh[h].bus].id);
    for (int s : N.sh[h].comb[x.sh[h]].second) {
      o += ", ";
      n(s);
    }
    o += '\n';
  }
  const string f = dir + "/solution_" + (k < 0 ? "BASECASE" : N.ctg[k].label) + ".txt";
  FILE* fp = std::fopen(f.c_str(), "wb");
  if (!fp || std::fwrite(o.data(), 1, o.size(), fp) != o.size()) throw std::runtime_error("cannot write " + f);
  std::fclose(fp);
}
}  // namespace flex
