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

#include "instance.hpp"

#include <tuple>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "json.hpp"

namespace uc {
void derive_tables(Unit& g, int T) {
  g.su_after.resize(T + 1);
  for (int d = 0; d <= T; ++d) g.su_after[d] = g.startup_cost(d);
  g.edge_up = g.edge_down = 0;
  if (g.scalar) return;
  for (int t = 0; t < T; ++t)
    for (int j = 1; j <= kEdge; ++j) {
      const double full = g.cap[t] * (1 - 1e-6);
      if (t - j + 1 >= 0 && g.start_limit(t, j) < full) g.edge_up = std::max(g.edge_up, j);
      if (t + j < T && g.stop_limit(t, j, false) < full) g.edge_down = std::max(g.edge_down, j);
    }
  while (g.edge_up + g.edge_down > g.min_up) --(g.edge_down >= g.edge_up ? g.edge_down : g.edge_up);
}

namespace {

using json::Value;

std::string slurp(const std::string& path) {
  gzFile f = gzopen(path.c_str(), "rb");  // also reads uncompressed files
  if (!f) throw std::runtime_error("cannot open " + path);
  gzbuffer(f, 1 << 18);
  std::string s;
  char buf[1 << 16];
  int n;
  while ((n = gzread(f, buf, sizeof buf)) > 0) s.append(buf, size_t(n));
  gzclose(f);
  if (n < 0) throw std::runtime_error("cannot decompress " + path);
  return s;
}

std::string lower(std::string s) {
  for (char& c : s) c = char(std::tolower(c));
  return s;
}

double number(const Value* v, double def) { return v ? v->num : def; }

std::vector<double> series(const Value* v, int T, double def) {
  if (!v) return std::vector<double>(T, def);
  if (v->kind != Value::Array) return std::vector<double>(T, v->num);
  if (int(v->arr.size()) < T) throw std::runtime_error("time series shorter than the horizon");
  std::vector<double> r(T);
  for (int t = 0; t < T; ++t) r[t] = v->arr[t].num;
  return r;
}

void derive_limits(Unit& g, int T, double RU, double RD, double SU, double SD) {
  g.ru.assign(T, 0); g.rd.assign(T, 0);
  g.start_q.assign(T, 0); g.stop_x.assign(T, 0); g.stop_q.assign(T, 0);
  g.scalar = true;
  for (int t = 0; t < T; ++t) {
    double pmax = g.pmin[t] + g.cap[t];
    // The model uses "invariant" ramp rows when pmin does not change, "variant" rows otherwise.
    bool inv = t == 0 || std::fabs(g.pmin[t] - g.pmin[t - 1]) < 1e-7;
    double d = inv ? 0 : g.pmin[t] - g.pmin[t - 1];
    g.ru[t] = RU - d;
    g.rd[t] = RD + d;
    g.start_q[t] = g.cap[t] - std::max(0.0, pmax - SU);
    if (inv && t > 0) g.start_q[t] = std::min(g.start_q[t], RU);
    g.stop_x[t] = g.cap[t] - std::max(0.0, pmax - SD);
    bool inv_next = t + 1 >= T || std::fabs(g.pmin[t + 1] - g.pmin[t]) < 1e-7;
    g.stop_q[t] = std::min(g.cap[t], inv_next ? RD : SD - g.pmin[t]);
    if (t > 0 && (g.ru[t] < g.cap[t] || g.rd[t] < g.cap[t - 1])) g.scalar = false;
    if (std::min({g.start_q[t], g.stop_x[t], g.stop_q[t]}) < g.cap[t]) g.scalar = false;
  }
  if (g.init_on()) {
    g.x0 = g.init_power - g.pmin[0];
    g.can_stop_at_0 = g.init_power <= SD && g.x0 <= RD;
    g.first_off = std::max(0, g.min_up - g.init_status);
    if (!g.can_stop_at_0) g.scalar = false;
    // The first period has a point as predecessor; it is free only if the window covers [0, cap].
    if (g.x0 + g.ru[0] < g.cap[0] || g.x0 - g.rd[0] > 0) g.scalar = false;
  } else {
    g.first_on = std::max(0, g.min_down + g.init_status);
  }
  derive_tables(g, T);
}

}  // namespace

namespace {
void find_twins(Instance& I) {
  auto data = [&](const Unit& g) {  // everything but the name
    return std::tie(g.must_run, g.reserve, g.min_up, g.min_down, g.init_status, g.init_power, g.K, g.pmin, g.cap, g.c0, g.seg_mw, g.seg_cost,
                    g.su_delay, g.su_cost, g.fixed, g.ru, g.rd, g.start_q, g.stop_x, g.stop_q, g.x0, g.can_stop_at_0, g.first_off, g.first_on, g.scalar);
  };
  const int N = int(I.units.size());
  std::vector<int> order(N);
  for (int g = 0; g < N; ++g) order[g] = g;
  auto bus = [&](int g) { return I.lines.empty() ? 0 : I.units[g].bus; };
  auto less = [&](int a, int b) { return std::make_pair(bus(a), data(I.units[a])) < std::make_pair(bus(b), data(I.units[b])); };
  std::stable_sort(order.begin(), order.end(), less);
  I.twin.resize(N);
  for (int i = 0; i < N; ++i) I.twin[order[i]] = i > 0 && !less(order[i - 1], order[i]) ? I.twin[order[i - 1]] : order[i];
  I.kin.resize(N);
  for (int g = 0; g < N; ++g) I.kin[I.twin[g]].push_back(g);
}
}  // namespace

Instance read_instance(const std::string& path) {
  const std::string text = slurp(path);
  const Value root = json::Parser(text).parse();
  Instance I;
  I.name = path;
  const Value& par = root.at("Parameters");
  int step = int(number(par.find("Time step (min)"), 60));
  const Value* hor = par.find("Time horizon (min)");
  double minutes = 0;
  if (hor) minutes = hor->num;
  else {
    hor = par.find("Time (h)");
    if (!hor) hor = par.find("Time horizon (h)");
    if (!hor) throw std::runtime_error("missing time horizon");
    minutes = hor->num * 60;
  }
  if (step <= 0 || 60 % step) throw std::runtime_error("unsupported time step");
  const int per_hour = 60 / step;
  const int T = I.T = int(std::lround(minutes)) / step;
  I.curtail_cost = series(par.find("Power balance penalty ($/MW)"), T, 1000.0);

  for (const char* sec : {"Storage units", "Price-sensitive loads", "Interfaces"})
    if (auto* v = root.find(sec); v && !v->obj.empty()) throw std::runtime_error(std::string("unsupported section: ") + sec);

  std::unordered_map<std::string, int> bus_id;
  I.demand.assign(T, 0);
  for (auto& [name, b] : root.at("Buses").obj) {
    bus_id[name] = I.nbus++;
    I.bus_names.push_back(name);
    auto l = series(&b.at("Load (MW)"), T, 0);
    for (int t = 0; t < T; ++t) I.demand[t] += l[t];
    I.load.insert(I.load.end(), l.begin(), l.end());
  }

  I.reserve.assign(T, 0);
  if (auto* rs = root.find("Reserves")) {
    if (rs->obj.size() > 1) throw std::runtime_error("only one reserve product is supported");
    for (auto& [name, r] : rs->obj) {
      if (lower(r.at("Type").str) != "spinning") throw std::runtime_error("only spinning reserve is supported");
      I.reserve_name = name;
      I.reserve = series(&r.at("Amount (MW)"), T, 0);
      if (number(r.find("Shortfall penalty ($/MW)"), -1) >= 0) throw std::runtime_error("reserve shortfall at a penalty is not supported");
    }
  }

  for (auto& [name, d] : root.at("Generators").obj) {
    if (auto* ty = d.find("Type"); ty && lower(ty->str) != "thermal")
      throw std::runtime_error("only thermal generators are supported: " + name);
    Unit g;
    g.name = name;
    g.bus = bus_id.at(d.at("Bus").str);
    const auto& mw = d.at("Production cost curve (MW)").arr;
    const auto& cu = d.at("Production cost curve ($)").arr;
    const int P = int(mw.size());
    if (P == 0 || cu.size() != mw.size()) throw std::runtime_error("bad cost curve: " + name);
    std::vector<std::vector<double>> m(P), c(P);
    for (int k = 0; k < P; ++k) m[k] = series(&mw[k], T, 0), c[k] = series(&cu[k], T, 0);
    g.K = P - 1;
    g.pmin = m[0];
    g.c0 = c[0];
    g.cap.resize(T);
    g.seg_mw.resize(size_t(T) * g.K);
    g.seg_cost.resize(size_t(T) * g.K);
    for (int t = 0; t < T; ++t) {
      double cap = std::max(m[P - 1][t], 0.0) - std::max(m[0][t], 0.0);
      g.cap[t] = cap < 1e-7 ? 0 : cap;
      double prev = -kInf;
      for (int k = 0; k < g.K; ++k) {
        double w = m[k + 1][t] - m[k][t];
        double s = w == 0 ? 0 : (c[k + 1][t] - c[k][t]) / w;
        if (s < prev - 1e-5) s = prev;  // same repair rule as UnitCommitment.jl
        s = std::max(s, prev);          // remove round-off non-convexity
        if (w == 0) s = prev == -kInf ? 0 : prev;
        g.seg_mw[size_t(t) * g.K + k] = w;
        g.seg_cost[size_t(t) * g.K + k] = s;
        prev = w == 0 && k == 0 ? -kInf : s;
      }
    }
    g.min_up = std::max(1, int(number(d.find("Minimum uptime (h)"), 1)) * per_hour);
    g.min_down = std::max(1, int(number(d.find("Minimum downtime (h)"), 1)) * per_hour);
    auto* de = d.find("Startup delays (h)");
    auto* sc = d.find("Startup costs ($)");
    if (de) for (auto& v : de->arr) g.su_delay.push_back(int(v.num) * per_hour);
    else g.su_delay = {per_hour};
    if (sc) for (auto& v : sc->arr) g.su_cost.push_back(v.num);
    g.su_cost.resize(g.su_delay.size(), g.su_cost.empty() ? 0.0 : g.su_cost.back());
    for (size_t s = 1; s < g.su_delay.size(); ++s) {
      g.su_delay[s] = std::max(g.su_delay[s], g.su_delay[s - 1] + 1);
      g.su_cost[s] = std::max(g.su_cost[s], g.su_cost[s - 1]);
    }
    if (auto* re = d.find("Reserve eligibility")) g.reserve = !re->arr.empty();
    g.init_power = d.at("Initial power (MW)").num;
    g.init_status = int(std::lround(d.at("Initial status (h)").num * per_hour));
    if (g.init_status == 0) throw std::runtime_error("invalid initial status: " + name);
    auto mr = series(d.find("Must run?"), T, 0);
    g.must_run = mr[0] != 0;
    for (double v : mr) if ((v != 0) != g.must_run) throw std::runtime_error("partial must-run: " + name);
    g.fixed.assign(T, g.must_run ? 1 : -1);
    if (auto* cs = d.find("Commitment status"); cs && cs->kind == Value::Array)
      for (int t = 0; t < T; ++t)
        if (cs->arr[t].kind != Value::Null) g.fixed[t] = cs->arr[t].num != 0;
    double SU = number(d.find("Startup limit (MW)"), 1e6);
    for (double p : g.pmin) SU = std::max(SU, p);  // repair rule
    derive_limits(g, T, number(d.find("Ramp up limit (MW)"), 1e6), number(d.find("Ramp down limit (MW)"), 1e6), SU,
                  number(d.find("Shutdown limit (MW)"), 1e6));
    I.units.push_back(std::move(g));
  }

  if (auto* ls = root.find("Transmission lines")) {
    std::unordered_map<std::string, int> line_id;
    for (auto& [name, d] : ls->obj) {
      Line l;
      l.name = name;
      l.from = bus_id.at(d.at("Source bus").str);
      l.to = bus_id.at(d.at("Target bus").str);
      l.susceptance = d.at("Susceptance (S)").num;
      l.normal = series(d.find("Normal flow limit (MW)"), T, 1e8);
      l.emergency = series(d.find("Emergency flow limit (MW)"), T, 1e8);
      l.penalty = series(d.find("Flow limit penalty ($/MW)"), T, 5000.0);
      line_id[name] = int(I.lines.size());
      I.lines.push_back(std::move(l));
    }
    if (auto* cs = root.find("Contingencies"))
      for (auto& [name, c] : cs->obj) {
        if (auto* u = c.find("Affected units"); u && !u->arr.empty())
          throw std::runtime_error("generator contingencies are not supported");
        auto* a = c.find("Affected lines");
        if (!a || a->arr.size() != 1) throw std::runtime_error("only single-line contingencies are supported: " + name);
        I.outages.push_back(line_id.at(a->arr[0].str));
      }
  }
  find_twins(I);
  return I;
}

}  // namespace uc
