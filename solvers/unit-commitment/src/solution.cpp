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

#include "solution.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace uc {
namespace {

struct Range { double lo, hi; };

// Interval in which x[t] may move while the neighboring outputs stay fixed.
Range window(const Unit& g, int T, const unsigned char* u, const double* x, int t) {
  Range r{0, g.cap[t]};
  const bool prev = t ? u[t - 1] : g.init_on();
  if (!prev) r.hi = std::min(r.hi, g.start_q[t]);
  else {
    const double xp = t ? x[t - 1] : g.x0;
    r.hi = std::min(r.hi, xp + g.ru[t]), r.lo = std::max(r.lo, xp - g.rd[t]);
  }
  if (t + 1 < T) {
    if (u[t + 1]) r.hi = std::min(r.hi, x[t + 1] + g.rd[t + 1]), r.lo = std::max(r.lo, x[t + 1] - g.ru[t + 1]);
    else r.hi = std::min({r.hi, g.stop_x[t], g.stop_q[t]});
  }
  return r;
}

double q_limit(const Unit& g, int T, const unsigned char* u, const double* x, int t) {
  const bool prev = t ? u[t - 1] : g.init_on();
  double q = std::min(g.cap[t], prev ? (t ? x[t - 1] : g.x0) + g.ru[t] : g.start_q[t]);
  if (t + 1 < T) q = std::min(q, u[t + 1] ? x[t + 1] + g.rd[t + 1] : g.stop_q[t]);
  return std::max(q, x[t]);
}

double marginal(const Unit& g, int t, double x, bool up) {
  double pos = 0;
  for (int k = 0; k < g.K; ++k) {
    pos += g.seg_mw[size_t(t) * g.K + k];
    if (up ? x < pos - 1e-9 : x <= pos + 1e-9) return g.seg_cost[size_t(t) * g.K + k];
  }
  return g.K ? g.seg_cost[size_t(t) * g.K + g.K - 1] : 0;
}

double seg_room(const Unit& g, int t, double x, bool up) {  // distance to the next breakpoint
  double pos = 0;
  for (int k = 0; k < g.K; ++k) {
    const double prev = pos;
    pos += g.seg_mw[size_t(t) * g.K + k];
    if (up ? x < pos - 1e-9 : x <= pos + 1e-9) return up ? pos - x : x - prev;
  }
  return up ? 0 : x;
}

}  // namespace

// The data of a unit lies together, that of a period does not: all loops below go through the units one by one.
double true_cost(const Instance& I, const Solution& s, Crew* crew) {
  const int T = I.T;
  double c = sum_up(crew, int(I.units.size()), 32, 1, [&](int g, double* sum, int) {
    *sum += schedule_cost(I.units[g], T, s.u.data() + size_t(g) * T, s.x.data() + size_t(g) * T);
  })[0];
  for (int t = 0; t < T; ++t) c += I.curtail_cost[t] * s.curtail[t];
  if (!s.overflow.empty()) for (size_t l = 0; l < I.lines.size(); ++l) for (int t = 0; t < T; ++t) c += I.lines[l].penalty[t] * s.overflow[l * T + t];
  return c;
}

// Whatever the flows exceed is paid for.
static void pay_overflow(const Instance& I, const Network& net, Crew* crew, Solution& s) {
  s.overflow.assign(I.lines.size() * I.T, 0);
  for (const Violation& v : net.overloads(injections(I, s).data(), nullptr, 0, int(I.lines.size()), crew)) s.overflow[size_t(v.line) * I.T + v.t] = v.amount;
}

Solution extract(const Engine& e) {
  const Instance& I = e.I;
  const int T = e.T, N = e.N;
  Solution s;
  s.u.assign(size_t(N) * T, 0);
  s.x.assign(size_t(N) * T, 0);
  s.q.assign(size_t(N) * T, 0);
  s.curtail.assign(T, 0);
  for (int g = 0; g < N; ++g) {
    double *x = s.x.data() + size_t(g) * T;
    unsigned char* u = s.u.data() + size_t(g) * T;
    for (auto& c : e.cols[g]) {
      if (c.theta <= 0) continue;
      for (int t = 0; t < T; ++t) x[t] += c.theta * c.s->x[t], u[t] |= c.s->u[t];
    }
    for (int t = 0; t < T; ++t) if (const int f = e.fix[size_t(g) * T + t]; f >= 0) u[t] = (unsigned char)f;
  }
  if (e.network) s.bus_curtail = e.bus_curtailments();
  for (int t = 0; t < T; ++t) {
    // The master may curtail load although units have room left, to keep them as reserve.
    if (!s.bus_curtail.empty()) {
      for (int b = 0; b < I.nbus; ++b) {
        double& c = s.bus_curtail[size_t(b) * T + t];
        c = std::min(c, std::max(0.0, I.load[size_t(b) * T + t])), s.curtail[t] += c;
      }
    } else if (const int a = e.curtail_aux(t); a >= 0) s.curtail[t] = std::clamp(e.aux_val[a], 0.0, I.demand[t]);
    double d = I.demand[t] - s.curtail[t];
    for (int g = 0; g < N; ++g)
      if (s.u[size_t(g) * T + t]) d -= I.units[g].pmin[t] + s.x[size_t(g) * T + t];
    // d > 0: short of power, d < 0: surplus. Move the cheapest units within their windows.
    for (int guard = 0; guard < 4 * N && std::fabs(d) > 1e-10; ++guard) {
      const bool up = d > 0;
      int best = -1;
      double bc = up ? I.curtail_cost[t] : -kInf, room = 0;
      for (int g = 0; g < N; ++g) {
        const Unit& w = I.units[g];
        const unsigned char* u = s.u.data() + size_t(g) * T;
        const double* x = s.x.data() + size_t(g) * T;
        if (!u[t] || w.cap[t] <= 0) continue;
        const double mc = marginal(w, t, x[t], up);
        if (up ? mc >= bc : mc <= bc) continue;
        const Range r = window(w, T, u, x, t);
        const double can = std::min(up ? r.hi - x[t] : x[t] - r.lo, seg_room(w, t, x[t], up));
        if (can > 1e-9) best = g, bc = mc, room = can;
      }
      if (best < 0) break;
      const double step = std::min(room, std::fabs(d));
      s.x[size_t(best) * T + t] += up ? step : -step;
      d += up ? -step : step;
    }
    if (d > 0) {
      s.curtail[t] += d;
      for (int b = 0; b < I.nbus && d > 0 && !s.bus_curtail.empty(); ++b) {
        double& c = s.bus_curtail[size_t(b) * T + t];
        const double m = std::clamp(I.load[size_t(b) * T + t] - c, 0.0, d);
        c += m, d -= m;
      }
      d = 0;
    }
    if (d < -1e-7) return s;  // surplus that cannot be removed
  }
  if (e.network) pay_overflow(I, *e.network, e.crew, s);
  return complete(I, std::move(s), e.crew);
}

std::vector<double> injections(const Instance& I, const Solution& s) {
  const int T = I.T;
  std::vector<double> p(size_t(I.nbus) * T);
  for (size_t i = 0; i < p.size(); ++i) p[i] = (s.bus_curtail.empty() ? 0 : s.bus_curtail[i]) - I.load[i];
  for (size_t g = 0; g < I.units.size(); ++g)
    for (int t = 0; t < T; ++t) if (s.u[g * T + t]) p[size_t(I.units[g].bus) * T + t] += I.units[g].pmin[t] + s.x[g * T + t];
  return p;
}

Solution complete(const Instance& I, Solution s, Crew* crew) {
  const int T = I.T, N = int(I.units.size());
  s.cost = kInf;
  s.q.resize(size_t(N) * T);
  const std::vector<double> have = sum_up(crew, N, 32, T, [&](int g, double* sum, int) {
    const Unit& w = I.units[g];
    const unsigned char* u = s.u.data() + size_t(g) * T;
    const double* x = s.x.data() + size_t(g) * T;
    double* q = s.q.data() + size_t(g) * T;
    for (int t = 0; t < T; ++t) q[t] = !u[t] ? 0 : w.reserve ? q_limit(w, T, u, x, t) : x[t], sum[t] += q[t] - x[t];
  });
  for (int t = 0; t < T; ++t) if (I.reserve[t] > 0 && have[t] < I.reserve[t] - 1e-6) return s;
  s.cost = true_cost(I, s, crew);
  return s;
}

Solution from_dispatch(const Instance& I, const std::vector<unsigned char>& u, const std::vector<double>& x, const Network* net,
                       Crew* crew) {
  Solution s;
  s.u = u, s.x = x;
  s.curtail = I.demand;
  const std::vector<double> power = sum_up(crew, int(I.units.size()), 32, I.T, [&](int g, double* sum, int) {
    for (int t = 0; t < I.T; ++t) if (const size_t i = size_t(g) * I.T + t; u[i]) sum[t] += I.units[g].pmin[t] + x[i];
  });
  for (int t = 0; t < I.T; ++t) s.curtail[t] -= power[t];
  for (double& c : s.curtail) {
    if (c < -1e-7) return s;
    c = std::max(c, 0.0);
  }
  if (net && !net->empty()) {
    s.bus_curtail.assign(I.load.size(), 0);
    for (int t = 0; t < I.T; ++t) {
      if (s.curtail[t] <= 0) continue;
      double total = 0;
      for (int b = 0; b < I.nbus; ++b) total += std::max(0.0, I.load[size_t(b) * I.T + t]);
      for (int b = 0; b < I.nbus; ++b) s.bus_curtail[size_t(b) * I.T + t] = std::max(0.0, I.load[size_t(b) * I.T + t]) * s.curtail[t] / total;
    }
    pay_overflow(I, *net, crew, s);
  }
  return complete(I, std::move(s), crew);
}

double max_violation(const Instance& I, const Solution& s, const Network* net, std::string* what, Crew* crew) {
  const int T = I.T, N = int(I.units.size());
  struct Worst { double v = 0; const char* name = ""; int g = -1, t = 0; };
  std::vector<Worst> found(crew ? size_t(crew->size()) : 1);  // by the members of the crew
  const std::vector<double> sums = sum_up(crew, N, 32, 2 * T, [&](int g, double* sum, int member) {
    Worst worst;
    auto need = [&](double v, const char* name, int t) { if (v > worst.v) worst = {v, name, g, t}; };  // v <= 0 required
    const Unit& w = I.units[g];
    const unsigned char* u = s.u.data() + size_t(g) * T;
    const double *x = s.x.data() + size_t(g) * T, *q = s.q.data() + size_t(g) * T;
    bool prev = w.init_on();
    int since = prev ? -w.init_status : w.init_status;
    for (int t = 0; t < T; ++t) {
      if (w.fixed[t] >= 0 && u[t] != w.fixed[t]) need(1e6, "fixed commitment", t);
      if (u[t] != prev) {
        if (t - since < (prev ? w.min_up : w.min_down)) need(1e6, prev ? "min up" : "min down", t);
        if (t == 0 && prev && !w.can_stop_at_0) need(1e6, "initial shutdown", t);
      }
      if (u[t]) {
        need(-x[t], "min power", t);
        need(x[t] - q[t], "reserve sign", t);
        need(q[t] - w.cap[t], "max power", t);
        if (!prev) need(q[t] - w.start_q[t], "startup limit", t);
        else {
          need(q[t] - (t ? x[t - 1] : w.x0) - w.ru[t], "ramp up", t);
          need((t ? q[t - 1] : w.x0) - x[t] - w.rd[t], "ramp down", t);
        }
        if (!w.reserve) need(q[t] - x[t], "reserve eligibility", t);
        sum[t] += w.pmin[t] + x[t], sum[T + t] += q[t] - x[t];
      } else {
        need(std::fabs(x[t]) + std::fabs(q[t]), "power while off", t);
        if (prev && t > 0) need(x[t - 1] - w.stop_x[t - 1], "shutdown limit", t), need(q[t - 1] - w.stop_q[t - 1], "shutdown ramp", t);
      }
      if (u[t] != prev) since = t, prev = u[t];
    }
    if (worst.v > found[size_t(member)].v) found[size_t(member)] = worst;
  });
  Worst worst;
  for (const Worst& f : found) if (f.v > worst.v) worst = f;
  auto need = [&](double v, const char* name, int t) { if (v > worst.v) worst = {v, name, -1, t}; };
  for (int t = 0; t < T; ++t) {
    need(std::fabs(sums[size_t(t)] + s.curtail[t] - I.demand[t]), "balance", t);
    if (!s.bus_curtail.empty()) {
      double sum = 0;
      for (int b = 0; b < I.nbus; ++b) {
        const double c = s.bus_curtail[size_t(b) * T + t];
        need(std::max(-c, c - std::max(0.0, I.load[size_t(b) * T + t])), "curtailment at a bus", t), sum += c;
      }
      need(std::fabs(sum - s.curtail[t]), "curtailment", t);
    }
    need(-s.curtail[t], "curtail sign", t);
    need(s.curtail[t] - I.demand[t], "curtail limit", t);
    need(I.reserve[t] - sums[size_t(T + t)], "reserve", t);
  }
  if (net && !net->empty())
    for (const Violation& v : net->overloads(injections(I, s).data(), s.overflow.empty() ? nullptr : s.overflow.data(), 0, 1, crew)) need(v.amount, "line limit", v.t);
  need(std::fabs(true_cost(I, s, crew) - s.cost) / std::max(1.0, std::fabs(s.cost)), "cost", 0);
  if (what && worst.v > 0) *what = std::string(worst.name) + " " + (worst.g >= 0 ? I.units[worst.g].name : "system") + " t=" + std::to_string(worst.t);
  return worst.v;
}

void write_solution(const Instance& I, const Solution& s, const char* file) {
  const int T = I.T, N = int(I.units.size());
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(file, "w"), std::fclose);
  if (!f) throw std::runtime_error(std::string("cannot write ") + file);
  bool first = true;
  auto quoted = [&](const std::string& t) {
    std::fputc('"', f.get());
    for (char c : t) { if (c == '"' || c == '\\') std::fputc('\\', f.get()); std::fputc(c, f.get()); }
    std::fputc('"', f.get());
  };
  auto key = [&](const char* name) { std::fprintf(f.get(), "%s\n\"%s\": {", first ? "{" : ",", name), first = false; };
  auto series = [&](const std::string& name, bool last, auto value) {
    quoted(name), std::fputs(": [", f.get());
    for (int t = 0; t < T; ++t) std::fprintf(f.get(), "%s%.17g", t ? ", " : "", double(value(t)));
    std::fputs(last ? "]" : "],\n", f.get());
  };
  auto units = [&](const char* name, auto value) {
    key(name);
    for (int g = 0; g < N; ++g) series(I.units[g].name, g + 1 == N, [&](int t) { return value(g, t); });
    std::fputs("}", f.get());
  };
  auto on = [&](int g, int t) { return t < 0 ? I.units[g].init_on() : s.u[size_t(g) * T + t] != 0; };
  auto x = [&](int g, int t) { return s.x[size_t(g) * T + t]; };
  units("Thermal production (MW)", [&](int g, int t) { return on(g, t) ? I.units[g].pmin[t] + x(g, t) : 0; });
  units("Thermal production cost ($)", [&](int g, int t) {
    const Unit& u = I.units[g];
    double c = on(g, t) ? u.c0[t] : 0, r = on(g, t) ? x(g, t) : 0;
    for (int k = 0; k < u.K && r > 0; ++k) {
      const double m = std::min(r, u.seg_mw[size_t(t) * u.K + k]);
      c += m * u.seg_cost[size_t(t) * u.K + k], r -= m;
    }
    return c;
  });
  units("Startup cost ($)", [&](int g, int t) {
    if (!on(g, t) || on(g, t - 1)) return 0.0;
    int k = t - 1;
    while (k >= 0 && !on(g, k)) --k;
    return I.units[g].startup_cost(k >= 0 || I.units[g].init_on() ? t - k - 1 : t - I.units[g].init_status);
  });
  units("Is on", [&](int g, int t) { return on(g, t); });
  units("Switch on", [&](int g, int t) { return on(g, t) && !on(g, t - 1); });
  units("Switch off", [&](int g, int t) { return !on(g, t) && on(g, t - 1); });
  // Without line limits the location of curtailment is free: take it from the first buses.
  std::vector<double> cut = s.bus_curtail;
  if (cut.empty()) {
    cut.assign(size_t(I.nbus) * T, 0);
    for (int t = 0; t < T; ++t) {
      double left = s.curtail[t];
      for (int b = 0; b < I.nbus && left > 0; ++b) {
        const double m = std::min(left, std::max(I.load[size_t(b) * T + t], 0.0));
        cut[size_t(b) * T + t] = m, left -= m;
      }
    }
  }
  Solution placed = s;
  placed.bus_curtail = cut;
  const std::vector<double> inj = injections(I, placed);
  key("Net injection (MW)");
  for (int b = 0; b < I.nbus; ++b) series(I.bus_names[b], b + 1 == I.nbus, [&](int t) { return inj[size_t(b) * T + t]; });
  std::fputs("}", f.get());
  key("Load curtail (MW)");
  for (int b = 0; b < I.nbus; ++b) series(I.bus_names[b], b + 1 == I.nbus, [&](int t) { return cut[size_t(b) * T + t]; });
  std::fputs("}", f.get());
  if (!I.lines.empty()) {
    key("Line overflow (MW)");
    for (size_t l = 0; l < I.lines.size(); ++l)
      series(I.lines[l].name, l + 1 == I.lines.size(), [&](int t) { return s.overflow.empty() ? 0.0 : s.overflow[l * T + t]; });
    std::fputs("}", f.get());
  }
  // Reserve: what the units can provide, scaled down to the requirement.
  std::vector<double> scale(T, 0);
  for (int t = 0; t < T; ++t) {
    double have = 0;
    for (int g = 0; g < N; ++g) if (on(g, t)) have += s.q[size_t(g) * T + t] - x(g, t);
    if (I.reserve[t] > 0 && have > 0) scale[t] = std::min(1.0, I.reserve[t] / have);
  }
  key("Spinning reserve (MW)");
  if (!I.reserve_name.empty()) {
    quoted(I.reserve_name), std::fputs(": {", f.get());
    int last = -1;
    for (int g = 0; g < N; ++g) if (I.units[g].reserve) last = g;
    for (int g = 0; g < N; ++g)
      if (I.units[g].reserve) series(I.units[g].name, g == last, [&](int t) { return on(g, t) ? scale[t] * (s.q[size_t(g) * T + t] - x(g, t)) : 0; });
    std::fputs("}", f.get());
  }
  std::fputs("}", f.get());
  key("Spinning reserve shortfall (MW)");
  if (!I.reserve_name.empty()) series(I.reserve_name, true, [](int) { return 0; });
  std::fputs("}\n}\n", f.get());
}

}  // namespace uc
