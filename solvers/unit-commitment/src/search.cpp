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

#include "search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace uc {

int add_violated_limits(Engine& e, double tol, int per_period, std::vector<Violation>* limits) {
  int n = 0;
  for (const Violation& v : e.violated_limits(tol, per_period))
    if (e.add_limit(v)) {
      ++n;
      if (limits) limits->push_back(v);
    }
  return n;
}

Solution dispatch(Engine& e, const unsigned char* u, double tol, double cutoff, std::vector<Violation>* limits, bool exact) {
  for (size_t i = 0; i < e.fix.size(); ++i) e.fix[i] = (signed char)u[i];
  // The commitment satisfies all cuts, so they are of no use here, and the unit problems price some of them through a
  // relaxation.
  e.switch_off(exact);
  e.apply_fixings();
  EngineOptions o;
  o.max_iter = 60, o.tol = tol, o.primal_tol = 1e-3 * tol, o.cutoff = cutoff, o.exact = exact ? 0 : kInf;
  for (int round = 0; round < 20; ++round) {
    // Prices can have a long way to go if this commitment is short of power somewhere.
    for (int k = 0; k < 10 && !e.halted(); ++k) {
      if (const double b = e.solve(o); b >= cutoff || b >= kInf) return {};
      if (e.iterations < o.max_iter) break;
      if (k == 0) e.switch_off(true);
    }
    if (!add_violated_limits(e, exact ? 1e-7 : 1e-5, 5, limits)) break;
  }
  return extract(e);
}

std::vector<unsigned char> dive(Engine& e, const DiveOptions& opt) {
  const int T = e.T, N = e.N;
  EngineOptions o;
  // A few MW left open here would have to be curtailed in the end, at a thousand times the price.
  o.tol = opt.tol, o.primal_tol = 1e-4 * opt.tol, o.cutoff = opt.cutoff, o.max_iter = 10;
  std::vector<double> um(T);
  std::vector<unsigned char> u(size_t(N) * T);
  double level = e.bound;  // value of the relaxation when columns were last generated
  int backtracks = 0, stalled = 0;
  size_t fewest = size_t(-1);
  // Relaxation under the current fixings; false if they are infeasible or too expensive.
  auto resolve = [&] {
    e.apply_fixings();
    if (!e.ensure_columns()) return false;
    if (e.solve_columns() <= std::min(level + opt.slack, opt.cutoff)) return true;
    // A few steps are enough to see where the prices go, but the schedules have to meet the demand and
    // the reserve in the end.
    for (int k = 0; k == 0 || (k < 5 && e.repair_cost() > opt.slack); ++k) if (e.solve(o) >= opt.cutoff) return false;
    // Neither can they wait for the line limits the fixings run into.
    for (int k = 0; k < 5 && add_violated_limits(e, 1e-3, 3); ++k) if (e.solve(o) >= opt.cutoff) return false;
    level = std::max(level, e.model);
    return true;
  };
  struct Cell { double f; size_t i; signed char v; };
  std::vector<Cell> cells;
  std::vector<std::vector<signed char>> trail;  // fixings before each step
  while (!e.halted()) {
    cells.clear();
    for (int g = 0; g < N; ++g) {
      std::fill(um.begin(), um.end(), 0);
      for (auto& c : e.cols[g]) if (c.theta > 0) for (int t = 0; t < T; ++t) if (c.s->u[t]) um[t] += c.theta;
      for (int t = 0; t < T; ++t) {
        const size_t i = size_t(g) * T + t;
        u[i] = um[t] > 0.5;
        const double f = std::min(um[t], 1 - um[t]);
        if (e.fix[i] < 0 && f > 1e-6) cells.push_back({f, i, (signed char)(um[t] > 0.5)});
      }
    }
    if (opt.verbose) std::printf("  dive step %zu bound %.8g model %.8g fractional %zu backtracks %d rows %d pivots %ld lp %.2f dp %.2f\n", trail.size(), e.bound, e.model, cells.size(), backtracks, e.nrow(), e.lp().pivots, e.t_master, e.t_dp);
    if (cells.empty()) {
      if (!add_violated_limits(e, 1e-3, 3)) return u;
      if (e.solve(o) >= opt.cutoff) return {};
      continue;
    }
    std::sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) { return a.f < b.f; });
    size_t n = 0;
    while (n < cells.size() && (cells[n].v ? 1 - cells[n].f >= opt.up : cells[n].f <= opt.down)) ++n;
    n = std::max({n, size_t(opt.share * double(cells.size())), size_t(1)});
    // Where a fraction of a unit is missing, rounding down just moves it from one cell to the next, for
    // hundreds of steps. One unit more puts an end to that.
    if (cells.size() < fewest) fewest = cells.size(), stalled = 0;
    else if (opt.patience > 0 && ++stalled >= opt.patience) {
      fewest = cells.size(), stalled = 0;
      auto value = [](const Cell& c) { return c.v ? -1 : c.f; };
      const auto up = std::max_element(cells.begin(), cells.end(), [&](const Cell& a, const Cell& b) { return value(a) < value(b); });
      if (!up->v) std::swap(cells[0], *up), cells[0].v = 1, n = 1;
    }
    trail.push_back(e.fix);
    // Fix the n most decided cells. If that fails, try fewer, in the end the first one the other
    // way round, and then go back one step.
    while (true) {
      for (size_t k = 0; k < n; ++k) e.fix[cells[k].i] = cells[k].v;
      if (resolve()) break;
      if (++backtracks > opt.backtracks) return {};
      e.fix = trail.back();
      if (n > 1) { n = (n + 3) / 4; continue; }
      e.fix[cells[0].i] = !cells[0].v;
      if (resolve()) break;
      if (++backtracks > opt.backtracks || trail.size() < 2) return {};
      trail.pop_back();
      e.fix = trail.back();
      if (!resolve()) return {};
      trail.pop_back();
      break;
    }
  }
  return {};
}

}  // namespace uc
