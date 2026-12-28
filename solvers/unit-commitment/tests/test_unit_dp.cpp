// Checks the single-unit DP against brute force on small random units with integer data.
// With integer data the optimal dispatch is attained at integer points (difference constraints),
// so enumeration over commitments and an integer grid is exact.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "engine.hpp"
#include "unit_dp.hpp"

using namespace uc;

namespace {

// Extra rows with their multipliers.
struct Priced {
  std::vector<Row> rows;
  std::vector<double> pi;
  // Part of the coefficients that depends on the commitment only, written out from the definition.
  double fixed_part(const Unit& g, int T, const std::vector<char>& u) const {
    double v = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const Row& r = rows[i];
      if (!u[r.t]) continue;
      v -= pi[i] * r.alpha[0];
      int a = r.t, b = r.t;  // the run around t
      while (a > 0 && u[a - 1]) --a;
      while (b + 1 < T && u[b + 1]) ++b;
      const int on = r.t - a + 1, left = b - r.t + 1;
      if (!(a == 0 && g.init_on()) && on <= g.edge_up) v -= pi[i] * r.start[on - 1];
      if (b + 1 < T && left <= g.edge_down) v -= pi[i] * r.stop[left - 1];
    }
    return v;
  }
};

// Best dispatch value for a fixed commitment: DP over (x, q) on the integer grid.
double brute_dispatch(const Unit& g, int T, const std::vector<char>& u, const std::vector<double>& lam, const std::vector<double>& mu,
                      const Priced& P) {
  const int M = 13;
  std::vector<double> f(M * M, kInf), h;
  auto cost = [&](int t, int x, int q) {
    double c = g.c0[t] - lam[t] * (g.pmin[t] + x) - mu[t] * (q - x), r = x;
    std::vector<std::pair<double, double>> seg;  // the cheapest segments first, as the rows price them
    for (int k = 0; k < g.K; ++k) {
      double s = g.seg_cost[t * g.K + k];
      for (size_t i = 0; i < P.rows.size(); ++i) if (P.rows[i].t == t && k >= P.rows[i].m[0]) s -= P.pi[i] * P.rows[i].beta[0];
      seg.push_back({s, g.seg_mw[t * g.K + k]});
    }
    std::sort(seg.begin(), seg.end());
    for (auto [s, width] : seg) {
      double w = std::min(r, width);
      c += w * s, r -= w;
    }
    return c;
  };
  double done = 0;
  bool live = false;
  if (g.init_on()) {
    if (!u[0]) { if (!g.can_stop_at_0) return kInf; }
    else live = true;
  }
  for (int t = 0; t < T; ++t) {
    if (!u[t]) {
      if (t && u[t - 1]) {
        double b = kInf;
        for (int x = 0; x < M; ++x)
          for (int q = x; q < M; ++q)
            if (x <= g.stop_x[t - 1] && q <= g.stop_q[t - 1]) b = std::min(b, f[x * M + q]);
        if (b >= kInf) return kInf;
        done = b;
      }
      continue;
    }
    bool prev = t ? u[t - 1] : g.init_on();
    h.assign(M * M, kInf);
    for (int x = 0; x <= g.cap[t]; ++x)
      for (int q = x; q <= (g.reserve ? g.cap[t] : x); ++q) {
        double b = kInf;
        if (!prev) { if (q <= g.start_q[t]) b = done; }
        else if (t == 0) { if (live && q <= g.x0 + g.ru[0] && g.x0 <= x + g.rd[0]) b = 0; }
        else
          for (int x1 = 0; x1 < M; ++x1)
            for (int q1 = x1; q1 < M; ++q1)
              if (q <= x1 + g.ru[t] && q1 <= x + g.rd[t]) b = std::min(b, f[x1 * M + q1]);
        if (b < kInf) h[x * M + q] = b + cost(t, x, q);
      }
    f = h;
  }
  return u[T - 1] ? *std::min_element(f.begin(), f.end()) : done;
}

double brute(const Unit& g, int T, const std::vector<double>& lam, const std::vector<double>& mu, const Priced& P = {}) {
  double best = kInf;
  std::vector<char> u(T);
  for (int m = 0; m < (1 << T); ++m) {
    for (int t = 0; t < T; ++t) u[t] = m >> t & 1;
    bool ok = true;
    double su = 0;
    int since = g.init_on() ? -g.init_status : g.init_status;  // period of last switch
    bool prev = g.init_on();
    for (int t = 0; t < T && ok; ++t) {
      if (g.fixed[t] >= 0 && u[t] != g.fixed[t]) ok = false;
      if (u[t] != prev) {
        if (prev && t - since < g.min_up) ok = false;
        if (!prev) {
          if (t - since < g.min_down) ok = false;
          su += g.startup_cost(t - since);
        }
        since = t, prev = u[t];
      }
    }
    if (!ok) continue;
    double d = brute_dispatch(g, T, u, lam, mu, P);
    if (d < kInf) best = std::min(best, d + su + P.fixed_part(g, T, u));
  }
  return best;
}

}  // namespace

int main() {
  std::mt19937 rng(7);
  auto R = [&](int a, int b) { return int(std::uniform_int_distribution<int>(a, b)(rng)); };
  UnitDP dp;
  int bad = 0, relaxed = 0, n = 0, inf = 0, edges = 0; int relaxed_rows = 0, left = 0;
  double worst = 0;
  for (int it = 0; it < 4000; ++it) {
    const int T = R(3, 7);
    Unit g;
    g.K = R(1, 3);
    int pmin = R(0, 4), cap = 0;
    std::vector<int> w(g.K), c(g.K);
    for (int k = 0; k < g.K; ++k) w[k] = R(1, 4), c[k] = (k ? c[k - 1] : 0) + R(0, 6), cap += w[k];
    g.pmin.assign(T, pmin), g.cap.assign(T, cap), g.c0.assign(T, R(0, 40));
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < g.K; ++k) g.seg_mw.push_back(w[k]), g.seg_cost.push_back(c[k]);
    g.min_up = R(1, 3), g.min_down = R(1, 3);
    int S = R(1, 3), d = g.min_down;
    double sc = R(0, 30);
    for (int s = 0; s < S; ++s) g.su_delay.push_back(d), g.su_cost.push_back(sc), d += R(1, 2), sc += R(0, 20);
    const bool ramps = R(0, 3) > 0;
    int RU = ramps ? R(1, 8) : 99, RD = ramps ? R(1, 8) : 99, SU = pmin + (ramps ? R(0, 8) : 99), SD = pmin + (ramps ? R(-1, 8) : 99);
    g.reserve = R(0, 1);
    g.init_status = R(0, 1) ? R(1, 4) : -R(1, 4);
    if (g.init_on()) g.init_power = pmin + R(0, cap);
    g.fixed.assign(T, -1);
    if (R(0, 3) == 0) g.fixed[R(0, T - 1)] = (signed char)R(0, 1);
    // Same derivation as in the reader (pmin is constant here).
    double pmax = pmin + cap;
    for (int t = 0; t < T; ++t) {
      g.ru.push_back(RU), g.rd.push_back(RD);
      double sq = cap - std::max(0.0, pmax - SU);
      g.start_q.push_back(t ? std::min(sq, double(RU)) : sq);
      g.stop_x.push_back(cap - std::max(0.0, pmax - SD));
      g.stop_q.push_back(std::min(cap, RD));
    }
    g.scalar = !ramps;
    if (g.init_on()) {
      g.x0 = g.init_power - pmin;
      g.can_stop_at_0 = g.init_power <= SD && g.x0 <= RD;
      g.first_off = std::max(0, g.min_up - g.init_status);
    } else g.first_on = std::max(0, g.min_down + g.init_status);
    derive_tables(g, T);
    std::vector<double> lam(T), mu(T);
    // Reserve that is short has a price far above that of power.
    const int most = it % 3 ? 6 : 60;
    for (int t = 0; t < T; ++t) lam[t] = R(0, 20), mu[t] = R(0, 2) ? 0 : R(0, most);
    Schedule s;
    std::vector<double> theta(T, 1.0);
    double v = dp.solve_exact(g, 0, T, g.fixed.data(), lam.data(), mu.data(), RowPrices(), theta.data(), s, 1e-6), b = brute(g, T, lam, mu);
    ++n;
    if (b >= kInf || v >= kInf) {
      inf += b >= kInf;
      if ((b >= kInf) != (v >= kInf) && !(v < kInf && b >= kInf)) ++bad, std::printf("feasibility mismatch %g %g\n", v, b);
      continue;
    }
    // Value of the returned schedule, evaluated exactly, must lie in [brute, ...] and v <= brute.
    double a = schedule_cost(g, T, s);
    for (int t = 0; t < T; ++t) if (s.u[t]) a -= lam[t] * (pmin + s.x[t]) + mu[t] * (s.q[t] - s.x[t]);
    if (v > b + 1e-6 || a < b - 1e-6) ++bad, std::printf("case %d: dp %g brute %g schedule %g reserve %d ramps %d\n", it, v, b, a, g.reserve, ramps);
    if (!g.reserve && std::fabs(v - b) > 1e-6) ++bad, std::printf("case %d not exact: dp %g brute %g\n", it, v, b);
    if (v < b - 1e-5) ++relaxed, worst = std::max(worst, b - v), std::printf("case %d: exact pricing found %g instead of %g\n", it, v, b);

    // The same unit with random extra rows, through the engine's pricing and its column coefficients.
    Instance I;
    I.T = T, I.units = {g}, I.twin = {0}, I.kin = {{0}};
    I.demand.assign(T, 1), I.reserve.assign(T, 0), I.curtail_cost.assign(T, 1000);
    Engine e(I);
    Priced P;
    std::vector<double> pi(lam);
    pi.insert(pi.end(), mu.begin(), mu.end());
    for (int i = R(1, 4); i > 0; --i) {
      Row r;
      r.t = R(0, T - 1), r.alpha = {double(R(-9, 9))}, r.beta = {double(R(-3, 3))}, r.m = {short(R(0, g.K))};
      r.start.resize(kEdge), r.stop.resize(kEdge);
      for (double& z : r.start) z = R(-9, 9);
      for (double& z : r.stop) z = R(-9, 9);
      P.rows.push_back(r), P.pi.push_back(R(0, 4)), pi.push_back(P.pi.back());
      e.add_row(r);
    }
    theta.assign(T, 1.0);
    double actual;
    RowPrices prices;
    prices.set(I, e.extra_rows(), pi);
    v = dp.solve_rows(g, 0, T, g.fixed.data(), lam.data(), mu.data(), prices, theta.data(), s, 8, 1e-6, &actual), b = brute(g, T, lam, mu, P);
    a = schedule_cost(g, T, s);
    Column col;
    col.s = std::make_shared<const Schedule>(s);
    for (int t = 0; t < T; ++t) if (s.u[t]) a -= lam[t] * (pmin + s.x[t]) + mu[t] * (s.q[t] - s.x[t]);
    for (size_t i = 0; i < P.rows.size(); ++i) a -= P.pi[i] * e.activity(0, int(i), col);
    edges += g.edge_up + g.edge_down > 0;
    if (v > b + 1e-6 || a < b - 1e-6 || std::fabs(a - actual) > 1e-6 || (!g.reserve && v < b - 1e-6))
      ++bad, std::printf("case %d with rows: dp %g brute %g schedule %g reported %g reserve %d edges %d %d\n", it, v, b, a, actual, g.reserve, g.edge_up, g.edge_down);
    theta.assign(T, 1.0);
    const double ex = dp.solve_exact(g, 0, T, g.fixed.data(), lam.data(), mu.data(), prices, theta.data(), s, 1e-6, &actual);
    if (ex > b + 1e-6 || ex < v - 1e-6 || actual < b - 1e-6) ++bad, std::printf("case %d with rows, exact: dp %g then %g brute %g reported %g\n", it, v, ex, b, actual);
    relaxed_rows += v < b - 1e-6;
    if (ex < b - 1e-5 || actual > b + 1e-5) ++left, std::printf("case %d with rows: exact pricing found [%g, %g] instead of %g\n", it, ex, actual, b);
  }
  std::printf("with rows: a strict relaxation in %d cases, after branching in %d\n", relaxed_rows, left);
  std::printf("%d cases, %d infeasible, %d failures, %d with a strict relaxation (worst %.3g), %d with start or stop coefficients\n", n, inf, bad, relaxed, worst, edges);
  return bad + relaxed + left != 0;
}
