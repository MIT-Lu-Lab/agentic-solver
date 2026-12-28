// Checks Network on random grids against dense power flows. Line outages are simulated by taking the line
// out and solving again, so nothing but the thresholds of UnitCommitment.jl is shared with the code under test.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "network.hpp"

using namespace uc;

namespace {

// Flow in every line for an injection of 1 at bus b, taken out at the first bus; without line `out`.
// Returns false if the grid falls apart.
bool dense_flows(const Instance& I, int b, int out, std::vector<double>& flow) {
  const int n = I.nbus;
  std::vector<std::vector<double>> M(size_t(n), std::vector<double>(size_t(n) + 1, 0));
  for (int l = 0; l < int(I.lines.size()); ++l) {
    const Line& a = I.lines[l];
    if (l == out) continue;
    M[a.from][a.from] += a.susceptance, M[a.to][a.to] += a.susceptance, M[a.from][a.to] -= a.susceptance, M[a.to][a.from] -= a.susceptance;
  }
  M[b][n] += 1, M[0][n] -= 1;
  std::fill(M[0].begin(), M[0].end(), 0.0), M[0][0] = 1;  // the angle of the first bus is zero
  for (int c = 0; c < n; ++c) {
    int p = c;
    for (int r = c; r < n; ++r) if (std::fabs(M[r][c]) > std::fabs(M[p][c])) p = r;
    if (std::fabs(M[p][c]) < 1e-9) return false;
    std::swap(M[p], M[c]);
    for (int r = 0; r < n; ++r) {
      if (r == c || M[r][c] == 0) continue;
      const double f = M[r][c] / M[c][c];
      for (int k = c; k <= n; ++k) M[r][k] -= f * M[c][k];
    }
  }
  flow.assign(I.lines.size(), 0);
  for (int l = 0; l < int(I.lines.size()); ++l)
    if (const Line& a = I.lines[l]; l != out) flow[l] = a.susceptance * (M[a.from][n] / M[a.from][a.from] - M[a.to][n] / M[a.to][a.to]);
  return true;
}

}  // namespace

int main() {
  int failures = 0;
  long overloads = 0, contingent = 0;
  for (int seed = 0; seed < 200; ++seed) {
    std::mt19937 rng(seed);
    auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    auto pick = [&](int n) { return int(rng() % unsigned(n)); };
    Instance I;
    I.T = 1 + pick(seed % 5 ? 4 : 30), I.nbus = 2 + pick(14);
    const int B = I.nbus, T = I.T;
    auto connect = [&](int a, int b) {
      Line l;
      l.from = a, l.to = b, l.susceptance = uni(1, 50);
      for (int t = 0; t < T; ++t) l.normal.push_back(uni(5, 60)), l.emergency.push_back(l.normal.back() * uni(1, 1.3)), l.penalty.push_back(5000);
      I.lines.push_back(l);
    };
    for (int b = 1; b < B; ++b) connect(pick(b), b);
    for (int k = pick(2 * B); k > 0; --k) if (const int a = pick(B), b = pick(B); a != b) connect(a, b);  // parallel lines too
    const int L = int(I.lines.size());
    // Shift factors [L][B] and outage factors [L][L], dense.
    std::vector<std::vector<double>> isf(L, std::vector<double>(B, 0)), exact = isf, lodf(isf.size());
    std::vector<double> f, g, h;
    for (int b = 1; b < B; ++b) {
      dense_flows(I, b, -1, f);
      for (int l = 0; l < L; ++l) exact[l][b] = f[l], isf[l][b] = std::fabs(f[l]) < 0.005 ? 0 : f[l];
    }
    for (int c = 0; c < L; ++c) {
      // The transfer between the ends of the line, before and after it is lost.
      const int a = I.lines[c].from, b = I.lines[c].to;
      std::vector<double> before(L, 0), after(L, 0);
      bool ok = true;
      for (auto [bus, sign] : {std::pair{a, 1.0}, std::pair{b, -1.0}}) {
        if (bus == 0) continue;
        ok = ok && dense_flows(I, bus, c, h);
        for (int l = 0; ok && l < L; ++l) before[l] += sign * exact[l][bus], after[l] += sign * h[l];
      }
      if (!ok || pick(3) == 0) continue;
      I.outages.push_back(c);
      for (int l = 0; l < L; ++l) {
        const double v = l == c ? -1 : (after[l] - before[l]) / before[c];
        lodf[c].push_back(std::fabs(v) < 0.001 ? 0 : v);
      }
    }
    std::vector<double> inj(size_t(B) * T), over(size_t(L) * T);
    // Units at some of the buses. Injections differ from the loads there, and at a few others.
    for (int b = 0; b < B; ++b) if (pick(3) == 0) I.units.emplace_back(), I.units.back().bus = b;
    for (int b = 0; b < B; ++b) for (int t = 0; t < T; ++t) I.load.push_back(pick(3) ? uni(-10, 60) : 0);
    for (int b = 0; b < B; ++b) {
      const bool moves = seed % 2 || pick(4) == 0 || std::any_of(I.units.begin(), I.units.end(), [&](const Unit& u) { return u.bus == b; });
      for (int t = 0; t < T; ++t) inj[size_t(b) * T + t] = moves ? uni(-60, 60) : -I.load[size_t(b) * T + t];
    }
    for (double& v : over) v = pick(3) ? 0 : uni(0, 20);
    const Network net(I, nullptr);
    std::vector<double> worst(size_t(L) * T, 0);
    for (int t = 0; t < T; ++t) {
      f.assign(size_t(L), 0);
      for (int l = 0; l < L; ++l) for (int b = 0; b < B; ++b) f[l] += isf[l][b] * inj[size_t(b) * T + t];
      for (int l = 0; l < L; ++l) {
        double& w = worst[size_t(l) * T + t];
        const double o = over[size_t(l) * T + t];
        w = std::max(w, std::fabs(f[l]) - I.lines[l].normal[t] - o);
        for (int c : I.outages) if (c != l) w = std::max(w, std::fabs(f[l] + lodf[c][l] * f[c]) - I.lines[l].emergency[t] - o);
      }
    }
    int expected = 0, bad = 0;
    for (double w : worst) expected += w > 1e-6;
    const auto found = net.overloads(inj.data(), over.data(), 1e-6, 1 << 20, nullptr);
    for (const Violation& v : found) {
      const size_t i = size_t(v.line) * T + v.t;
      bad += std::fabs(v.amount - worst[i]) > 1e-6;
      // The flow in this state from factors() has to exceed the limit by the same amount.
      net.factors(v.line, v.outage, g);
      double flow = 0;
      for (int b = 0; b < B; ++b) flow += g[b] * inj[size_t(b) * T + v.t];
      const Line& l = I.lines[v.line];
      bad += std::fabs(v.sign * flow - (v.outage < 0 ? l.normal : l.emergency)[v.t] - over[i] - v.amount) > 1e-6;
      contingent += v.outage >= 0;
    }
    overloads += expected;
    if (bad || int(found.size()) != expected) ++failures, std::printf("seed %d: %zu overloads, expected %d, %d wrong\n", seed, found.size(), expected, bad);
  }
  std::printf("%ld overloads, %ld of them after an outage, %d failures\n", overloads, contingent, failures);
  return failures > 0 || overloads == 0;
}
