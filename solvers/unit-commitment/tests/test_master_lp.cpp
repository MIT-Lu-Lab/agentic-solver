// Checks MasterLP on random problems through the optimality conditions of linear programming:
// primal feasibility, multipliers inside the box, no column with negative reduced cost, and equal
// primal and dual objectives. Every problem is modified and re-solved from the old basis a number
// of times: new columns, new rows, banned columns, other boxes, removed columns and rows. Some problems
// are large enough for the late updates of the inverse.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "master_lp.hpp"

using namespace uc;

int main() {
  int failures = 0, solves = 0, rays = 0;
  long pivots = 0;
  for (int seed = 0; seed < 440; ++seed) {
    const bool large = seed >= 400;
    std::mt19937 rng(seed);
    auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    auto pick = [&](int n) { return int(rng() % unsigned(n)); };
    const int N = large ? 100 + pick(60) : 1 + pick(25);
    int n = large ? 80 + pick(80) : 1 + pick(12);
    std::vector<std::vector<Column>> cols(N);
    std::vector<std::vector<double>> A(N);
    std::vector<double> rhs, lo, hi;
    auto entry = [&] { return pick(3) ? std::round(uni(-2, 10)) : 0.0; };
    auto add_column = [&](int g) {
      Column c;
      c.cost = std::round(uni(0, 100));
      cols[g].push_back(c);
      for (int i = 0; i < n; ++i) A[g].push_back(entry());
    };
    auto add_bounds = [&] { rhs.push_back(uni(0, 5.0 * N)), lo.push_back(pick(2) ? 0 : pick(4) ? -uni(0, 30) : uni(0, 20)), hi.push_back(std::max(lo.back(), 0.0) + uni(1, 40)); };
    for (int i = 0; i < n; ++i) add_bounds();
    for (int g = 0; g < N; ++g) for (int k = 1 + pick(6); k > 0; --k) add_column(g);
    std::vector<Aux> aux;
    for (int j = pick(4); j > 0; --j) {
      aux.push_back({uni(1, 30), 1e3, {{pick(n), 1.0}}});
      if (const int r = pick(n); r != aux.back().coef[0].first) aux.back().coef.push_back({r, pick(2) ? 1.0 : -uni(0, 1)});
    }
    MasterLP lp, other;
    auto view = [&] { return MasterLP::View{n, &cols, &A, &aux, rhs.data(), nullptr}; };
    for (int round = 0; round < 12; ++round) {
      if (round > 0 && pick(4) == 0) {               // hand the basis over to a new object
        const MasterLP::Basis b = lp.basis();
        std::vector<char> idle;
        for (int i = 0; i < n; ++i) idle.push_back(lp.can_drop_row(i));
        lp = MasterLP();
        lp.set_basis(view(), b);
        for (int i = 0; i < n; ++i)                  // it has to know which rows are in use before it is solved
          if (lp.can_drop_row(i) != bool(idle[size_t(i)])) { std::printf("seed %d round %d: row %d is in use but taken for idle\n", seed, round, i), ++failures; break; }
      }
      bool ok = lp.solve(view(), lo.data(), hi.data(), 1e-9, 100000);
      for (int k = 0; k < 50 && !lp.ray.empty(); ++k) {  // the box rules out what the auxiliary variables ask for
        ++rays;
        for (int i : lp.ray) lo[size_t(i)] -= 2 + std::fabs(lo[size_t(i)]), hi[size_t(i)] += 2 + std::fabs(hi[size_t(i)]);
        ok = lp.solve(view(), lo.data(), hi.data(), 1e-9, 100000);
      }
      lp.store(view());
      ++solves;
      if (pick(3) == 0) {                            // a copy that goes its own way must not disturb this one
        other = lp;
        std::vector<double> l = lo, h = hi;
        for (int i = 0; i < n; ++i) l[size_t(i)] -= uni(0, 5), h[size_t(i)] += uni(0, 5);
        other.solve(view(), l.data(), h.data(), 1e-9, 100000);
      }
      const char* why = ok ? nullptr : "not optimal";
      double primal = 0, dual = 0;
      std::vector<double> act(n, 0);
      for (int g = 0; g < N; ++g) {
        double sum = 0, best = kInf;
        for (size_t k = 0; k < cols[g].size(); ++k) {
          const Column& c = cols[g][k];
          double rc = c.cost;
          for (int i = 0; i < n; ++i) act[i] += c.theta * A[g][k * n + i], rc -= lp.pi[i] * A[g][k * n + i];
          if (c.theta < -1e-9) why = "negative weight";
          if (c.banned && c.theta > 1e-9) why = "weight on a banned column";
          sum += c.theta, primal += c.theta * c.cost;
          if (!c.banned) best = std::min(best, rc);
        }
        if (std::fabs(sum - 1) > 1e-8) why = "weights do not sum to one";
        dual += best;
      }
      for (size_t j = 0; j < aux.size(); ++j) {
        double rc = aux[j].cost;
        for (auto& [r, c] : aux[j].coef) act[r] += c * lp.aux_val[j], rc -= lp.pi[r] * c;
        if (lp.aux_val[j] < -1e-9 || rc < -1e-6) why = "auxiliary variable";
        primal += aux[j].cost * lp.aux_val[j];
      }
      for (int i = 0; i < n; ++i) {
        const double s = lp.slack[i];
        if (std::fabs(act[i] + s - rhs[i]) > 1e-7) why = "row not satisfied";
        if (lp.pi[i] < lo[i] - 1e-6 || lp.pi[i] > hi[i] + 1e-6) why = "multiplier outside the box";
        primal += s > 0 ? hi[i] * s : lo[i] * s, dual += lp.pi[i] * rhs[i];
      }
      if (std::fabs(primal - dual) > 1e-5 * (1 + std::fabs(primal))) why = "duality gap";
      if (why) {
        if (++failures <= 10) std::printf("seed %d round %d: %s (primal %.8g dual %.8g)\n", seed, round, why, primal, dual);
        break;
      }
      pivots += large ? lp.pivots : 0, lp.pivots = 0;
      switch (pick(6)) {
        case 0:
          for (int k = 0; k < (large ? 200 : 5); ++k) add_column(pick(N));
          break;
        case 4:                                      // columns that are not in use go
          for (int g = 0; g < N; ++g) {
            std::vector<int> map(cols[g].size(), -1);
            size_t m = 0;
            for (size_t k = 0; k < cols[g].size(); ++k) {
              if (!lp.is_basic(g, int(k)) && pick(2)) continue;
              if (m != k) cols[g][m] = cols[g][k], std::copy_n(A[g].begin() + long(k * n), n, A[g].begin() + long(m * n));
              map[k] = int(m++);
            }
            if (m == cols[g].size()) continue;
            cols[g].resize(m), A[g].resize(m * size_t(n));
            lp.columns_moved(g, map);
          }
          break;
        case 5: {                                    // rows that do not bind go
          std::vector<int> map(n, -1);
          int m = 0;
          for (int i = 0; i < n; ++i) {
            const bool used = std::any_of(aux.begin(), aux.end(), [&](const Aux& a) { return std::any_of(a.coef.begin(), a.coef.end(), [&](auto& c) { return c.first == i; }); });
            if (used || !lp.can_drop_row(i) || pick(2) || (m == 0 && i == n - 1)) map[i] = m++;
          }
          if (m == n) break;
          for (int g = 0; g < N; ++g) {
            std::vector<double> B;
            for (size_t k = 0; k < cols[g].size(); ++k) for (int i = 0; i < n; ++i) if (map[i] >= 0) B.push_back(A[g][k * n + i]);
            A[g].swap(B);
          }
          for (int i = 0; i < n; ++i) if (map[i] >= 0) rhs[map[i]] = rhs[i], lo[map[i]] = lo[i], hi[map[i]] = hi[i];
          for (Aux& a : aux) for (auto& c : a.coef) c.first = map[c.first];
          rhs.resize(m), lo.resize(m), hi.resize(m), n = m;
          lp.rows_removed(map);
          break;
        }
        case 1: {
          add_bounds();
          for (int g = 0; g < N; ++g) {
            std::vector<double> B;
            for (size_t k = 0; k < cols[g].size(); ++k) {
              B.insert(B.end(), A[g].begin() + long(k * n), A[g].begin() + long((k + 1) * n));
              B.push_back(entry());
            }
            A[g].swap(B);
          }
          ++n;
          lp.row_added(view());
          break;
        }
        case 2:
          for (int g = 0; g < N; ++g) {  // at least one column of every unit stays allowed
            for (auto& c : cols[g]) c.banned = pick(3) == 0;
            cols[g][pick(int(cols[g].size()))].banned = false;
          }
          break;
        default:
          for (int i = 0; i < n; ++i) lo[i] = pick(2) ? 0 : pick(4) ? -uni(0, 30) : uni(0, 20), hi[i] = std::max(lo[i], 0.0) + uni(1, 40);
      }
    }
  }
  std::printf("%d solves, %d of them unbounded at first, %d failures; %ld pivots on large problems\n", solves, rays, failures, pivots);
  return failures > 0;
}
