// Checks that cuts hold for all schedules: solutions found without cuts (by dives), and optional ones
// from files in the format of UnitCommitment.jl, must satisfy every cut that is separated.
//   test_cuts INSTANCE[=SOLUTION]...          exit code 77 if an instance is missing
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

#include "cuts.hpp"
#include "json.hpp"
#include "network.hpp"
#include "search.hpp"

using namespace uc;

namespace {

std::vector<unsigned char> read_commitment(const Instance& I, const std::string& file) {
  std::ifstream f(file);
  std::stringstream s;
  s << f.rdbuf();
  const std::string text = s.str();
  const auto root = json::Parser(text).parse();
  std::vector<unsigned char> u;
  for (const Unit& g : I.units) for (int t = 0; t < I.T; ++t) u.push_back(root.at("Is on").at(g.name).arr[size_t(t)].num > 0.5);
  return u;
}

// What a solution contributes to an extra row of the engine.
double activity(const Engine& e, int row, const Solution& s, const std::vector<Column>& units) {
  const Instance& I = e.I;
  const Row& r = *e.extra_rows()[size_t(row)];
  double a = 0;
  for (int g = 0; g < e.N; ++g) a += e.activity(g, row, units[size_t(g)]);
  if (s.bus_curtail.empty()) a += r.curtail * s.curtail[size_t(r.t)];
  else for (int b = 0; b < I.nbus; ++b) a += r.curtailed_at(b) * s.bus_curtail[size_t(b) * I.T + r.t];
  if (!s.overflow.empty()) for (auto [l, c] : r.overflow) a += c * s.overflow[size_t(l) * I.T + r.t];
  return a;
}

int check(const std::string& name, const std::string& solution) {
  const Instance I = read_instance(name);
  const Network net(I, nullptr);
  Engine e(I);
  e.warm_up(15);
  EngineOptions o;
  o.tol = o.primal_tol = 2e-6 * std::fabs(e.bound), o.max_iter = 30;
  e.solve(o);
  if (!net.empty()) {
    e.network = &net;
    for (int k = 0; k < 30 && add_violated_limits(e, 1e-3, 3); ++k) e.solve(o);
  }
  const double scale = std::fabs(e.bound);
  std::vector<Solution> known(solution.empty() ? 6 : 7);
#pragma omp parallel for schedule(dynamic)
  for (size_t k = 0; k < known.size(); ++k) {
    Engine d = e;
    std::vector<unsigned char> u;
    if (k == 6) u = read_commitment(I, solution);
    else {
      DiveOptions q;
      q.tol = 1e-5 * scale, q.slack = 0.5e-4 * scale, q.cutoff = e.bound + 0.05 * scale;
      q.up = 0.95 - 0.05 * double(k), q.down = 0.05 * double(k % 3), q.share = 0.1;
      u = dive(d, q);
    }
    if (!u.empty()) known[k] = dispatch(d, u.data(), 1e-6 * scale);
  }
  std::vector<std::vector<Column>> units(known.size());
  int usable = 0;
  for (size_t k = 0; k < known.size(); ++k) {
    const Solution& s = known[k];
    if (!s.valid()) continue;
    ++usable;
    for (int g = 0; g < e.N; ++g) {
      auto p = std::make_shared<Schedule>();
      const size_t a = size_t(g) * I.T, b = a + I.T;
      p->u.assign(s.u.begin() + long(a), s.u.begin() + long(b)), p->x.assign(s.x.begin() + long(a), s.x.begin() + long(b)), p->q.assign(s.q.begin() + long(a), s.q.begin() + long(b));
      Column c;
      c.s = std::move(p);
      units[k].push_back(std::move(c));
    }
  }
  int cuts = 0, bad = 0;
  double worst = 0, least = kInf;                    // least: how close the solutions come to the cuts
  o.max_iter = 15;
  const double before = e.bound;
  for (int round = 0; round < 25; ++round) {
    e.remove_idle_rows(2);
    const int first = int(e.extra_rows().size());
    if (!add_cuts(e, {})) break;
    for (int i = first; i < int(e.extra_rows().size()); ++i) {
      ++cuts;
      for (size_t k = 0; k < known.size(); ++k) {
        if (units[k].empty()) continue;
        const double rhs = e.extra_rows()[size_t(i)]->rhs, v = (rhs - activity(e, i, known[k], units[k])) / (1 + std::fabs(rhs));
        worst = std::max(worst, v), least = std::min(least, std::fabs(v));
        if (v > 1e-6 && ++bad <= 3) std::printf("  cut %d in period %d is violated by %.3e (relative) by solution %zu\n", i, e.extra_rows()[size_t(i)]->t, v, k);
      }
    }
    e.solve(o);
  }
  std::printf("%s: %d cuts, %d solutions, %d violations (worst %.1e, closest %.1e), bound +%.2e\n", name.c_str(), cuts, usable, bad, worst, least, (e.bound - before) / scale);
  return bad + (usable == 0);
}

}  // namespace

int main(int argc, char** argv) {
  int bad = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const size_t p = a.find('=');
    if (!std::ifstream(a.substr(0, p))) {  // 77: ctest counts the test as skipped
      std::printf("%s is missing, see bench/download.sh\n", a.substr(0, p).c_str());
      return 77;
    }
    bad += check(a.substr(0, p), p == std::string::npos ? "" : a.substr(p + 1));
  }
  return bad > 0;
}
