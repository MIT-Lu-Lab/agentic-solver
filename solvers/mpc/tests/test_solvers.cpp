// Randomized tests of all solvers. Solutions are judged by the KKT conditions evaluated in double
// precision, independent of the solver implementation.
//
//   ampc_tests NAME [SEED]     runs one test, names are listed at the bottom
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "ampc/solver.hpp"

using ampc::Options;
using ampc::Problem;
using ampc::Status;

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      if (++failures <= 20) {                          \
        std::printf("%s:%d: %s: ", __FILE__, __LINE__, #cond); \
        std::printf(__VA_ARGS__);                      \
        std::printf("\n");                             \
      }                                                \
    }                                                  \
  } while (0)

using Rng = std::mt19937;
static double uniform(Rng& g, double lo, double hi) {
  return std::uniform_real_distribution<double>(lo, hi)(g);
}
static double normal(Rng& g) { return std::normal_distribution<double>()(g); }

template <int NX, int NU, int N>
struct Instance {
  float x0[NX] = {}, xref[N * NX] = {}, uref[(N - 1) * NU] = {};
};
template <int NX, int NU, int N>
struct Solution {
  float x[N * NX], u[(N - 1) * NU], lu[(N - 1) * NU], lx[N * NX], lc[(N - 1) * NU];
};

struct Kkt {
  double prim = 0;     // distance to the feasible set and complementarity
  double dual = 0;     // stationarity
  double rollout = 0;  // dynamics
  double cost = 0;
};

// See bench/verify.py: w - P(w + l / rho) and the gradient of the Lagrangian for the returned
// multipliers.
template <int NX, int NU, int N>
Kkt check_kkt(const Problem<NX, NU, N>& pb, const Instance<NX, NU, N>& in,
              const Solution<NX, NU, N>& s, double rho) {
  Kkt r;
  std::vector<double> x(N * NX), lu((N - 1) * NU), lx(N * NX);
  for (int i = 0; i < NX; i++) x[i] = in.x0[i];
  auto box = [&](double w, double l, double lo, double hi) {
    const double z = std::min(hi, std::max(lo, w + l / rho));
    r.prim = std::max(r.prim, std::fabs(w - z));
    return l;
  };
  for (int k = 0; k + 1 < N; k++) {
    const float* u = s.u + k * NU;
    for (int i = 0; i < NX; i++) {
      double v = pb.f[i];
      for (int j = 0; j < NX; j++) v += pb.A[i * NX + j] * x[k * NX + j];
      for (int j = 0; j < NU; j++) v += pb.B[i * NU + j] * u[j];
      x[(k + 1) * NX + i] = v;
      r.rollout = std::max(r.rollout, std::fabs(v - s.x[(k + 1) * NX + i]));
      if (pb.state_box)
        lx[(k + 1) * NX + i] = box(v, s.lx[(k + 1) * NX + i], pb.xmin[i], pb.xmax[i]);
    }
    for (int j = 0; j < NU; j++) lu[k * NU + j] = box(u[j], s.lu[k * NU + j], pb.umin[j], pb.umax[j]);
    if (NU >= 3 && pb.input_cone) {
      const float* l = s.lc + k * NU;
      const double w[3] = {u[0] + l[0] / rho, u[1] + l[1] / rho, u[2] + l[2] / rho};
      const double n = std::hypot(w[0], w[1]), mu = pb.cone_mu;
      double z[3] = {w[0], w[1], w[2]};
      if (mu * n <= -w[2]) z[0] = z[1] = z[2] = 0;
      else if (n > mu * w[2]) {
        z[2] = (mu * n + w[2]) / (1 + mu * mu);
        z[0] = w[0] / n * mu * z[2];
        z[1] = w[1] / n * mu * z[2];
      }
      for (int j = 0; j < 3; j++) {
        r.prim = std::max(r.prim, std::fabs(u[j] - z[j]));
        lu[k * NU + j] += l[j];
      }
    }
  }
  std::vector<double> c(NX), cn(NX);
  const double* xN = &x[(N - 1) * NX];
  for (int i = 0; i < NX; i++) {
    double px = 0, pr = 0;
    for (int j = 0; j < NX; j++) {
      px += 0.5 * (pb.P[i * NX + j] + pb.P[j * NX + i]) * xN[j];
      pr += pb.Pref[i * NX + j] * in.xref[(N - 1) * NX + j];
    }
    c[i] = px - pr + lx[(N - 1) * NX + i];
    r.cost += (0.5 * px - pr) * xN[i];
  }
  for (int k = N - 2; k >= 0; k--) {
    for (int j = 0; j < NU; j++) {
      const double u = s.u[k * NU + j], ref = pb.Rref[j] * in.uref[k * NU + j];
      double g = pb.R[j] * u - ref + lu[k * NU + j];
      for (int i = 0; i < NX; i++) g += pb.B[i * NU + j] * c[i];
      r.dual = std::max(r.dual, std::fabs(g));
      r.cost += (0.5 * pb.R[j] * u - ref) * u;
    }
    for (int i = 0; i < NX; i++) {
      const double xi = x[k * NX + i], ref = pb.Qref[i] * in.xref[k * NX + i];
      cn[i] = pb.Q[i] * xi - ref + lx[k * NX + i];
      for (int j = 0; j < NX; j++) cn[i] += pb.A[j * NX + i] * c[j];
      if (k) r.cost += (0.5 * pb.Q[i] * xi - ref) * xi;
    }
    std::swap(c, cn);
  }
  return r;
}

// Random stable-ish dense system.
template <int NX, int NU, int N>
Problem<NX, NU, N> random_dense(Rng& g, double ubound, double xbound) {
  Problem<NX, NU, N> p;
  for (int i = 0; i < NX; i++) {
    for (int j = 0; j < NX; j++) p.A[i * NX + j] = 0.1 * normal(g) / std::sqrt(NX) + (i == j ? 0.95 : 0);
    for (int j = 0; j < NU; j++) p.B[i * NU + j] = 0.3 * normal(g);
    p.f[i] = 0.02 * normal(g);
    p.Q[i] = p.Qref[i] = uniform(g, 0.5, 5);
    p.P[i * NX + i] = p.Pref[i * NX + i] = 2 * p.Q[i];
    p.xmin[i] = -xbound;
    p.xmax[i] = xbound;
  }
  for (int j = 0; j < NU; j++) {
    p.R[j] = p.Rref[j] = uniform(g, 0.1, 1);
    p.umin[j] = -ubound;
    p.umax[j] = ubound;
  }
  p.state_box = xbound > 0;
  return p;
}

// NU independent chains of NX / NU integrators with random time steps and gains.
template <int NX, int NU, int N>
Problem<NX, NU, N> random_axes(Rng& g, double ubound, double xbound) {
  Problem<NX, NU, N> p;
  constexpr int NS = NX / NU;
  for (int a = 0; a < NU; a++) {
    const double dt = uniform(g, 0.05, 0.3);
    for (int s = 0; s < NS; s++) {
      const int i = s * NU + a;
      double c = 1;
      for (int t = s; t < NS; t++) {
        p.A[i * NX + t * NU + a] = c;
        c *= dt / (t - s + 1);
      }
      p.B[i * NU + a] = c * uniform(g, 0.7, 1.3);
      p.f[i] = 0.01 * normal(g);
      p.Q[i] = p.Qref[i] = uniform(g, 0, 3);
      p.P[i * NX + i] = p.Pref[i * NX + i] = 1 + 2 * p.Q[i];
      p.xmin[i] = -xbound;
      p.xmax[i] = xbound;
    }
    p.R[a] = p.Rref[a] = uniform(g, 0.01, 1);
    p.umin[a] = -ubound;
    p.umax[a] = ubound;
  }
  p.state_box = xbound > 0;
  return p;
}

template <int NX, int NU, int N>
void random_instance(Rng& g, double sx, double sr, Instance<NX, NU, N>& in, bool jump) {
  if (jump)
    for (float& v : in.x0) v = float(uniform(g, -sx, sx));
  else
    for (float& v : in.x0) v = float(0.9 * v + 0.05 * sx * normal(g));
  float ref[NX];
  for (float& v : ref) v = float(sr * normal(g));
  for (int k = 0; k < N; k++)
    for (int i = 0; i < NX; i++) in.xref[k * NX + i] = ref[i];
  for (float& v : in.uref) v = float(0.2 * normal(g));
}

struct Stats {
  int runs = 0, solved = 0, infeasible = 0, max_iter = 0, iters = 0, worst_iters = 0;
  double prim = 0, dual = 0;
  void print(const char* name) const {
    std::printf("%-28s runs %5d  solved %5d  infeasible %5d  max_iter %3d  iterations %.2f (max %d)"
                "  prim %.1e  dual %.1e\n",
                name, runs, solved, infeasible, max_iter, double(iters) / runs, worst_iters, prim, dual);
  }
};

template <class Solver, int NX, int NU, int N>
Status run(Solver& solver, const Problem<NX, NU, N>& pb, const Instance<NX, NU, N>& in,
           Solution<NX, NU, N>& s, const Options& opt, double rho, Stats& st, Kkt* out = nullptr) {
  std::memset(&s, 0, sizeof s);
  const auto info = solver.solve(in.x0, in.xref, in.uref, s.x, s.u);
  if constexpr (std::is_same_v<Solver, ampc::Solver<NX, NU, N>>) solver.duals(s.lu, s.lx + NX, s.lc);
  else solver.duals(s.lu, s.lx + NX);
  st.runs++;
  st.iters += info.iters;
  st.worst_iters = std::max(st.worst_iters, info.iters);
  st.solved += info.status == Status::kSolved;
  st.infeasible += info.status == Status::kInfeasible;
  st.max_iter += info.status == Status::kMaxIter;
  if (info.status == Status::kSolved) {
    // The dense solver works in single precision, which limits stationarity on long horizons.
    const double dual_tol = 3 * opt.tol_dua;
    const Kkt k = check_kkt(pb, in, s, rho);
    st.prim = std::max(st.prim, k.prim);
    st.dual = std::max(st.dual, k.dual);
    CHECK(k.prim <= 1.1 * opt.tol_pri, "prim %g, run %d", k.prim, st.runs);
    CHECK(k.dual <= dual_tol, "dual %g, run %d", k.dual, st.runs);
    CHECK(k.rollout <= 1e-4, "rollout %g, run %d", k.rollout, st.runs);
    if (out) *out = k;
  }
  return info.status;
}

constexpr int kSystems = 40, kSteps = 50;

template <int NX, int NU, int N>
void dense_case(unsigned seed, double ubound, double xbound, double sx) {
  Rng g(seed);
  Stats st;
  Options opt;
  Solution<NX, NU, N> s;
  auto in = std::make_unique<Instance<NX, NU, N>>();
  for (int c = 0; c < kSystems; c++) {
    auto pb = random_dense<NX, NU, N>(g, ubound, xbound);
    if (c % 2) pb.f.fill(0);  // has a separate code path
    ampc::Solver<NX, NU, N> solver;
    solver.setup(pb, opt);
    for (int k = 0; k < kSteps; k++) {
      random_instance(g, sx, 0.3, *in, k % 10 == 0);
      run(solver, pb, *in, s, opt, 1.0, st);
    }
  }
  char name[64];
  std::snprintf(name, sizeof name, "dense %dx%dx%d", NX, NU, N);
  st.print(name);
  // With state bounds, instances close to infeasibility may remain undecided.
  CHECK(st.max_iter <= (xbound > 0 ? st.runs / 50 : 0), "%d undecided", st.max_iter);
  if (xbound <= 0) CHECK(st.solved == st.runs, "%d unsolved", st.runs - st.solved);
  CHECK(st.solved > st.runs / 2, "only %d solved", st.solved);
}

template <int NX, int NU, int N>
void axis_case(unsigned seed, double ubound, double xbound, double sx, bool expect_feasible) {
  Rng g(seed);
  Stats st;
  Options opt;
  Solution<NX, NU, N> s;
  auto in = std::make_unique<Instance<NX, NU, N>>();
  for (int c = 0; c < kSystems; c++) {
    const auto pb = random_axes<NX, NU, N>(g, ubound, xbound);
    CHECK(ampc::find_axes(pb).valid, "axes not detected");
    ampc::Solver<NX, NU, N> solver;
    solver.setup(pb, opt);
    for (int k = 0; k < kSteps; k++) {
      random_instance(g, sx, 0.5, *in, k % 10 == 0);
      run(solver, pb, *in, s, opt, 10.0, st);
    }
  }
  char name[64];
  std::snprintf(name, sizeof name, "axis %dx%dx%d", NX, NU, N);
  st.print(name);
  CHECK(st.max_iter <= (expect_feasible ? 0 : st.runs / 50), "%d undecided", st.max_iter);
  if (expect_feasible) CHECK(st.solved == st.runs, "%d unsolved", st.runs - st.solved);
  else CHECK(st.infeasible > 0 && st.solved > 0, "expected a mix of outcomes");
}

template <int NX, int NU, int N>
double multiplier_sum(const Solution<NX, NU, N>& s) {
  double sum = 0;
  for (float l : s.lu) sum += std::fabs(l);
  for (float l : s.lx) sum += std::fabs(l);
  return sum;
}

// The axis solver and the dense solver must agree on feasibility and optimal cost. By duality, a
// constraint violation of eps changes the cost by up to eps times the sum of the multipliers.
template <int NX, int NU, int N>
void axis_vs_dense_case(unsigned seed, double ubound, double xbound, double sx) {
  Rng g(seed);
  Stats sa, sd;
  Options opt;
  Solution<NX, NU, N> a, d;
  auto in = std::make_unique<Instance<NX, NU, N>>();
  int disagree = 0;
  for (int c = 0; c < kSystems; c++) {
    const auto pb = random_axes<NX, NU, N>(g, ubound, xbound);
    ampc::AxisSolver<NX, NU, N> axis;
    ampc::DenseSolver<NX, NU, N> dense;
    axis.setup(pb, ampc::find_axes(pb), opt);
    dense.setup(pb, opt);
    for (int k = 0; k < kSteps; k++) {
      random_instance(g, sx, 0.5, *in, k % 10 == 0);
      Kkt ka, kd;
      const Status ra = run(axis, pb, *in, a, opt, 10.0, sa, &ka);
      const Status rd = run(dense, pb, *in, d, opt, 10.0, sd, &kd);
      disagree += ra != rd;
      if (ra == Status::kSolved && rd == Status::kSolved)
        CHECK(std::fabs(ka.cost - kd.cost) <= 1e-3 * (1 + std::fabs(ka.cost)) +
                  multiplier_sum(a) * kd.prim + multiplier_sum(d) * ka.prim,
              "cost %g vs %g", ka.cost, kd.cost);
    }
  }
  sa.print("axis_vs_dense: axis");
  sd.print("axis_vs_dense: dense");
  CHECK(disagree <= sa.runs / 50, "status differs in %d runs", disagree);
}

// A problem whose states are not grouped as (all positions, all velocities).
void axis_permuted(unsigned seed) {
  constexpr int NX = 6, NU = 3, N = 12;
  constexpr int perm[NX] = {4, 0, 3, 5, 2, 1};
  Rng g(seed);
  Stats sa, sb;
  Options opt;
  Solution<NX, NU, N> a, b;
  for (int c = 0; c < kSystems; c++) {
    const auto pb = random_axes<NX, NU, N>(g, 1.0, 2.0);
    auto pp = pb;
    for (int i = 0; i < NX; i++) {
      const int pi = perm[i];
      for (int j = 0; j < NX; j++) {
        pp.A[pi * NX + perm[j]] = pb.A[i * NX + j];
        pp.P[pi * NX + perm[j]] = pb.P[i * NX + j];
        pp.Pref[pi * NX + perm[j]] = pb.Pref[i * NX + j];
      }
      for (int j = 0; j < NU; j++) pp.B[pi * NU + j] = pb.B[i * NU + j];
      pp.f[pi] = pb.f[i];
      pp.Q[pi] = pb.Q[i];
      pp.Qref[pi] = pb.Qref[i];
    }
    const auto map = ampc::find_axes(pp);
    CHECK(map.valid && !map.contiguous, "permuted axes not detected");
    ampc::Solver<NX, NU, N> s1, s2;
    s1.setup(pb, opt);
    s2.setup(pp, opt);
    Instance<NX, NU, N> in, ip;
    for (int k = 0; k < kSteps; k++) {
      random_instance(g, 1.0, 0.5, in, k % 10 == 0);
      ip = in;
      for (int i = 0; i < NX; i++) {
        ip.x0[perm[i]] = in.x0[i];
        for (int t = 0; t < N; t++) ip.xref[t * NX + perm[i]] = in.xref[t * NX + i];
      }
      const Status r1 = run(s1, pb, in, a, opt, 10.0, sa), r2 = run(s2, pp, ip, b, opt, 10.0, sb);
      CHECK(r1 == r2, "status %d vs %d", int(r1), int(r2));
      if (r1 == Status::kSolved)
        for (int i = 0; i < NU * (N - 1); i++)
          CHECK(std::fabs(a.u[i] - b.u[i]) < 1e-3, "u[%d] %g vs %g", i, a.u[i], b.u[i]);
    }
  }
  sb.print("axis permuted");
}

// Rocket-like problems: thrust cone, thrust box and gravity.
template <int N>
void cone_case(unsigned seed, double thrust_ref, double umin, double r, bool cold = false) {
  constexpr int NX = 6, NU = 3;
  Rng g(seed);
  Stats st;
  Options opt;
  opt.tol_pri = opt.tol_dua = 1e-2;
  Solution<NX, NU, N> s;
  int on_cone = 0, at_apex = 0;
  for (int c = 0; c < kSystems; c++) {
    auto pb = random_axes<NX, NU, N>(g, 1, 0);
    pb.input_cone = true;
    pb.cone_mu = uniform(g, 0.15, 1.0);
    for (int j = 0; j < NU; j++) {
      pb.umin[j] = umin;
      pb.umax[j] = 30;
      pb.R[j] *= r;
      pb.Rref[j] = 1;
    }
    pb.f[5] = -9.81 * 0.1;
    ampc::Solver<NX, NU, N> solver;
    solver.setup(pb, opt);
    Instance<NX, NU, N> in;
    for (int k = 0; k < kSteps; k++) {
      random_instance(g, 5.0, 1.0, in, k % 10 == 0);
      for (int t = 0; t + 1 < N; t++) in.uref[3 * t + 2] = float(thrust_ref);
      if (cold) solver.reset();
      run(solver, pb, in, s, opt, 1.0, st);
      for (int t = 0; t + 1 < N; t++) {
        const float* l = s.lc + 3 * t;
        const float* u = s.u + 3 * t;
        const bool active = std::fabs(l[0]) + std::fabs(l[1]) + std::fabs(l[2]) > 1e-2;
        on_cone += active;
        at_apex += active && std::fabs(u[2]) < 1e-2;
      }
    }
  }
  char name[64];
  std::snprintf(name, sizeof name, "cone N=%d", N);
  st.print(name);
  std::printf("%-28s active cone stages %d, of these at the apex %d\n", "", on_cone, at_apex);
  CHECK(st.solved == st.runs, "%d unsolved", st.runs - st.solved);
  CHECK(on_cone > 0, "cone never active");
  if (umin < 0 && thrust_ref < 0) CHECK(at_apex > 0, "apex never active");
}

// After prepare(), the predicted instance is solved at once and a similar one needs fewer
// iterations than a cold start. DenseSolver has no warm start, prepare() only fills the caches.
template <int NX, int NU, int N, class MakeProblem>
void prepare_case(unsigned seed, double sx, double tol, bool warm_start, MakeProblem&& make) {
  Rng g(seed);
  Stats exact, close, cold;
  Options opt;
  opt.tol_pri = opt.tol_dua = tol;
  Solution<NX, NU, N> s;
  auto in = std::make_unique<Instance<NX, NU, N>>();
  for (int c = 0; c < kSystems; c++) {
    const Problem<NX, NU, N> pb = make(g);
    ampc::Solver<NX, NU, N> solver;
    solver.setup(pb, opt);
    for (int k = 0; k < 10; k++) {
      random_instance(g, sx, 0.3, *in, true);
      if (pb.input_cone)
        for (int t = 0; t + 1 < N; t++) in->uref[3 * t + 2] = 5;
      solver.reset();
      CHECK(solver.prepare(in->x0, in->xref, in->uref).status == Status::kSolved, "not prepared");
      run(solver, pb, *in, s, opt, 1.0, exact);
      solver.reset();
      solver.prepare(in->x0, in->xref, in->uref);
      for (float& v : in->x0) v *= float(uniform(g, 0.98, 1.02));
      run(solver, pb, *in, s, opt, 1.0, close);
      solver.reset();
      run(solver, pb, *in, s, opt, 1.0, cold);
    }
  }
  exact.print("prepare: exact prediction");
  close.print("prepare: 2 % off");
  cold.print("prepare: cold start");
  CHECK(exact.solved == exact.runs && close.solved == close.runs, "unsolved");
  if (!warm_start) return;
  CHECK(exact.worst_iters <= 2, "%d iterations after an exact prediction", exact.worst_iters);
  CHECK(2 * close.iters < cold.iters, "no gain from prepare()");
}

void prepare(unsigned seed) {
  prepare_case<6, 3, 30>(seed, 3.0, 1e-3, true,
                         [](Rng& g) { return random_axes<6, 3, 30>(g, 0.5, 0); });
  prepare_case<6, 3, 20>(seed, 1.0, 1e-2, true, [](Rng& g) {
    auto pb = random_axes<6, 3, 20>(g, 1, 0);
    pb.input_cone = true;
    pb.cone_mu = uniform(g, 0.15, 1.0);
    pb.umin.fill(-5);
    pb.umax.fill(30);
    return pb;
  });
  prepare_case<10, 4, 10>(seed, 1.0, 1e-3, false,
                          [](Rng& g) { return random_dense<10, 4, 10>(g, 0.5, 0); });
}

void front_end(unsigned seed) {
  Rng g(seed);
  Options opt;
  auto cone_dense = random_dense<6, 3, 8>(g, 1, 0);
  cone_dense.input_cone = true;
  cone_dense.cone_mu = 0.5;
  bool thrown = false;
  try {
    ampc::Solver<6, 3, 8>().setup(cone_dense, opt);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  CHECK(thrown, "unsupported cone problem accepted");

  // A null uref means zero, and reset() makes solves reproducible.
  const auto pb = random_axes<4, 2, 10>(g, 0.5, 1.5);
  ampc::Solver<4, 2, 10> solver;
  solver.setup(pb, opt);
  Instance<4, 2, 10> in;
  random_instance(g, 1.0, 0.5, in, true);
  std::memset(in.uref, 0, sizeof in.uref);
  Solution<4, 2, 10> a, b;
  solver.solve(in.x0, in.xref, in.uref, a.x, a.u);
  solver.reset();
  solver.solve(in.x0, in.xref, nullptr, b.x, b.u);
  CHECK(!std::memcmp(a.u, b.u, sizeof a.u), "null uref or reset changes the result");
  // A NaN or an infinite value in the data is no solution and does not disturb the next solve.
  for (const float bad : {std::nanf(""), std::numeric_limits<float>::infinity()})
    for (float* v : {in.x0, in.xref, in.uref}) {
      const float good = std::exchange(v[1], bad);
      const auto info = solver.solve(in.x0, in.xref, in.uref, b.x, b.u);
      CHECK(info.status == Status::kMaxIter, "status %d with bad data", int(info.status));
      v[1] = good;
      const auto next = solver.solve(in.x0, in.xref, in.uref, b.x, b.u);
      CHECK(next.status == Status::kSolved, "status %d after bad data", int(next.status));
    }
}

int main(int argc, char** argv) {
  const std::string t = argc > 1 ? argv[1] : "";
  const unsigned seed = argc > 2 ? std::atoi(argv[2]) : 1;
  bool known = false;
  auto is = [&](const char* name) {
    const bool m = t.empty() || t == name;
    known |= m;
    return m;
  };
  if (is("dense")) {
    dense_case<4, 2, 10>(seed, 0.3, 0, 2.0);
    dense_case<10, 4, 10>(seed, 0.5, 0, 1.0);
    dense_case<10, 4, 30>(seed, 0.5, 0, 1.0);
    dense_case<5, 7, 12>(seed, 0.2, 0, 1.0);
    dense_case<20, 8, 10>(seed, 0.5, 0, 1.0);
  }
  // Dimensions for all variants of the sweep and ways in which states and inputs share vectors.
  if (is("dense_layouts")) {
    dense_case<2, 1, 3>(seed, 0.5, 0, 1.0);
    dense_case<3, 1, 6>(seed, 0.5, 0, 1.0);
    dense_case<5, 2, 9>(seed, 0.5, 0, 1.0);
    dense_case<10, 3, 12>(seed, 0.5, 0, 1.0);
    dense_case<8, 8, 7>(seed, 0.3, 0, 1.0);
    dense_case<12, 9, 8>(seed, 0.3, 0, 1.0);
    dense_case<13, 5, 11>(seed, 0.5, 0, 1.0);
    dense_case<17, 2, 4>(seed, 0.5, 0, 1.0);
    dense_case<9, 12, 7>(seed, 0.2, 0, 1.0);
  }
  if (is("dense_state_box")) {
    dense_case<4, 2, 10>(seed, 1.0, 1.0, 1.0);
    dense_case<8, 4, 15>(seed, 1.0, 1.0, 0.9);
  }
  if (is("axis")) {
    axis_case<2, 1, 20>(seed, 0.5, 0, 3.0, true);
    axis_case<6, 3, 30>(seed, 0.5, 0, 3.0, true);
    axis_case<9, 3, 20>(seed, 0.5, 0, 2.0, true);
    axis_case<12, 6, 60>(seed, 0.5, 0, 3.0, true);
  }
  if (is("axis_infeasible")) {
    axis_case<2, 1, 20>(seed, 2.0, 1.0, 1.0, false);
    axis_case<8, 4, 40>(seed, 2.0, 1.0, 1.0, false);
    axis_case<9, 3, 20>(seed, 2.0, 1.0, 0.8, false);
  }
  if (is("axis_permuted")) axis_permuted(seed);
  if (is("axis_vs_dense")) {
    axis_vs_dense_case<4, 2, 10>(seed, 1.0, 0, 2.0);
    axis_vs_dense_case<6, 3, 15>(seed, 2.0, 1.0, 0.9);
  }
  if (is("cone")) {
    cone_case<5>(seed, 5.0, -5.0, 1.0);
    cone_case<20>(seed, 5.0, -5.0, 1.0);
    cone_case<20>(seed, 5.0, -5.0, 0.0);
    cone_case<80>(seed, 5.0, 0.0, 0.01);
  }
  // Short horizons switch from the interior point method to the active set.
  if (is("cone_cold")) {
    cone_case<2>(seed, 5.0, -5.0, 1.0, true);
    cone_case<5>(seed, 5.0, -5.0, 1.0, true);
    cone_case<16>(seed, 5.0, -5.0, 0.0, true);
    cone_case<17>(seed, 5.0, -5.0, 1.0, true);
  }
  if (is("prepare")) prepare(seed);
  if (is("cone_apex")) cone_case<15>(seed, -10.0, -5.0, 1.0);
  if (is("front_end")) front_end(seed);
  if (!known) {
    std::printf("unknown test '%s'\n", t.c_str());
    return 2;
  }
  std::printf("%s: %d failures\n", t.empty() ? "all" : t.c_str(), failures);
  return failures != 0;
}
