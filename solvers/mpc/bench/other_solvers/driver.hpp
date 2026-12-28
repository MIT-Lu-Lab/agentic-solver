// Replays the control steps recorded by the benchmark of ampc with another solver.
//
//   DRIVER DUMP OUT [key=value ...]
//
// DUMP was written by bench_<configuration> --dump. The instances of its first run are solved one
// after the other on one core, in reps=R passes (default 5) that each begin with a cold start.
//   OUT.csv  step, claimed success, iterations, R times of the solve, R times of the update (in us)
//   OUT.u    the inputs of all steps, double, K x M x nu, zero without a claim of success
// split=1, with or without stop=1, lets the solver work on independent parts of the problem one by one,
// see Split. All other keys are options of the solver, see the adapters.
//
//   minimize   sum_{k<M} 1/2 x_k'Q x_k + 1/2 u_k'R u_k - (Qref xref_k)'x_k - (Rref uref_k)'u_k
//              + 1/2 x_M'P x_M - (Pref xref_M)'x_M
//   subject to x_{k+1} = A x_k + B u_k + f,  umin <= u_k <= umax,  xmin <= x_{k+1} <= xmax (if state_box),
//              |(u_k0, u_k1)| <= mu u_k2 (if mu > 0)
//
// The model is set up once, outside of the clock; x_0, xref and uref change from step to step. The
// clock runs during prepare() and solve(). update() writes the new vectors into the solver and has a
// clock of its own.
#pragma once
#include <x86intrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using Vec = std::vector<double>;

[[noreturn]] inline void fail(const std::string& what) {
  std::fprintf(stderr, "error: %s\n", what.c_str());
  std::exit(1);
}

// ---------------------------------------------------------------------------- timer of the original
inline uint64_t tic() {
  _mm_lfence();
  uint64_t t = __rdtsc();
  _mm_lfence();
  return t;
}
inline uint64_t toc() {
  unsigned aux;
  uint64_t t = __rdtscp(&aux);
  _mm_lfence();
  return t;
}
inline double tsc_ns() {  // nanoseconds per tick
  static const double v = [] {
    auto w0 = std::chrono::steady_clock::now();
    uint64_t c0 = tic();
    while (std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(50)) {
    }
    auto w1 = std::chrono::steady_clock::now();
    uint64_t c1 = toc();
    return std::chrono::duration<double, std::nano>(w1 - w0).count() / double(c1 - c0);
  }();
  return v;
}
inline uint64_t timer_overhead() {  // ticks of an empty tic/toc pair
  static const uint64_t v = [] {
    uint64_t best = ~0ull;
    for (int i = 0; i < 10000; i++) {
      uint64_t a = tic(), b = toc();
      best = std::min(best, b - a);
    }
    return best;
  }();
  return v;
}
template <class F>
double timed(F&& f) {  // microseconds
  const uint64_t a = tic();
  f();
  const uint64_t b = toc();
  return (double(b - a) - double(timer_overhead())) * tsc_ns() * 1e-3;
}

// ---------------------------------------------------------------------------- problem and options
struct Step {
  const float *x0, *xref, *uref;  // nx, (M+1) x nx, M x nu
};

struct Problem {
  int nx, nu, M, K;  // states, inputs, stages with an input, steps
  Vec A, B, f, Q, R, P, Qref, Rref, Pref, umin, umax, xmin, xmax;  // matrices row by row
  bool state_box;
  double mu, tol;
  std::vector<float> data;
  std::vector<Step> steps;

  Problem() = default;
  explicit Problem(const char* path) {
    FILE* file = std::fopen(path, "rb");
    if (!file) fail(std::string("cannot open ") + path);
    auto read = [&](void* to, size_t size, size_t n) {
      if (std::fread(to, size, n, file) != n) fail("unexpected end of the dump");
    };
    int h[5];
    read(h, 4, 5);
    nx = h[0], nu = h[1], M = h[2] - 1, K = h[3];
    std::fseek(file, 32 * h[4], SEEK_CUR);  // names of the runs
    auto vec = [&](Vec& v, int n) { v.resize(n), read(v.data(), 8, n); };
    vec(A, nx * nx), vec(B, nx * nu), vec(f, nx), vec(Q, nx), vec(R, nu), vec(P, nx * nx);
    vec(Qref, nx), vec(Rref, nu), vec(Pref, nx * nx);
    vec(umin, nu), vec(umax, nu), vec(xmin, nx), vec(xmax, nx);
    Vec misc;
    vec(misc, 4);
    state_box = misc[0] != 0, mu = misc[1], tol = misc[2];
    const int size = nx + (M + 1) * nx + M * nu;
    data.resize(size_t(size) * K);
    read(data.data(), 4, data.size());
    std::fclose(file);
    for (int k = 0; k < K; k++) {
      const float* s = &data[size_t(size) * k];
      steps.push_back({s, s + nx, s + nx + (M + 1) * nx});
    }
    for (int i = 0; i < nx; i++)  // both halves of P count
      for (int j = 0; j < i; j++)
        P[i * nx + j] = P[j * nx + i] = (P[i * nx + j] + P[j * nx + i]) / 2;
  }
  bool any(const Vec& v) const {
    return std::any_of(v.begin(), v.end(), [](double a) { return a != 0; });
  }
};

struct Options {
  std::map<std::string, std::string> values;
  std::string text(const std::string& key, const std::string& fallback) {
    auto it = values.find(key);
    if (it == values.end()) return fallback;
    std::string v = it->second;
    values.erase(it);
    return v;
  }
  double operator()(const std::string& key, double fallback) {
    const std::string v = text(key, "");
    return v.empty() ? fallback : std::stod(v);
  }
};

// ---------------------------------------------------------------------------- sparse formulation
// Variables (u_0, x_1, u_1, x_2, ..., u_{M-1}, x_M), x_0 is eliminated. The rows of the dynamics are
// A x_k + B u_k - x_{k+1} = b.
struct Entry {
  int row, col;
  double value;
};

struct Csc {  // columns, sorted by row, without zeros
  int m = 0, n = 0;
  std::vector<int> p, i;
  Vec x;
  Csc() = default;
  Csc(int rows, int cols, std::vector<Entry> e) : m(rows), n(cols), p(cols + 1) {
    std::sort(e.begin(), e.end(), [](const Entry& a, const Entry& b) {
      return a.col != b.col ? a.col < b.col : a.row < b.row;
    });
    for (const Entry& a : e)
      if (a.value != 0) p[a.col + 1]++, i.push_back(a.row), x.push_back(a.value);
    for (int j = 0; j < cols; j++) p[j + 1] += p[j];
  }
  int nnz() const { return p[n]; }
};

struct Sparse {
  const Problem& p;
  int n, rows;  // variables, rows of the dynamics
  std::vector<Entry> cost, dynamics;  // cost: upper triangle

  explicit Sparse(const Problem& prob) : p(prob), n((p.nx + p.nu) * p.M), rows(p.nx * p.M) {
    for (int k = 0; k < p.M; k++) {
      for (int j = 0; j < p.nu; j++) cost.push_back({u(k) + j, u(k) + j, p.R[j]});
      for (int i = 0; i < p.nx; i++) {
        if (k > 0) cost.push_back({x(k) + i, x(k) + i, p.Q[i]});
        for (int j = i; j < p.nx && k == p.M - 1; j++)
          cost.push_back({x(p.M) + i, x(p.M) + j, p.P[i * p.nx + j]});
        const int row = k * p.nx + i;
        for (int j = 0; j < p.nu; j++) dynamics.push_back({row, u(k) + j, p.B[i * p.nu + j]});
        for (int j = 0; j < p.nx && k > 0; j++)
          dynamics.push_back({row, x(k) + j, p.A[i * p.nx + j]});
        dynamics.push_back({row, x(k + 1) + i, -1});
      }
    }
  }
  int u(int k) const { return k * (p.nu + p.nx); }
  int x(int k) const { return k * (p.nu + p.nx) - p.nx; }  // k > 0

  void linear(const Step& s, double* q) const {
    for (int k = 0; k < p.M; k++) {
      double *qu = q + u(k), *qx = q + x(k + 1);
      for (int j = 0; j < p.nu; j++) qu[j] = -p.Rref[j] * s.uref[k * p.nu + j];
      const float* r = s.xref + (k + 1) * p.nx;
      if (k + 1 < p.M) {
        for (int i = 0; i < p.nx; i++) qx[i] = -p.Qref[i] * r[i];
      } else {
        for (int i = 0; i < p.nx; i++) {
          qx[i] = 0;
          for (int j = 0; j < p.nx; j++) qx[i] -= p.Pref[i * p.nx + j] * r[j];
        }
      }
    }
  }
  void rhs(const Step& s, double* b) const {
    for (int k = 0; k < p.M; k++)
      for (int i = 0; i < p.nx; i++) b[k * p.nx + i] = -p.f[i];
    for (int i = 0; i < p.nx; i++)
      for (int j = 0; j < p.nx; j++) b[i] -= p.A[i * p.nx + j] * s.x0[j];
  }
  void inputs(const double* z, double* out) const {
    for (int k = 0; k < p.M; k++) std::copy_n(z + u(k), p.nu, out + k * p.nu);
  }
};

// Limits of the inputs as s = h - G z for solvers of cone programs, u_k begins at z[k * stride]: 2 nu M
// rows s >= 0 for the bounds, then per stage three rows |(s_1, s_2)| <= s_0 for the thrust cone.
inline std::vector<Entry> limits(const Problem& p, int stride, Vec& h) {
  if (p.state_box || !(p.mu > 0)) fail("only for the family with a thrust cone");
  std::vector<Entry> G;
  h.clear();
  for (int sign : {1, -1})
    for (int k = 0; k < p.M; k++)
      for (int j = 0; j < p.nu; j++) {
        G.push_back({int(h.size()), k * stride + j, double(sign)});
        h.push_back(sign > 0 ? p.umax[j] : -p.umin[j]);
      }
  for (int k = 0; k < p.M; k++)
    for (int j : {2, 0, 1}) {
      G.push_back({int(h.size()), k * stride + j, j == 2 ? -p.mu : -1});
      h.push_back(0);
    }
  return G;
}

// ---------------------------------------------------------------------------- condensed formulation
// Variables (u_0, ..., u_{M-1}); the states are x = free + G u with the free response of x_0. All in
// the precision T of the solver, the matrices are computed in double precision.
template <class T>
struct CondensedOf {
  using Array = std::vector<T>;
  const Problem& p;
  int n, rows;    // inputs, states x_1 ... x_M
  Array H, G;     // n x n and rows x n, row by row
  Array g, free;  // of the current step

  explicit CondensedOf(const Problem& prob)
      : p(prob), n(p.nu * p.M), rows(p.nx * p.M), g(n), free(rows), A_(cast(p.A)), At_(p.nx * p.nx), B_(cast(p.B)),
        Bt_(p.nx * p.nu), P_(cast(p.P)), Pc_(p.nx * p.nx), f_(cast(p.f)), Q_(cast(p.Q)), Qref_(cast(p.Qref)),
        Rref_(cast(p.Rref)), lam_(p.nx), next_(p.nx) {
    const int nx = p.nx, nu = p.nu, M = p.M;
    Vec h(n * n), S(rows * n), W(rows * n);  // S: states of the inputs, W: their weights times S
    for (int k = 0; k < M; k++)  // rows of x_{k+1}
      for (int i = 0; i < nx; i++) {
        double* row = &S[(k * nx + i) * n];
        for (int j = 0; j < nu; j++) row[k * nu + j] = p.B[i * nu + j];
        for (int l = 0; l < nx && k > 0; l++)
          for (int j = 0; j < k * nu; j++) row[j] += p.A[i * nx + l] * S[((k - 1) * nx + l) * n + j];
      }
    for (int k = 0; k < M; k++)
      for (int i = 0; i < nx; i++)
        for (int l = 0; l < nx; l++) {
          const double w = k + 1 < M ? (l == i ? p.Q[i] : 0) : p.P[i * nx + l];
          for (int j = 0; j < n && w != 0; j++)
            W[(k * nx + i) * n + j] += w * S[(k * nx + l) * n + j];
        }
    for (int r = 0; r < rows; r++)
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n && S[r * n + i] != 0; j++) h[i * n + j] += S[r * n + i] * W[r * n + j];
    for (int i = 0; i < n; i++) h[i * n + i] += p.R[i % nu];
    for (int i = 0; i < n; i++)
      for (int j = 0; j < i; j++) h[i * n + j] = h[j * n + i] = (h[i * n + j] + h[j * n + i]) / 2;
    H = cast(h), G = cast(S);
    for (int i = 0; i < nx; i++) {
      for (int j = 0; j < nx; j++) At_[j * nx + i] = T(p.A[i * nx + j]), Pc_[j * nx + i] = T(p.Pref[i * nx + j]);
      for (int j = 0; j < nu; j++) Bt_[j * nx + i] = T(p.B[i * nu + j]);
    }
    state_cost_ = p.any(p.Q) || p.any(p.P) || p.any(p.Qref) || p.any(p.Pref);
  }

  // Free response and linear term, by one sweep forward and one backward.
  void prepare(const Step& s) {
    const int nx = p.nx, nu = p.nu, M = p.M;
    T *__restrict lam = lam_.data(), *__restrict next = next_.data();
    for (int i = 0; i < nx; i++) lam[i] = s.x0[i];
    const T* x = lam;
    for (int k = 0; k < M; k++) {
      T* __restrict y = &free[k * nx];
      for (int i = 0; i < nx; i++) y[i] = f_[i];
      add_combination(At_.data(), x, nx, nx, y);
      x = y;
    }
    if (!state_cost_) {
      for (int k = 0; k < M; k++)
        for (int j = 0; j < nu; j++) g[k * nu + j] = -Rref_[j] * s.uref[k * nu + j];
      return;
    }
    const float* r = s.xref + M * nx;
    for (int i = 0; i < nx; i++) lam[i] = 0, next[i] = -T(r[i]);
    add_combination(P_.data(), &free[(M - 1) * nx], nx, nx, lam);
    add_combination(Pc_.data(), next, nx, nx, lam);
    for (int k = M - 1; k >= 0; k--) {
      T* __restrict gk = &g[k * nu];
      for (int j = 0; j < nu; j++) gk[j] = -Rref_[j] * s.uref[k * nu + j];
      add_combination(B_.data(), lam, nx, nu, gk);
      if (k == 0) break;
      r = s.xref + k * nx;
      for (int i = 0; i < nx; i++) next[i] = Q_[i] * free[(k - 1) * nx + i] - Qref_[i] * r[i];
      add_combination(A_.data(), lam, nx, nx, next);
      std::copy_n(next, nx, lam);
    }
  }

 private:
  static Array cast(const Vec& v) { return Array(v.begin(), v.end()); }
  // y += sum_i c_i * (row i of the matrix)
  static void add_combination(const T* __restrict rows, const T* __restrict c, int m, int n, T* __restrict y) {
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++) y[j] += c[i] * rows[i * n + j];
  }
  Array A_, At_, B_, Bt_, P_, Pc_, f_, Q_, Qref_, Rref_, lam_, next_;
  bool state_cost_;
};
using Condensed = CondensedOf<double>;

// ---------------------------------------------------------------------------- replay
// Defaults for solvers without a condensed linear term, and without anything to repair after a failure.
struct Adapter {
  static constexpr bool kOneClock = false;
  void prepare(const Step&) {}
  void recover() {}
};

// split=1: if the problem falls apart into independent ones, with no entry of A, B, P and Pref between
// them, the solver gets these one after the other. Cutting the vectors to pieces is on the clock.
//   stop=1   The step ends at the first part without a solution: that is enough to know that there is
//            none. The parts behind it are not touched. One clock runs for everything, also the update.
//   stop=0   All parts are solved at every step.
template <class Solver, bool kStop>
struct Split {
  static constexpr bool kOneClock = kStop;
  struct Part {
    std::vector<int> x, u;  // states and inputs
    std::unique_ptr<Problem> problem;  // with the current step only
    std::unique_ptr<Solver> solver;
    Vec out;
  };
  const Problem& p;
  std::vector<Part> parts;
  size_t count = 0;  // the first ones, which the solver worked on at the current step

  Split(const Problem& prob, Options& opt) : p(prob) {
    if (p.mu > 0) fail("split: the thrust cone couples the inputs");
    std::vector<int> group(p.nx + p.nu);
    for (size_t i = 0; i < group.size(); i++) group[i] = int(i);
    auto join = [&](int a, int b) {
      const int from = group[a], to = group[b];
      for (int& g : group) g = g == from ? to : g;
    };
    for (int i = 0; i < p.nx; i++) {
      for (int j = 0; j < p.nx; j++)
        if (p.A[i * p.nx + j] != 0 || p.P[i * p.nx + j] != 0 || p.Pref[i * p.nx + j] != 0) join(i, j);
      for (int j = 0; j < p.nu; j++)
        if (p.B[i * p.nu + j] != 0) join(i, p.nx + j);
    }
    const Options all = opt;
    for (int g = 0; g < p.nx + p.nu; g++) {
      Part part;
      for (int i = 0; i < p.nx; i++)
        if (group[i] == g) part.x.push_back(i);
      for (int j = 0; j < p.nu; j++)
        if (group[p.nx + j] == g) part.u.push_back(j);
      if (part.x.empty() && part.u.empty()) continue;
      if (part.x.empty() || part.u.empty()) fail("split: a part without states or inputs");
      part.problem = restricted(part.x, part.u);
      part.out.resize(p.M * part.u.size());
      cut(p.steps[0], part);
      opt = all, part.solver = std::make_unique<Solver>(*part.problem, opt);
      parts.push_back(std::move(part));
    }
  }
  std::unique_ptr<Problem> restricted(const std::vector<int>& x, const std::vector<int>& u) const {
    auto q = std::make_unique<Problem>();
    q->nx = int(x.size()), q->nu = int(u.size()), q->M = p.M, q->K = 1;
    q->state_box = p.state_box, q->mu = 0, q->tol = p.tol;
    auto matrix = [&](const Vec& a, int cols, const std::vector<int>& js) {
      Vec v;
      for (int i : x)
        for (int j : js) v.push_back(a[i * cols + j]);
      return v;
    };
    auto vec = [&](const Vec& a, const std::vector<int>& is) {
      Vec v;
      for (int i : is) v.push_back(a[i]);
      return v;
    };
    q->A = matrix(p.A, p.nx, x), q->B = matrix(p.B, p.nu, u), q->P = matrix(p.P, p.nx, x);
    q->Pref = matrix(p.Pref, p.nx, x), q->f = vec(p.f, x), q->Q = vec(p.Q, x), q->Qref = vec(p.Qref, x);
    q->R = vec(p.R, u), q->Rref = vec(p.Rref, u), q->umin = vec(p.umin, u), q->umax = vec(p.umax, u);
    q->xmin = vec(p.xmin, x), q->xmax = vec(p.xmax, x);
    q->data.resize(q->nx * (p.M + 2) + q->nu * p.M);
    const float* d = q->data.data();
    q->steps = {{d, d + q->nx, d + q->nx * (p.M + 2)}};
    return q;
  }
  void cut(const Step& s, Part& part) const {
    float* d = part.problem->data.data();
    for (int i : part.x) *d++ = s.x0[i];
    for (int k = 0; k <= p.M; k++)
      for (int i : part.x) *d++ = s.xref[k * p.nx + i];
    for (int k = 0; k < p.M; k++)
      for (int j : part.u) *d++ = s.uref[k * p.nu + j];
  }
  void reset() {
    for (Part& part : parts) cut(p.steps[0], part), part.solver->reset();
  }
  void prepare(const Step& s) {
    for (Part& part : parts) cut(s, part), part.solver->prepare(part.problem->steps[0]);
  }
  void update(const Step&) {
    for (Part& part : parts) part.solver->update(part.problem->steps[0]);
  }
  void solve() {
    for (Part& part : parts) part.solver->solve();
    count = parts.size();
  }
  void step(const Step& s) {  // all of it for one part after the other
    bool solved = true;
    for (count = 0; solved && count < parts.size(); count++) {
      Part& part = parts[count];
      const Step& own = part.problem->steps[0];
      cut(s, part);
      part.solver->prepare(own), part.solver->update(own), part.solver->solve();
      solved = part.solver->ok();
    }
  }
  bool ok() {
    bool all = count == parts.size();
    for (size_t i = 0; i < count; i++) all = parts[i].solver->ok() && all;  // asked of each, some take note of it
    return all;
  }
  int iterations() {
    int sum = 0;
    for (size_t i = 0; i < count; i++) sum += parts[i].solver->iterations();
    return sum;
  }
  void recover() {
    for (size_t i = 0; i < count; i++) parts[i].solver->recover();
  }
  void inputs(double* out) {
    for (Part& part : parts) {
      part.solver->inputs(part.out.data());
      const int n = int(part.u.size());
      for (int k = 0; k < p.M; k++)
        for (int j = 0; j < n; j++) out[k * p.nu + part.u[j]] = part.out[k * n + j];
    }
  }
};

// Solver: Solver(problem, options); reset(): state after the setup; prepare(step) and solve(): on the
// clock; update(step): new vectors, on its own clock; ok(), iterations(), inputs(u): result; recover():
// after every step, not on the clock.
template <class Solver>
int replay(const Problem& p, const std::string& out, Options opt) {
  const int reps = int(opt("reps", 5));
  auto solver = std::make_unique<Solver>(p, opt);
  if (!opt.values.empty()) fail("unknown option " + opt.values.begin()->first);

  std::vector<int> ok(p.K), iterations(p.K);
  std::vector<Vec> solve(p.K), update(p.K);
  Vec u(size_t(p.K) * p.M * p.nu);
  for (int rep = -1; rep < reps; rep++) {  // the first pass records the solutions
    solver->reset();
    for (int k = 0; k < p.K; k++) {
      const Step& s = p.steps[k];
      double t, t_update = 0;
      if constexpr (Solver::kOneClock) {
        t = timed([&] { solver->step(s); });
      } else {
        t = timed([&] { solver->prepare(s); });
        t_update = timed([&] { solver->update(s); });
        t += timed([&] { solver->solve(); });
      }
      if (rep < 0) {
        ok[k] = solver->ok(), iterations[k] = solver->iterations();
        if (ok[k]) solver->inputs(&u[size_t(k) * p.M * p.nu]);
      } else {
        if (ok[k] != solver->ok() || iterations[k] != solver->iterations())
          fail("step " + std::to_string(k) + " differs between the passes");
        solve[k].push_back(t), update[k].push_back(t_update);
      }
      solver->recover();
    }
  }
  FILE* file = std::fopen((out + ".csv").c_str(), "w");
  if (!file) fail("cannot write " + out + ".csv");
  for (int k = 0; k < p.K; k++) {
    std::fprintf(file, "%d,%d,%d", k, ok[k], iterations[k]);
    for (const Vec* v : {&solve[k], &update[k]})
      for (double t : *v) std::fprintf(file, ",%.4f", t);
    std::fprintf(file, "\n");
  }
  std::fclose(file);
  file = std::fopen((out + ".u").c_str(), "wb");
  if (!file) fail("cannot write " + out + ".u");
  std::fwrite(u.data(), 8, u.size(), file);
  std::fclose(file);
  return 0;
}

template <class Solver>
int replay(int argc, char** argv) {
  if (argc < 3) fail("usage: DRIVER DUMP OUT [key=value ...]");
  Options opt;
  for (int i = 3; i < argc; i++) {
    const char* eq = std::strchr(argv[i], '=');
    if (!eq) fail(std::string("expected key=value: ") + argv[i]);
    opt.values[std::string(argv[i], eq - argv[i])] = eq + 1;
  }
  const bool split = opt("split", 0) != 0, stop = opt("stop", 0) != 0;
  if (stop && !split) fail("stop=1 without split=1");
  const Problem p(argv[1]);
  if (stop) return replay<Split<Solver, true>>(p, argv[2], opt);
  return split ? replay<Split<Solver, false>>(p, argv[2], opt) : replay<Solver>(p, argv[2], opt);
}
