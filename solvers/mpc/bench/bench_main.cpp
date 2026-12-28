// Benchmark of one configuration (family and size fixed at compile time): TinyMPC versus ampc.
//
//   bench_<name> [--reps R] [--seed S] [--trace FILE] [--dump FILE] [--steps FILE]
//
// Two protocols are run:
//  "trace":  the instances visited by TinyMPC's own closed loop are recorded and both solvers
//            solve this identical sequence, each warm started from its own previous solution;
//  "closed": every solver controls the plant itself, as in the original benchmark.
// Per-step times are medians over R repetitions of the whole sequence. One CSV line per protocol
// and solver is printed.
//
// --dump writes instances and solutions for verify.py, --steps the time of every repetition of every
// step and of ampc's setup. --trace takes the instances of "trace" from the dump of another
// executable, so that TinyMPC builds that need their own executable solve the same sequence.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ampc/solver.hpp"
#include "timer.hpp"
#include FAMILY_HEADER

using Step = Family::Step;
using Result = Family::Result;
constexpr int NX = Family::NX, NU = Family::NU, N = Family::N, K = Family::kSteps;

// The unmodified TinyMPC sources are compiled with several optimization flags; the fastest build of
// each configuration serves as the baseline. Eigen's data layout depends on the instruction set, so
// the plain -O3 build (TinyMPC's default) lives in an executable of its own: bench_<name>_o3.
// Likewise bench_<name>_euclid runs TinyMPC with a corrected cone projection.
struct TinyBuild {
  const char* name;
  int (*solve)(TinySolver*);
};
#ifdef BASELINE_SOLVE
extern "C" int BASELINE_SOLVE(TinySolver*);
constexpr TinyBuild kTinyBuilds[] = {{BASELINE_NAME, BASELINE_SOLVE}};
constexpr bool kRunAmpc = false;
#else
extern "C" int tiny_solve_native(TinySolver*);
extern "C" int tiny_solve_ofast(TinySolver*);
constexpr TinyBuild kTinyBuilds[] = {{"tinympc-native", tiny_solve_native},
                                     {"tinympc-ofast", tiny_solve_ofast}};
constexpr bool kRunAmpc = true;
#endif

struct TinyAdapter {
  Family& fam;
  int (*solve_fn)(TinySolver*);
  void reset() { fam.tiny_reset(); }
  void load(const Step& s) {
    std::copy(s.x0, s.x0 + NX, fam.work.x.data());
    std::copy(std::begin(s.xref), std::end(s.xref), fam.work.Xref.data());
    std::copy(std::begin(s.uref), std::end(s.uref), fam.work.Uref.data());
  }
  void solve(const Step&) { status = solve_fn(&fam.solver); }
  const float* u0() const { return fam.work.u.data(); }
  void extract(Result& r) const {
    std::memset(&r, 0, sizeof r);
    std::copy(fam.work.x.data(), fam.work.x.data() + NX * N, r.x);
    std::copy(fam.work.u.data(), fam.work.u.data() + NU * (N - 1), r.u);
    fam.tiny_duals(r);
    r.iter = fam.work.iter;
    r.status = status;
  }
  int status = 0;
};

struct AmpcAdapter {
  Family& fam;
  Step cur;
  ampc::Solver<NX, NU, N> solver;
  ampc::Info info;
  float x[NX * N], u[NU * (N - 1)];
  explicit AmpcAdapter(Family& f) : fam(f) {
    ampc::Options opt;
    opt.tol_pri = opt.tol_dua = Family::kTol;
    solver.setup(f.problem(), opt);
  }
  void reset() { solver.reset(); }
  void load(const Step& s) { cur = s; }
  void solve(const Step&) {
    info = solver.solve(cur.x0, cur.xref, Family::kHasUref ? cur.uref : nullptr, x, u);
  }
  const float* u0() const { return u; }
  void extract(Result& r) const {
    std::memset(&r, 0, sizeof r);
    std::copy(x, x + NX * N, r.x);
    std::copy(u, u + NU * (N - 1), r.u);
    solver.duals(r.lam_u, r.lam_x + NX, r.lam_cone);
    r.iter = info.iters;
    r.status = int(info.status);
  }
};

struct Run {
  std::vector<Step> steps = std::vector<Step>(K);
  std::vector<Result> results = std::vector<Result>(K);
  std::vector<std::vector<double>> t = std::vector<std::vector<double>>(K);
};

template <class S>
void closed_loop(Family& fam, S& s, Run& run) {
  fam.tiny_reset();  // also provides the plant model
  s.reset();
  fam.sim_reset();
  for (int k = 0; k < K; k++) {
    fam.make_step(k, run.steps[k]);
    s.load(run.steps[k]);
    s.solve(run.steps[k]);
    s.extract(run.results[k]);
    fam.advance(s.u0());
  }
}

template <class S>
void replay(S& s, Run& run, bool record) {
  s.reset();
  for (int k = 0; k < K; k++) {
    s.load(run.steps[k]);
    const uint64_t a = bench::tic();
    s.solve(run.steps[k]);
    const uint64_t b = bench::toc();
    if (record) s.extract(run.results[k]);
    else run.t[k].push_back(double(b - a - bench::timer_overhead()) * bench::tsc_ns() * 1e-3);
  }
}

// mask: restrict statistics to steps that TinyMPC solved to tolerance.
void report(const char* protocol, const char* solver, Run& run, const std::vector<Result>* mask) {
  std::vector<double> med;
  double iters = 0, max_warm = 0;  // max_warm: without the cold start in the first step
  int max_iter = 0, solved = 0;
  for (int k = 0; k < K; k++) {
    if (mask && (*mask)[k].status != 0) continue;
    auto t = run.t[k];
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    med.push_back(t[t.size() / 2]);
    if (k > 0) max_warm = std::max(max_warm, med.back());
    iters += run.results[k].iter;
    max_iter = std::max(max_iter, run.results[k].iter);
    solved += run.results[k].status == 0;
  }
  const int n = int(med.size());
  if (!n) return;
  double mean = 0;
  for (double v : med) mean += v / n;
  std::sort(med.begin(), med.end());
  std::printf("%s,%d,%d,%d,%s,%s,%d,%d,%.2f,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n", Family::kName, NX, NU, N,
              protocol, solver, n, solved, iters / n, max_iter, mean, med[n / 2],
              med[std::min(n - 1, int(0.99 * n))], med[n - 1], max_warm);
}

struct NamedRun {
  std::string protocol, solver;
  const Run* run;
};

FILE* open_file(const char* path, const char* mode) {
  FILE* f = std::fopen(path, mode);
  if (!f) std::perror(path), std::exit(1);
  return f;
}

void dump(const char* path, const ampc::Problem<NX, NU, N>& p, const std::vector<NamedRun>& runs) {
  FILE* f = open_file(path, "wb");
  const int hdr[5] = {NX, NU, N, K, int(runs.size())};
  std::fwrite(hdr, 4, 5, f);
  for (const NamedRun& r : runs) {
    char name[32] = {};
    std::snprintf(name, sizeof name, "%s/%s", r.protocol.c_str(), r.solver.c_str());
    std::fwrite(name, 1, sizeof name, f);
  }
  auto w = [&](const auto& a) { std::fwrite(a.data(), 8, a.size(), f); };
  w(p.A); w(p.B); w(p.f); w(p.Q); w(p.R); w(p.P); w(p.Qref); w(p.Rref); w(p.Pref);
  w(p.umin); w(p.umax); w(p.xmin); w(p.xmax);
  const double misc[4] = {double(p.state_box), p.input_cone ? p.cone_mu : 0.0, Family::kTol,
                          Family::kTinyRho};
  std::fwrite(misc, 8, 4, f);
  for (const NamedRun& r : runs) {
    std::fwrite(r.run->steps.data(), sizeof(Step), K, f);
    std::fwrite(r.run->results.data(), sizeof(Result), K, f);
  }
  std::fclose(f);
}

// The instances of the first run in a dump.
void load_trace(const char* path, std::vector<Step>& steps) {
  FILE* f = open_file(path, "rb");
  int hdr[5];
  const bool ok = std::fread(hdr, 4, 5, f) == 5 && hdr[0] == NX && hdr[1] == NU && hdr[2] == N &&
                  hdr[3] == K &&
                  !std::fseek(f, -long(hdr[4] * K * (sizeof(Step) + sizeof(Result))), SEEK_END) &&
                  std::fread(steps.data(), sizeof(Step), K, f) == size_t(K);
  std::fclose(f);
  if (!ok) std::fprintf(stderr, "%s does not fit this configuration\n", path), std::exit(1);
}

// One line per step: protocol, solver, step, iterations, status, times of all repetitions in us.
void write_steps(const char* path, const std::vector<NamedRun>& runs,
                 const std::vector<double>& setup) {
  FILE* f = open_file(path, "w");
  auto line = [f](const char* protocol, const char* solver, int k, int iter, int status,
                  const std::vector<double>& times) {
    std::fprintf(f, "%s,%s,%d,%d,%d", protocol, solver, k, iter, status);
    for (double t : times) std::fprintf(f, ",%.4f", t);
    std::fprintf(f, "\n");
  };
  if (!setup.empty()) line("setup", "ampc", 0, 0, 0, setup);
  for (const NamedRun& r : runs)
    for (int k = 0; k < K; k++)
      line(r.protocol.c_str(), r.solver.c_str(), k, r.run->results[k].iter, r.run->results[k].status,
           r.run->t[k]);
  std::fclose(f);
}

// Time of setup(), which detects the structure and precomputes everything independent of x0 and of
// the references. The infinite-horizon cost-to-go is part of the problem data.
std::vector<double> time_setup(const Family& fam, int reps) {
  const auto problem = fam.problem();
  ampc::Options opt;
  opt.tol_pri = opt.tol_dua = Family::kTol;
  std::vector<double> times;
  for (int r = 0; r < reps; r++) {
    auto solver = std::make_unique<ampc::Solver<NX, NU, N>>();
    const uint64_t a = bench::tic();
    solver->setup(problem, opt);
    const uint64_t b = bench::toc();
    times.push_back(double(b - a - bench::timer_overhead()) * bench::tsc_ns() * 1e-3);
  }
  return times;
}

int main(int argc, char** argv) {
  int reps = 21;
  const char *dump_path = nullptr, *trace_path = nullptr, *steps_path = nullptr;
  auto fam = std::make_unique<Family>();
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
    if (!std::strcmp(argv[i], "--dump")) dump_path = argv[i + 1];
    if (!std::strcmp(argv[i], "--trace")) trace_path = argv[i + 1];
    if (!std::strcmp(argv[i], "--steps")) steps_path = argv[i + 1];
    if (!std::strcmp(argv[i], "--seed")) fam->seed = unsigned(std::atol(argv[i + 1]));
  }
  auto ours = std::make_unique<AmpcAdapter>(*fam);
  std::vector<TinyAdapter> tiny;
  for (const TinyBuild& b : kTinyBuilds) tiny.push_back({*fam, b.solve});

  std::vector<Run> tiny_run(tiny.size());
  Run trace_run, closed_run;
  if (trace_path) {
    load_trace(trace_path, tiny_run[0].steps);
    replay(tiny[0], tiny_run[0], true);
  } else {
    closed_loop(*fam, tiny[0], tiny_run[0]);
  }
  trace_run.steps = tiny_run[0].steps;
  for (size_t i = 1; i < tiny.size(); i++) {
    tiny_run[i].steps = tiny_run[0].steps;
    replay(tiny[i], tiny_run[i], true);
  }
  if (kRunAmpc) {
    replay(*ours, trace_run, true);
    closed_loop(*fam, *ours, closed_run);
  }
  std::vector<NamedRun> runs;
  for (size_t i = 0; i < tiny.size(); i++)
    runs.push_back({"trace", kTinyBuilds[i].name, &tiny_run[i]});
  if (kRunAmpc) {
    runs.push_back({"trace", "ampc", &trace_run});
    runs.push_back({"closed", "ampc", &closed_run});
  }
  if (dump_path) dump(dump_path, fam->problem(), runs);

  for (int r = 0; r < reps; r++) {
    for (size_t i = 0; i < tiny.size(); i++) replay(tiny[i], tiny_run[i], false);
    if (kRunAmpc) {
      replay(*ours, trace_run, false);
      replay(*ours, closed_run, false);
    }
  }
  if (!reps) return 0;
  if (steps_path)
    write_steps(steps_path, runs, kRunAmpc ? time_setup(*fam, reps) : std::vector<double>());
  const auto& mask = tiny_run[0].results;
  for (const std::vector<Result>* m : {(const std::vector<Result>*)nullptr, &mask}) {
    const char* protocol = m ? "trace_solved" : "trace";
    for (size_t i = 0; i < tiny.size(); i++) report(protocol, kTinyBuilds[i].name, tiny_run[i], m);
    if (kRunAmpc) report(protocol, "ampc", trace_run, m);
  }
  if (kRunAmpc) report("closed", "ampc", closed_run, nullptr);
}
