// DAQP, dual active-set method, on the condensed problem (dense, in the inputs). A solve starts from the
// working set of the previous one. With DAQP_SINGLE_PRECISION in single precision, like the library then.
//   tol=         primal_tol (default: tolerance of the family)
//   max_iter=
#include <daqp/api.h>
#include <daqp/utils.h>

#include "driver.hpp"

struct Daqp : Adapter {
  const Problem& p;
  CondensedOf<c_float> condensed;
  DAQPWorkspace work{};
  DAQPResult result{};
  DAQPSettings settings;
  DAQPProblem qp{};
  std::vector<c_float> x, lam, lower, upper;  // bounds of the inputs, then those of the states
  std::vector<int> sense;

  Daqp(const Problem& prob, Options& opt) : p(prob), condensed(prob) {
    daqp_default_settings(&settings);
    settings.primal_tol = opt("tol", p.tol);
    settings.iter_limit = int(opt("max_iter", 100000));
    const int n = condensed.n, m = n + (p.state_box ? condensed.rows : 0);
    x.resize(n), lam.resize(m), lower.resize(m), upper.resize(m), sense.resize(m);
    for (int i = 0; i < n; i++) lower[i] = p.umin[i % p.nu], upper[i] = p.umax[i % p.nu];
    qp.n = n, qp.m = m, qp.ms = n;
    qp.H = condensed.H.data(), qp.f = condensed.g.data(), qp.A = condensed.G.data();
    qp.bupper = upper.data(), qp.blower = lower.data(), qp.sense = sense.data();
  }
  ~Daqp() { release(); }

  void release() {
    if (!work.settings) return;
    work.settings = nullptr;  // ours, not to be freed
    free_daqp_workspace(&work), free_daqp_ldp(&work);
  }
  void reset() {  // a new workspace, set up with the problem of the first step
    release();
    work = DAQPWorkspace{};
    work.settings = &settings, result.x = x.data(), result.lam = lam.data();
    condensed.prepare(p.steps[0]);
    bounds();
    const int flag = setup_daqp(&qp, &work, nullptr);
    if (flag < 0) fail("setup_daqp: " + std::to_string(flag));
  }
  void bounds() {
    for (int i = 0; i < condensed.rows && p.state_box; i++) {
      lower[condensed.n + i] = c_float(p.xmin[i % p.nx]) - condensed.free[i];
      upper[condensed.n + i] = c_float(p.xmax[i % p.nx]) - condensed.free[i];
    }
  }
  void prepare(const Step& s) { condensed.prepare(s); }
  void update(const Step&) {
    bounds();
    daqp_update_ldp(DAQP_UPDATE_v + (p.state_box ? DAQP_UPDATE_d : 0), &work, &qp);
  }
  void solve() { daqp_solve(&result, &work); }
  bool ok() { return result.exitflag > 0; }
  int iterations() { return result.iter; }
  void inputs(double* out) { std::copy(x.begin(), x.end(), out); }
};

int main(int argc, char** argv) { return replay<Daqp>(argc, argv); }
