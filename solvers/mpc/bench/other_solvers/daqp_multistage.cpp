// DAQP's solver for optimal control problems: the same active-set method with Riccati recursions on BLASFEO.
//   shift=1      let the working set move by one stage along with the problem
//   tol=         primal_tol (default: tolerance of the family)
//   max_iter=
#include <daqp/multistage.h>

#include "driver.hpp"

struct Daqp : Adapter {
  const Problem& p;
  DAQPWorkspace work{};
  DAQPResult result{};
  DAQPSettings settings;
  DAQPMultistage qp{};
  int shift;
  Vec A, B, Q, R, P, f, q, r, lower, upper, x, lam;  // bounds of [u; x] of stage k begin at k * (nu + nx)
  std::vector<int> nx, nu, nb, index;
  std::vector<double*> pA, pB, pb, pQ, pR, pq, pr, plb, pub;
  std::vector<int*> pidx;

  Daqp(const Problem& prob, Options& opt) : p(prob), A(p.A), B(p.B), P(p.P), f(p.f) {
    daqp_default_settings(&settings);
    settings.primal_tol = opt("tol", p.tol);
    settings.iter_limit = int(opt("max_iter", 100000));
    shift = opt("shift", 0) != 0 ? DAQP_MULTISTAGE_UPDATE_SHIFT : 0;
    const int M = p.M, n = p.nu + p.nx;
    Q.resize(p.nx * p.nx), R.resize(p.nu * p.nu);
    q.resize((M + 1) * p.nx), r.resize(M * p.nu), index.resize(n);
    for (int i = 0; i < p.nx; i++) Q[i * p.nx + i] = p.Q[i];
    for (int j = 0; j < p.nu; j++) R[j * p.nu + j] = p.R[j];
    for (int i = 0; i < n; i++) index[i] = i;
    lower.resize((M + 1) * n), upper.resize((M + 1) * n);
    for (int k = 0; k <= M; k++) {  // those of x_0 fix it
      nx.push_back(p.nx), nu.push_back(k < M ? p.nu : 0);
      nb.push_back(nu[k] + (k == 0 || p.state_box ? p.nx : 0));
      double *lo = &lower[k * n], *hi = &upper[k * n];
      if (k < M) std::copy_n(p.umin.data(), p.nu, lo), std::copy_n(p.umax.data(), p.nu, hi);
      if (k > 0) std::copy_n(p.xmin.data(), p.nx, lo + nu[k]), std::copy_n(p.xmax.data(), p.nx, hi + nu[k]);
      plb.push_back(lo), pub.push_back(hi), pidx.push_back(index.data());
      pA.push_back(A.data()), pB.push_back(B.data()), pb.push_back(f.data());
      pQ.push_back(k < M ? Q.data() : P.data()), pR.push_back(R.data());
      pq.push_back(&q[k * p.nx]), pr.push_back(k < M ? &r[k * p.nu] : nullptr);
    }
    qp.N = M, qp.nx = nx.data(), qp.nu = nu.data(), qp.nb = nb.data();
    qp.A = pA.data(), qp.B = pB.data(), qp.b = pb.data();
    qp.Q = pQ.data(), qp.R = pR.data(), qp.q = pq.data(), qp.r = pr.data();
    qp.idxb = pidx.data(), qp.lb = plb.data(), qp.ub = pub.data();
    if (daqp_multistage_pack(&qp)) fail("daqp_multistage_pack");
    x.resize(daqp_multistage_nz(&qp)), lam.resize(daqp_multistage_m(&qp));
  }
  ~Daqp() { release(), daqp_multistage_pack_free(&qp); }

  void release() {
    if (!work.settings) return;
    work.settings = nullptr;  // ours, not to be freed
    free_daqp_multistage(&work);
  }
  void reset() {  // a new workspace, set up with the problem of the first step
    release();
    work = DAQPWorkspace{};
    work.settings = &settings, result.x = x.data(), result.lam = lam.data();
    vectors(p.steps[0]);
    const int flag = setup_daqp_multistage(&qp, &work);
    if (flag < 0) fail("setup_daqp_multistage: " + std::to_string(flag));
  }
  void vectors(const Step& s) {
    for (int i = 0; i < p.nx; i++) lower[p.nu + i] = upper[p.nu + i] = s.x0[i];
    for (int k = 0; k < p.M; k++) {
      for (int j = 0; j < p.nu; j++) r[k * p.nu + j] = -p.Rref[j] * s.uref[k * p.nu + j];
      for (int i = 0; i < p.nx; i++) q[k * p.nx + i] = -p.Qref[i] * s.xref[k * p.nx + i];
    }
    double* last = &q[p.M * p.nx];
    for (int i = 0; i < p.nx; i++) {
      last[i] = 0;
      for (int j = 0; j < p.nx; j++) last[i] -= p.Pref[i * p.nx + j] * s.xref[p.M * p.nx + j];
    }
  }
  void update(const Step& s) {
    vectors(s);
    daqp_multistage_update(&work, shift);
  }
  void solve() { daqp_multistage_solve(&result, &work); }
  bool ok() { return result.exitflag > 0; }
  int iterations() { return result.iter; }
  void inputs(double* out) {
    for (int k = 0; k < p.M; k++) std::copy_n(&x[k * (p.nx + p.nu) + p.nx], p.nu, out + k * p.nu);
  }
};

int main(int argc, char** argv) { return replay<Daqp>(argc, argv); }
