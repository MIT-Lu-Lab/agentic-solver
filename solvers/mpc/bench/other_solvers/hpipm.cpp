// HPIPM, interior-point method on BLASFEO, for the optimal control problem or after condensing it.
//   merge=S     partial condensing, S stages become one; 1: none (default), 0: full condensing to a
//               dense problem
//   mode=speed_abs|speed|balance|robust
//   tol=        all residuals and the complementarity (default: tolerance of the family)
//   warm=0|1|2|3   cold, primal, primal and dual, hot (the previous solution as it is)
//   shift=1     start from the previous solution moved by one stage (not after condensing)
//   mu0= pred_corr= split_step= t0_init= max_iter= ric=(1 square root, 0 classical; not for dense problems)
extern "C" {
#include <blasfeo_d_aux.h>
#include <hpipm_d_cond.h>
#include <hpipm_d_dense_qp_ipm.h>
#include <hpipm_d_ocp_qp_ipm.h>
#include <hpipm_d_part_cond.h>
}

#include <functional>

#include "driver.hpp"

struct Hpipm : Adapter {
  const Problem& p;
  std::vector<void*> memory;
  // All zero at first: with mode=speed_abs the dense solver reads a flag that HPIPM never sets.
  d_ocp_qp_dim dim{}, part_dim{};
  d_ocp_qp qp{}, part_qp{};
  d_ocp_qp_sol sol{}, part_sol{};
  d_ocp_qp_ipm_arg arg{};
  d_ocp_qp_ipm_ws ws{};
  d_part_cond_qp_arg part_arg{};
  d_part_cond_qp_ws part_ws{};
  d_dense_qp_dim dense_dim{};
  d_dense_qp dense_qp{};
  d_dense_qp_sol dense_sol{};
  d_dense_qp_ipm_arg dense_arg{};
  d_dense_qp_ipm_ws dense_ws{};
  d_cond_qp_arg cond_arg{};
  d_cond_qp_ws cond_ws{};
  int blocks, warm_start, warm = 0, iter = 0, status = SUCCESS;
  bool shift;
  std::function<void()> renew_solution, renew_workspace;
  std::vector<int> block_size;
  Vec A, B, b, q, r;

  // Creates one of HPIPM's structures in new memory; the returned function creates it again.
  template <class Create>
  std::function<void()> allocate(size_t size, Create create) {
    void* m = std::aligned_alloc(64, (size + 63) / 64 * 64);
    memory.push_back(m);
    auto renew = [=] { create(std::memset(m, 0, size)); };
    renew();
    return renew;
  }

  Hpipm(const Problem& prob, Options& opt) : p(prob), A(p.nx * p.nx), B(p.nx * p.nu), b(p.nx), q(p.nx), r(p.nu) {
    describe();
    const int merge = int(opt("merge", 1));
    blocks = merge > 0 ? (p.M + merge - 1) / merge : 0;
    if (blocks > 0 && blocks < p.M) condense_partially();
    if (blocks == 0) condense();

    const std::map<std::string, hpipm_mode> modes{
        {"speed_abs", SPEED_ABS}, {"speed", SPEED}, {"balance", BALANCE}, {"robust", ROBUST}};
    const hpipm_mode mode = modes.at(opt.text("mode", "speed"));
    std::map<std::string, double> reals;
    std::map<std::string, int> ints{{"update_fact_exit", 0}};  // no factorization after the last iteration
    reals["tol_stat"] = reals["tol_eq"] = reals["tol_ineq"] = reals["tol_comp"] = opt("tol", p.tol);
    ints["iter_max"] = int(opt("max_iter", 100));
    if (opt.values.count("mu0")) reals["mu0"] = opt("mu0", 0);
    for (auto [key, field] : {std::pair("pred_corr", "pred_corr"), {"split_step", "split_step"},
                              {"t0_init", "t0_init"}, {"ric", "ric_alg"}})
      if (opt.values.count(key)) ints[field] = int(opt(key, 0));
    warm_start = int(opt("warm", 0)), shift = opt("shift", 0) != 0;
    auto set = [&](auto setter, auto* to) {
      for (auto& [field, value] : reals) setter(const_cast<char*>(field.c_str()), &value, to);
      for (auto& [field, value] : ints) setter(const_cast<char*>(field.c_str()), &value, to);
      to->stat_max = ints["iter_max"];
    };
    if (blocks > 0) {
      d_ocp_qp_dim* d = blocks < p.M ? &part_dim : &dim;
      allocate(d_ocp_qp_ipm_arg_memsize(d), [&](void* m) { d_ocp_qp_ipm_arg_create(d, &arg, m); });
      d_ocp_qp_ipm_arg_set_default(mode, &arg);
      set(d_ocp_qp_ipm_arg_set, &arg);
      renew_workspace = allocate(d_ocp_qp_ipm_ws_memsize(d, &arg),
                                 [=](void* m) { d_ocp_qp_ipm_ws_create(d, &arg, &ws, m); });
    } else {
      d_dense_qp_dim* d = &dense_dim;
      allocate(d_dense_qp_ipm_arg_memsize(d), [&](void* m) { d_dense_qp_ipm_arg_create(d, &dense_arg, m); });
      d_dense_qp_ipm_arg_set_default(mode, &dense_arg);
      set(d_dense_qp_ipm_arg_set, &dense_arg);
      renew_workspace = allocate(d_dense_qp_ipm_ws_memsize(d, &dense_arg),
                                 [=](void* m) { d_dense_qp_ipm_ws_create(d, &dense_arg, &dense_ws, m); });
    }
  }
  ~Hpipm() {
    for (void* m : memory) std::free(m);
  }

  void describe() {  // the optimal control problem; x_0 is not a variable
    const int M = p.M, nx = p.nx, nu = p.nu;
    allocate(d_ocp_qp_dim_memsize(M), [&](void* m) { d_ocp_qp_dim_create(M, &dim, m); });
    for (int k = 0; k <= M; k++) {
      d_ocp_qp_dim_set_nx(k, k > 0 ? nx : 0, &dim);
      d_ocp_qp_dim_set_nu(k, k < M ? nu : 0, &dim);
      d_ocp_qp_dim_set_nbu(k, k < M ? nu : 0, &dim);
      d_ocp_qp_dim_set_nbx(k, k > 0 && p.state_box ? nx : 0, &dim);
    }
    allocate(d_ocp_qp_memsize(&dim), [&](void* m) { d_ocp_qp_create(&dim, &qp, m); });
    renew_solution = allocate(d_ocp_qp_sol_memsize(&dim), [=](void* m) { d_ocp_qp_sol_create(&dim, &sol, m); });
    d_ocp_qp_set_all_zero(&qp);
    for (int i = 0; i < nx; i++) {  // column by column
      for (int j = 0; j < nx; j++) A[j * nx + i] = p.A[i * nx + j];
      for (int j = 0; j < nu; j++) B[j * nx + i] = p.B[i * nu + j];
    }
    Vec Q(nx * nx), R(nu * nu), P = p.P, f = p.f, umin = p.umin, umax = p.umax, xmin = p.xmin, xmax = p.xmax;
    for (int i = 0; i < nx; i++) Q[i * nx + i] = p.Q[i];
    for (int j = 0; j < nu; j++) R[j * nu + j] = p.R[j];
    std::vector<int> index(std::max(nx, nu));
    for (size_t i = 0; i < index.size(); i++) index[i] = int(i);
    int diagonal = 1;
    for (int k = 0; k <= M; k++) {
      if (k < M) {
        if (k > 0) d_ocp_qp_set_A(k, A.data(), &qp);
        d_ocp_qp_set_B(k, B.data(), &qp);
        d_ocp_qp_set_b(k, f.data(), &qp);
        d_ocp_qp_set_R(k, R.data(), &qp);
        d_ocp_qp_set_idxbu(k, index.data(), &qp);
        d_ocp_qp_set_lbu(k, umin.data(), &qp);
        d_ocp_qp_set_ubu(k, umax.data(), &qp);
        d_ocp_qp_set_diag_H_flag(k, &diagonal, &qp);
      }
      if (k == 0) continue;
      d_ocp_qp_set_Q(k, k < M ? Q.data() : P.data(), &qp);
      if (!p.state_box) continue;
      d_ocp_qp_set_idxbx(k, index.data(), &qp);
      d_ocp_qp_set_lbx(k, xmin.data(), &qp);
      d_ocp_qp_set_ubx(k, xmax.data(), &qp);
    }
  }
  void condense_partially() {
    block_size.resize(blocks + 1);
    allocate(d_ocp_qp_dim_memsize(blocks), [&](void* m) { d_ocp_qp_dim_create(blocks, &part_dim, m); });
    d_part_cond_qp_compute_block_size(p.M, blocks, block_size.data());
    d_part_cond_qp_compute_dim(&dim, block_size.data(), &part_dim);
    allocate(d_ocp_qp_memsize(&part_dim), [&](void* m) { d_ocp_qp_create(&part_dim, &part_qp, m); });
    renew_solution = allocate(d_ocp_qp_sol_memsize(&part_dim),
                              [=](void* m) { d_ocp_qp_sol_create(&part_dim, &part_sol, m); });
    allocate(d_part_cond_qp_arg_memsize(blocks), [&](void* m) { d_part_cond_qp_arg_create(blocks, &part_arg, m); });
    d_part_cond_qp_arg_set_default(&part_arg);
    allocate(d_part_cond_qp_ws_memsize(&dim, block_size.data(), &part_dim, &part_arg), [&](void* m) {
      d_part_cond_qp_ws_create(&dim, block_size.data(), &part_dim, &part_arg, &part_ws, m);
    });
    d_part_cond_qp_cond(&qp, &part_qp, &part_arg, &part_ws);
  }
  void condense() {
    allocate(d_dense_qp_dim_memsize(), [&](void* m) { d_dense_qp_dim_create(&dense_dim, m); });
    d_cond_qp_compute_dim(&dim, &dense_dim);
    allocate(d_dense_qp_memsize(&dense_dim), [&](void* m) { d_dense_qp_create(&dense_dim, &dense_qp, m); });
    renew_solution = allocate(d_dense_qp_sol_memsize(&dense_dim),
                              [=](void* m) { d_dense_qp_sol_create(&dense_dim, &dense_sol, m); });
    allocate(d_cond_qp_arg_memsize(), [&](void* m) { d_cond_qp_arg_create(&cond_arg, m); });
    d_cond_qp_arg_set_default(&cond_arg);
    allocate(d_cond_qp_ws_memsize(&dim, &cond_arg), [&](void* m) { d_cond_qp_ws_create(&dim, &cond_arg, &cond_ws, m); });
    d_cond_qp_cond(&qp, &dense_qp, &cond_arg, &cond_ws);
  }

  void reset() { set_warm(0); }
  void set_warm(int level) {
    warm = level;
    if (blocks > 0) d_ocp_qp_ipm_arg_set_warm_start(&warm, &arg);
    else d_dense_qp_ipm_arg_set_warm_start(&warm, &dense_arg);
  }
  void update(const Step& s) {
    const int nx = p.nx, nu = p.nu, M = p.M;
    for (int i = 0; i < nx; i++) b[i] = p.f[i];
    for (int j = 0; j < nx; j++)
      for (int i = 0; i < nx; i++) b[i] += A[j * nx + i] * s.x0[j];
    d_ocp_qp_set_b(0, b.data(), &qp);
    for (int k = 0; k <= M; k++) {
      const float* ref = s.xref + k * nx;
      if (k < M) {
        for (int j = 0; j < nu; j++) r[j] = -p.Rref[j] * s.uref[k * nu + j];
        d_ocp_qp_set_r(k, r.data(), &qp);
        for (int i = 0; i < nx; i++) q[i] = -p.Qref[i] * ref[i];
      } else {
        for (int i = 0; i < nx; i++) q[i] = 0;
        for (int i = 0; i < nx; i++)
          for (int j = 0; j < nx; j++) q[i] -= p.Pref[i * nx + j] * ref[j];
      }
      if (k > 0) d_ocp_qp_set_q(k, q.data(), &qp);
    }
    if (shift && blocks == M && warm > 0) move();
  }
  void solve() {
    if (blocks == p.M) {
      d_ocp_qp_ipm_solve(&qp, &sol, &arg, &ws);
    } else if (blocks > 0) {
      d_part_cond_qp_cond_rhs(&qp, &part_qp, &part_arg, &part_ws);
      d_ocp_qp_ipm_solve(&part_qp, &part_sol, &arg, &ws);
    } else {
      d_cond_qp_cond_rhs(&qp, &dense_qp, &cond_arg, &cond_ws);
      d_dense_qp_ipm_solve(&dense_qp, &dense_sol, &dense_arg, &dense_ws);
    }
  }
  bool ok() {
    if (blocks > 0) d_ocp_qp_ipm_get_status(&ws, &status), d_ocp_qp_ipm_get_iter(&ws, &iter);
    else d_dense_qp_ipm_get_status(&dense_ws, &status), d_dense_qp_ipm_get_iter(&dense_ws, &iter);
    set_warm(status == SUCCESS ? warm_start : 0);  // nothing to start from after a failure
    return status == SUCCESS;
  }
  void recover() {  // NaN from an infeasible problem would survive the cold start (as 0 * NaN)
    if (status != SUCCESS) renew_solution(), renew_workspace();
  }
  int iterations() { return iter; }
  void inputs(double* out) {
    if (blocks == 0) d_cond_qp_expand_sol(&qp, &dense_sol, &sol, &cond_arg, &cond_ws);
    else if (blocks < p.M) d_part_cond_qp_expand_sol(&qp, &part_sol, &sol, &part_arg, &part_ws);
    for (int k = 0; k < p.M; k++) d_ocp_qp_sol_get_u(k, &sol, out + k * p.nu);
  }
  // Moves the solution one stage forward in time; the last stage keeps its values.
  void move() {
    const int nx = p.nx, nu = p.nu, M = p.M, nb = nu + (p.state_box ? nx : 0);
    for (int k = 0; k + 1 < M; k++) {
      blasfeo_dveccp(nu + (k > 0 ? nx : 0), sol.ux + k + 1, 0, sol.ux + k, 0);
      blasfeo_dveccp(nx, sol.pi + k + 1, 0, sol.pi + k, 0);
      for (blasfeo_dvec* v : {sol.lam, sol.t}) {
        const int here = k > 0 ? nb : nu;  // lower, then upper bounds; stage 0 has no states
        blasfeo_dveccp(here, v + k + 1, 0, v + k, 0);
        blasfeo_dveccp(here, v + k + 1, nb, v + k, here);
      }
    }
  }
};

int main(int argc, char** argv) { return replay<Hpipm>(argc, argv); }
