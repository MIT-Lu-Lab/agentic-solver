// OSQP, operator splitting (ADMM). The factorization is done in the setup and only repeated if rho
// changes; a solve starts from the previous primal and dual solution.
//   form=sparse|condensed     inputs and states with the dynamics as equations, or inputs only
//   tol=                      eps_abs (default: tolerance of the family), eps_rel = 0
//   rho= sigma= alpha= scaling= check= adaptive=(0 off, 1 iterations, 3 KKT error) interval= gap=(0|1)
//   infeasible=               eps_prim_inf, of the test for infeasible problems
//   shift=1                   start from the previous solution moved by one stage
//   max_iter=
#include <osqp/osqp.h>

#include "driver.hpp"

struct Osqp : Adapter {
  const Problem& p;
  std::unique_ptr<Sparse> sparse;
  std::unique_ptr<Condensed> condensed;
  Csc P, A;
  OSQPSettings settings;
  OSQPSolver* solver = nullptr;
  bool shift, warm = false;
  Vec q, l, u, x, y;

  Osqp(const Problem& prob, Options& opt) : p(prob) {
    std::vector<Entry> cost, rows;
    const std::string form = opt.text("form", "sparse");
    auto bounds = [&](const Vec& lo, const Vec& hi) {
      for (int k = 0; k < p.M; k++) l.insert(l.end(), lo.begin(), lo.end()), u.insert(u.end(), hi.begin(), hi.end());
    };
    int n, row = 0;
    if (form == "sparse") {
      sparse = std::make_unique<Sparse>(p);
      n = sparse->n, cost = sparse->cost, rows = sparse->dynamics, row = sparse->rows;
      l.resize(row), u.resize(row);
      for (int k = 0; k < p.M; k++)
        for (int j = 0; j < p.nu; j++) rows.push_back({row++, sparse->u(k) + j, 1});
      for (int k = 1; k <= p.M && p.state_box; k++)
        for (int i = 0; i < p.nx; i++) rows.push_back({row++, sparse->x(k) + i, 1});
    } else if (form == "condensed") {
      condensed = std::make_unique<Condensed>(p);
      n = condensed->n;
      for (int j = 0; j < n; j++)
        for (int i = 0; i <= j; i++) cost.push_back({i, j, condensed->H[i * n + j]});
      for (; row < n; row++) rows.push_back({row, row, 1});
      for (int r = 0; r < condensed->rows && p.state_box; r++, row++)
        for (int j = 0; j < n; j++) rows.push_back({row, j, condensed->G[r * n + j]});
    } else {
      fail("form=" + form);
    }
    bounds(p.umin, p.umax);
    if (p.state_box) bounds(p.xmin, p.xmax);
    q.resize(n), x.resize(n), y.resize(row);
    P = Csc(n, n, cost), A = Csc(row, n, rows);
    OSQPSettings& s = settings;
    osqp_set_default_settings(&s);
    s.verbose = 0, s.polishing = 0, s.warm_starting = 1;
    s.eps_abs = opt("tol", p.tol), s.eps_rel = 0;
    s.eps_prim_inf = opt("infeasible", s.eps_prim_inf), s.max_iter = int(opt("max_iter", 100000));
    s.rho = opt("rho", s.rho);
    s.sigma = opt("sigma", s.sigma), s.alpha = opt("alpha", s.alpha);
    s.scaling = int(opt("scaling", s.scaling)), s.check_termination = int(opt("check", s.check_termination));
    s.adaptive_rho = int(opt("adaptive", 1)), s.adaptive_rho_interval = int(opt("interval", s.adaptive_rho_interval));
    s.check_dualgap = int(opt("gap", s.check_dualgap));
    shift = opt("shift", 0) != 0;
  }
  ~Osqp() { osqp_cleanup(solver); }
  void reset() {  // rho and what its rule remembers survive a cold start, so set up again
    osqp_cleanup(solver);
    prepare(p.steps[0]);
    vectors(p.steps[0]);
    OSQPCscMatrix mP{}, mA{};
    OSQPCscMatrix_set_data(&mP, P.m, P.n, P.nnz(), P.x.data(), P.i.data(), P.p.data());
    OSQPCscMatrix_set_data(&mA, A.m, A.n, A.nnz(), A.x.data(), A.i.data(), A.p.data());
    if (osqp_setup(&solver, &mP, q.data(), &mA, l.data(), u.data(), A.m, A.n, &settings)) fail("osqp_setup");
    warm = false;
  }
  void prepare(const Step& s) {
    if (condensed) condensed->prepare(s);
  }
  void vectors(const Step& s) {
    if (sparse) {
      sparse->linear(s, q.data());
      sparse->rhs(s, l.data());
      std::copy_n(l.data(), sparse->rows, u.data());
    } else {
      const int n = condensed->n;
      std::copy_n(condensed->g.data(), n, q.data());
      for (int r = 0; r < condensed->rows && p.state_box; r++) {
        l[n + r] = p.xmin[r % p.nx] - condensed->free[r];
        u[n + r] = p.xmax[r % p.nx] - condensed->free[r];
      }
    }
  }
  void update(const Step& s) {
    vectors(s);
    const bool bounds = sparse || p.state_box;
    osqp_update_data_vec(solver, q.data(), bounds ? l.data() : nullptr, bounds ? u.data() : nullptr);
    if (shift && warm) {
      move(solver->solution->x, x, {{0, sparse ? p.nu + p.nx : p.nu}});
      if (sparse) move(solver->solution->y, y, {{0, p.nx}, {sparse->rows, p.nu}, {sparse->rows + p.nu * p.M, p.nx}});
      else move(solver->solution->y, y, {{0, p.nu}, {condensed->n, p.nx}});
      osqp_warm_start(solver, x.data(), y.data());
    }
  }
  void solve() { osqp_solve(solver); }
  bool ok() {
    warm = solver->info->status_val == OSQP_SOLVED;
    return warm;
  }
  int iterations() { return int(solver->info->iter); }
  void inputs(double* out) {
    if (sparse) sparse->inputs(solver->solution->x, out);
    else std::copy_n(solver->solution->x, condensed->n, out);
  }

  // Blocks (begin, size per stage) of v, each M stages long, moved one stage forward in time.
  void move(const double* from, Vec& to, std::vector<std::pair<int, int>> blocks) {
    for (auto [begin, size] : blocks) {
      if (begin >= int(to.size())) break;
      std::copy_n(from + begin + size, size * (p.M - 1), &to[begin]);
      std::copy_n(from + begin + size * (p.M - 1), size, &to[begin + size * (p.M - 1)]);
    }
  }
};

int main(int argc, char** argv) { return replay<Osqp>(argc, argv); }
