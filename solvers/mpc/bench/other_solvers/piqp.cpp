// PIQP, proximal interior-point method. It has no warm start.
//   kkt=multistage                         block factorization along the horizon, on BLASFEO
//   kkt=ldlt|ldlt_eq|ldlt_ineq|ldlt_cond   general sparse factorization, with parts eliminated
//   kkt=dense                              dense factorization of the condensed problem
//   tol=     residuals and duality gap, absolute (default: tolerance of the family)
//   gap_rel= relative duality gap that suffices, too (default 0)
//   scaling= iterations of the preconditioner; rho= delta= tau= max_iter=
#include <piqp/piqp.hpp>

#include "driver.hpp"

using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
using Vector = Eigen::VectorXd;
using SparseMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

struct Piqp : Adapter {
  const Problem& p;
  std::unique_ptr<Sparse> sparse;
  std::unique_ptr<Condensed> condensed;
  piqp::SparseSolver<double> sparse_solver;
  piqp::DenseSolver<double> dense_solver;
  Vector c, b, lo, hi, xl, xu;
  int status = 0;

  static SparseMatrix matrix(int m, int n, const std::vector<Entry>& entries) {
    std::vector<Eigen::Triplet<double>> t;
    for (const Entry& e : entries)
      if (e.value != 0) t.emplace_back(e.row, e.col, e.value);
    SparseMatrix a(m, n);
    a.setFromTriplets(t.begin(), t.end());
    return a;
  }

  Piqp(const Problem& prob, Options& opt) : p(prob) {
    const std::map<std::string, piqp::KKTSolver> kinds{
        {"multistage", piqp::KKTSolver::sparse_multistage}, {"ldlt", piqp::KKTSolver::sparse_ldlt},
        {"ldlt_eq", piqp::KKTSolver::sparse_ldlt_eq_cond},  {"ldlt_ineq", piqp::KKTSolver::sparse_ldlt_ineq_cond},
        {"ldlt_cond", piqp::KKTSolver::sparse_ldlt_cond},   {"dense", piqp::KKTSolver::dense_cholesky}};
    const piqp::KKTSolver kind = kinds.at(opt.text("kkt", "multistage"));
    const bool dense = kind == piqp::KKTSolver::dense_cholesky;
    piqp::Settings<double>& s = dense ? dense_solver.settings() : sparse_solver.settings();
    s.kkt_solver = kind;
    s.eps_abs = s.eps_duality_gap_abs = opt("tol", p.tol);
    s.eps_rel = 0, s.eps_duality_gap_rel = opt("gap_rel", 0);
    s.preconditioner_iter = int(opt("scaling", s.preconditioner_iter));
    s.preconditioner_reuse_on_update = true;  // the matrices never change
    s.rho_init = opt("rho", s.rho_init), s.delta_init = opt("delta", s.delta_init), s.tau = opt("tau", s.tau);
    s.max_iter = int(opt("max_iter", s.max_iter));
    s.compute_timings = false;

    using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    if (dense) {
      condensed = std::make_unique<Condensed>(p);
      const int n = condensed->n;
      const Matrix H = Eigen::Map<Rows>(condensed->H.data(), n, n);
      c.setZero(n), xl.resize(n), xu.resize(n);
      for (int i = 0; i < n; i++) xl[i] = p.umin[i % p.nu], xu[i] = p.umax[i % p.nu];
      if (p.state_box) {
        const Matrix G = Eigen::Map<Rows>(condensed->G.data(), condensed->rows, n);
        lo.setConstant(condensed->rows, -1), hi.setConstant(condensed->rows, 1);
        dense_solver.setup(H, c, piqp::nullopt, piqp::nullopt, G, lo, hi, xl, xu);
      } else {
        dense_solver.setup(H, c, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, piqp::nullopt, xl, xu);
      }
    } else {
      sparse = std::make_unique<Sparse>(p);
      c.setZero(sparse->n), b.setZero(sparse->rows);
      xl.setConstant(sparse->n, -PIQP_INF), xu.setConstant(sparse->n, PIQP_INF);
      for (int k = 0; k < p.M; k++) {
        for (int j = 0; j < p.nu; j++) xl[sparse->u(k) + j] = p.umin[j], xu[sparse->u(k) + j] = p.umax[j];
        for (int i = 0; i < p.nx && p.state_box; i++)
          xl[sparse->x(k + 1) + i] = p.xmin[i], xu[sparse->x(k + 1) + i] = p.xmax[i];
      }
      sparse_solver.setup(matrix(sparse->n, sparse->n, sparse->cost), c,
                          matrix(sparse->rows, sparse->n, sparse->dynamics), b, piqp::nullopt, piqp::nullopt,
                          piqp::nullopt, xl, xu);
    }
  }
  void reset() {}
  void prepare(const Step& s) {
    if (condensed) condensed->prepare(s);
  }
  void update(const Step& s) {
    const auto none = piqp::nullopt;
    if (sparse) {
      sparse->linear(s, c.data());
      sparse->rhs(s, b.data());
      sparse_solver.update(none, c, none, b);
      return;
    }
    c = Eigen::Map<Vector>(condensed->g.data(), condensed->n);
    if (p.state_box) {
      for (int i = 0; i < condensed->rows; i++)
        lo[i] = p.xmin[i % p.nx] - condensed->free[i], hi[i] = p.xmax[i % p.nx] - condensed->free[i];
      dense_solver.update(none, c, none, none, none, lo, hi);
    } else {
      dense_solver.update(none, c);
    }
  }
  void solve() { status = sparse ? sparse_solver.solve() : dense_solver.solve(); }
  bool ok() { return status == piqp::PIQP_SOLVED; }
  int iterations() { return int(sparse ? sparse_solver.result().info.iter : dense_solver.result().info.iter); }
  void inputs(double* out) {
    if (sparse) sparse->inputs(sparse_solver.result().x.data(), out);
    else std::copy_n(dense_solver.result().x.data(), condensed->n, out);
  }
};

int main(int argc, char** argv) { return replay<Piqp>(argc, argv); }
