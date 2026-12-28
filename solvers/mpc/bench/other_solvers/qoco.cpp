// QOCO, interior-point method for cone programs with a quadratic objective.
//   condense=N    eliminate the states up to this horizon (default 0: never), dense problem in the inputs then
//   tol=     abstol (default: tolerance of the family); reltol= (default 0)
//   warm=1   start from the previous primal solution
//   ruiz= refine= refine_tol=    iterations of the scaling and of the iterative refinement
//   max_iter=
extern "C" {
#include <qoco.h>
}

#include "driver.hpp"

struct Qoco : Adapter {
  const Problem& p;
  std::unique_ptr<Sparse> sparse;
  std::unique_ptr<Condensed> condensed;
  Vec c, b, h;
  Csc P, A, G;
  std::vector<int> cones;
  QOCOSolver* solver;
  bool warm, started = false;

  static QOCOCscMatrix view(Csc& m) {
    QOCOCscMatrix v;
    qoco_set_csc(&v, m.m, m.n, m.nnz(), m.x.data(), m.p.data(), m.i.data());
    return v;
  }

  Qoco(const Problem& prob, Options& opt) : p(prob), cones(prob.M, 3) {
    std::vector<Entry> cost, dynamics;
    if (p.M + 1 <= opt("condense", 0)) {
      condensed = std::make_unique<Condensed>(p);
      for (int i = 0; i < condensed->n; i++)
        for (int j = i; j < condensed->n; j++) cost.push_back({i, j, condensed->H[i * condensed->n + j]});
    } else {
      sparse = std::make_unique<Sparse>(p);
      cost = sparse->cost, dynamics = sparse->dynamics, b.resize(sparse->rows);
    }
    const int n = sparse ? sparse->n : condensed->n;
    const std::vector<Entry> rows = limits(p, n / p.M, h);
    c.resize(n);
    P = Csc(n, n, cost), A = Csc(int(b.size()), n, dynamics), G = Csc(int(h.size()), n, rows);
    QOCOSettings s;
    set_default_settings(&s);
    s.abstol = s.abstol_inacc = opt("tol", p.tol);
    s.reltol = s.reltol_inacc = opt("reltol", 0);
    s.max_iters = int(opt("max_iter", s.max_iters));
    s.ruiz_iters = int(opt("ruiz", s.ruiz_iters));
    s.max_ir_iters = int(opt("refine", s.max_ir_iters)), s.ir_tol = opt("refine_tol", s.ir_tol);
    s.verbose = 0;
    warm = opt("warm", 0) != 0;
    QOCOCscMatrix vP = view(P), vA = view(A), vG = view(G);
    prepare(p.steps[0]);
    vectors(p.steps[0]);
    solver = static_cast<QOCOSolver*>(std::malloc(sizeof(QOCOSolver)));
    if (qoco_setup(solver, n, int(h.size()), int(b.size()), &vP, c.data(), sparse ? &vA : nullptr,
                   sparse ? b.data() : nullptr, &vG, h.data(), 2 * p.nu * p.M, p.M, cones.data(), &s))
      fail("qoco_setup");
  }
  ~Qoco() { qoco_cleanup(solver); }
  void reset() { started = false; }
  void prepare(const Step& s) {
    if (condensed) condensed->prepare(s);
  }
  void vectors(const Step& s) {
    if (sparse) sparse->linear(s, c.data()), sparse->rhs(s, b.data());
    else c = condensed->g;
  }
  void update(const Step& s) {
    vectors(s);
    qoco_update_vector_data(solver, c.data(), sparse ? b.data() : nullptr, nullptr);
    if (warm) qoco_set_x0(solver, started ? solver->sol->x : nullptr);
  }
  void solve() { qoco_solve(solver); }
  bool ok() {
    started = solver->sol->status == QOCO_SOLVED;
    return started;
  }
  int iterations() { return solver->sol->iters; }
  void inputs(double* out) {
    if (sparse) sparse->inputs(solver->sol->x, out);
    else std::copy_n(solver->sol->x, condensed->n, out);
  }
};

int main(int argc, char** argv) { return replay<Qoco>(argc, argv); }
