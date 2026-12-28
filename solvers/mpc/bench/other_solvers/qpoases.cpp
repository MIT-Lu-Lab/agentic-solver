// qpOASES, parametric active-set method, on the condensed problem. A solve is a hotstart: it follows
// the path from the previous problem to the new one.
//   options=mpc|default|reliable    its predefined settings
//   tol=                            terminationTolerance (default: that of the predefined settings)
//   max_iter=                       working set changes
#include <qpOASES.hpp>

#include "driver.hpp"

struct QpOases : Adapter {
  const Problem& p;
  Condensed condensed;
  qpOASES::Options options;
  std::unique_ptr<qpOASES::QProblemB> bounded;  // bounds on the inputs only, or
  std::unique_ptr<qpOASES::QProblem> general;   // also constraints for the states
  Vec lb, ub, lo, hi;
  qpOASES::int_t max_iter, changes = 0;
  qpOASES::returnValue status = qpOASES::SUCCESSFUL_RETURN;

  QpOases(const Problem& prob, Options& opt) : p(prob), condensed(prob), lo(condensed.rows), hi(condensed.rows) {
    const std::string preset = opt.text("options", "mpc");
    if (preset == "mpc") options.setToMPC();
    else if (preset == "reliable") options.setToReliable();
    else if (preset != "default") fail("options=" + preset);
    options.terminationTolerance = opt("tol", options.terminationTolerance);
    options.printLevel = qpOASES::PL_NONE;
    max_iter = int(opt("max_iter", 10000));
    for (int k = 0; k < p.M; k++)
      lb.insert(lb.end(), p.umin.begin(), p.umin.end()), ub.insert(ub.end(), p.umax.begin(), p.umax.end());
  }
  // A new solver; it factorizes the Hessian in the first solve, so one with a zero linear term and
  // the inputs at the optimum of that problem comes before the clock starts.
  void reset() {
    const Vec zero(condensed.n);
    changes = max_iter;
    if (p.state_box) {
      std::fill(lo.begin(), lo.end(), -1), std::fill(hi.begin(), hi.end(), 1);
      general = std::make_unique<qpOASES::QProblem>(condensed.n, condensed.rows);
      general->setOptions(options);
      status = general->init(condensed.H.data(), zero.data(), condensed.G.data(), lb.data(), ub.data(), lo.data(),
                             hi.data(), changes);
    } else {
      bounded = std::make_unique<qpOASES::QProblemB>(condensed.n);
      bounded->setOptions(options);
      status = bounded->init(condensed.H.data(), zero.data(), lb.data(), ub.data(), changes);
    }
    if (status != qpOASES::SUCCESSFUL_RETURN) fail("initialization of qpOASES");
  }
  void prepare(const Step& s) {
    condensed.prepare(s);
    for (int i = 0; i < condensed.rows && p.state_box; i++)
      lo[i] = p.xmin[i % p.nx] - condensed.free[i], hi[i] = p.xmax[i % p.nx] - condensed.free[i];
  }
  void update(const Step&) {}
  void solve() {
    changes = max_iter;
    if (p.state_box)
      status = general->hotstart(condensed.g.data(), lb.data(), ub.data(), lo.data(), hi.data(), changes);
    else
      status = bounded->hotstart(condensed.g.data(), lb.data(), ub.data(), changes);
  }
  bool ok() { return status == qpOASES::SUCCESSFUL_RETURN; }
  int iterations() { return changes; }
  void inputs(double* out) {
    if (p.state_box) general->getPrimalSolution(out);
    else bounded->getPrimalSolution(out);
  }
};

int main(int argc, char** argv) { return replay<QpOases>(argc, argv); }
