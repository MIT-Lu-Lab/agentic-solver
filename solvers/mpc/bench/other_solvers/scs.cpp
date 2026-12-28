// SCS, operator splitting for cone programs with a quadratic objective. The factorization is done in
// the setup and repeated if the scale changes; a solve starts from the previous solution.
//   tol=     eps_abs (default: tolerance of the family); reltol= eps_rel (default 0)
//   box=1    bounds as one box cone instead of two inequalities each
//   scale= adaptive=0|1 diagonal=0|1 rho_x= alpha= normalize=0|1
//   lookback= interval=     Anderson acceleration, lookback=0: none
//   max_iter=
#include <scs.h>

#include "driver.hpp"

struct ScsAdapter : Adapter {
  const Problem& p;
  Sparse sparse;
  Vec c, b, upper, lower, x, y, s;
  Csc P, A;
  ScsMatrix mP, mA;
  ScsData data{};
  ScsCone cone{};
  ScsSettings settings;
  std::vector<int> cones;
  ScsWork* work = nullptr;
  ScsSolution solution;
  ScsInfo info{};
  bool started = false;

  ScsAdapter(const Problem& prob, Options& opt)
      : p(prob), sparse(prob), c(sparse.n), P(sparse.n, sparse.n, sparse.cost), cones(prob.M, 3) {
    std::vector<Entry> rows = sparse.dynamics;
    Vec h;
    const std::vector<Entry> G = limits(p, p.nu + p.nx, h);
    b.resize(sparse.rows);
    int row = sparse.rows;
    const int bounds = 2 * p.nu * p.M;
    if (opt("box", 0) != 0) {  // (1, u) in the box cone
      b.push_back(1), row++;
      for (int k = 0; k < p.M; k++)
        for (int j = 0; j < p.nu; j++) {
          rows.push_back({row++, sparse.u(k) + j, -1}), b.push_back(0);
          upper.push_back(p.umax[j]), lower.push_back(p.umin[j]);
        }
      cone.bsize = 1 + p.nu * p.M, cone.bu = upper.data(), cone.bl = lower.data();
    } else {
      for (const Entry& e : G)
        if (e.row < bounds) rows.push_back({row + e.row, e.col, e.value});
      b.insert(b.end(), h.begin(), h.begin() + bounds), row += bounds;
      cone.l = bounds;
    }
    for (const Entry& e : G)
      if (e.row >= bounds) rows.push_back({row + e.row - bounds, e.col, e.value});
    b.insert(b.end(), h.begin() + bounds, h.end()), row += 3 * p.M;
    cone.z = sparse.rows, cone.q = cones.data(), cone.qsize = p.M;
    A = Csc(row, sparse.n, rows);
    mP = {P.x.data(), P.i.data(), P.p.data(), P.m, P.n};
    mA = {A.x.data(), A.i.data(), A.p.data(), A.m, A.n};
    data.m = row, data.n = sparse.n, data.A = &mA, data.P = &mP, data.b = b.data(), data.c = c.data();
    scs_set_default_settings(&settings);
    settings.eps_abs = opt("tol", p.tol), settings.eps_rel = opt("reltol", 0);
    settings.scale = opt("scale", settings.scale), settings.rho_x = opt("rho_x", settings.rho_x);
    settings.alpha = opt("alpha", settings.alpha), settings.normalize = int(opt("normalize", settings.normalize));
    settings.adaptive_scale = int(opt("adaptive", settings.adaptive_scale));
    settings.adaptive_diag_scale = int(opt("diagonal", settings.adaptive_diag_scale));
    settings.acceleration_lookback = int(opt("lookback", settings.acceleration_lookback));
    settings.acceleration_interval = int(opt("interval", settings.acceleration_interval));
    settings.max_iters = int(opt("max_iter", settings.max_iters));
    settings.verbose = 0;
    x.resize(data.n), y.resize(data.m), s.resize(data.m);
    solution = {x.data(), y.data(), s.data()};
  }
  ~ScsAdapter() {
    if (work) scs_finish(work);
  }
  void reset() {  // the scale and the memory of the acceleration survive a solve, so set up again
    if (work) scs_finish(work);
    vectors(p.steps[0]);
    work = scs_init(&data, &cone, &settings);
    if (!work) fail("scs_init");
    started = false;
  }
  void vectors(const Step& step) {
    sparse.linear(step, c.data());
    sparse.rhs(step, b.data());
  }
  void update(const Step& step) {
    vectors(step);
    scs_update(work, b.data(), c.data());
  }
  void solve() { scs_solve(work, &solution, &info, started); }
  bool ok() {
    started = info.status_val == SCS_SOLVED;
    return started;
  }
  int iterations() { return info.iter; }
  void inputs(double* out) { sparse.inputs(x.data(), out); }
};

int main(int argc, char** argv) { return replay<ScsAdapter>(argc, argv); }
