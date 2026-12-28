// ECOS, interior-point method for cone programs with a linear objective; no warm start. The quadratic
// cost is moved to second-order cones, t >= 1/2 |W x - r|^2 with W'W = Q.
//   cost=stage|single    a cone for each stage or one for all
//   center=1|0           references in r (right-hand side of the cone) or in the linear objective
//   tol=     abstol, the duality gap (default: tolerance of the family); feastol= (default: tol)
//   gap_rel= reltol, a relative duality gap that suffices, too (default 0)
//   scale=   factor of the objective (default 1); refine= max_iter=
#include <ecos.h>

#include "driver.hpp"

struct Ecos : Adapter {
  const Problem& p;
  Sparse sparse;
  Vec c, b, h, q, W, WP;
  Csc A, G;
  Vec valuesA, valuesG;  // ECOS scales its matrices in place
  std::vector<int> cones;
  pwork* work;
  int n, first, flag = 0;  // variables, first row of the cones of the cost
  bool single, center;
  double scale;

  Ecos(const Problem& prob, Options& opt) : p(prob), sparse(prob), b(sparse.rows), q(sparse.n), cones(prob.M, 3) {
    const int nx = p.nx;
    single = opt.text("cost", "stage") == "single", center = opt("center", 1) != 0;
    scale = opt("scale", 1);
    for (double r : p.R)
      if (r != 0) fail("a cost of the inputs is not implemented");
    W.assign(nx * nx, 0);
    for (int i = 0; i < nx; i++) W[i * nx + i] = std::sqrt(p.Q[i]);
    WP = p.P;  // Cholesky factor, upper triangle
    for (int i = 0; i < nx; i++) {
      for (int l = 0; l < i; l++)
        for (int j = i; j < nx; j++) WP[i * nx + j] -= WP[l * nx + i] * WP[l * nx + j];
      const double d = std::sqrt(WP[i * nx + i]);
      for (int j = 0; j < nx; j++) WP[i * nx + j] = j < i ? 0 : WP[i * nx + j] / d;
    }
    std::vector<Entry> rows = limits(p, p.nu + p.nx, h);
    first = int(h.size()), n = sparse.n + (single ? 1 : p.M);
    for (int k = 1; k <= p.M; k++) {
      const int t = sparse.n + (single ? 0 : k - 1);
      if (!single || k == 1) {  // (t + 1, t - 1, sqrt(2) (W x - r))
        rows.push_back({int(h.size()), t, -1}), h.push_back(1);
        rows.push_back({int(h.size()), t, -1}), h.push_back(-1);
        cones.push_back(2);
      }
      const Vec& w = k < p.M ? W : WP;
      for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nx; j++) rows.push_back({int(h.size()), sparse.x(k) + j, -std::sqrt(2) * w[i * nx + j]});
        h.push_back(0);
      }
      cones.back() += nx;
    }
    G = Csc(int(h.size()), n, rows), A = Csc(sparse.rows, n, sparse.dynamics);
    valuesA = A.x, valuesG = G.x;
    c.assign(n, 0);
    vectors(p.steps[0]);
    work = ECOS_setup(n, G.m, A.m, 2 * p.nu * p.M, int(cones.size()), cones.data(), 0, G.x.data(), G.p.data(),
                      G.i.data(), A.x.data(), A.p.data(), A.i.data(), c.data(), h.data(), b.data());
    if (!work) fail("ECOS_setup");
    const double tol = opt("tol", p.tol);
    work->stgs->abstol = scale * tol, work->stgs->reltol = opt("gap_rel", 0);
    work->stgs->feastol = opt("feastol", tol);
    work->stgs->nitref = int(opt("refine", double(work->stgs->nitref)));
    work->stgs->maxit = int(opt("max_iter", 200));
    work->stgs->verbose = 0;
  }
  ~Ecos() { ECOS_cleanup(work, 0); }
  void vectors(const Step& s) {
    const int nx = p.nx;
    sparse.rhs(s, b.data());
    sparse.linear(s, q.data());
    for (int j = 0; j < n; j++) c[j] = j < sparse.n ? q[j] : 1;
    for (int j = 0; j < first; j++) h[j] = j < p.nu * p.M ? p.umax[j % p.nu] : j < 2 * p.nu * p.M ? -p.umin[j % p.nu] : 0;
    int row = first;
    for (int k = 1; k <= p.M; k++) {
      if (!single || k == 1) h[row++] = 1, h[row++] = -1;
      const Vec& w = k < p.M ? W : WP;
      double* ck = &c[sparse.x(k)];
      for (int i = 0; i < nx; i++) {  // r = W'^-1 (-q)
        double r = center ? -ck[i] : 0;
        for (int l = 0; l < i && center; l++) r += w[l * nx + i] * h[row + l] / std::sqrt(2);
        h[row + i] = center ? -std::sqrt(2) * r / w[i * nx + i] : 0;
      }
      for (int i = 0; i < nx && center; i++) ck[i] = 0;
      row += nx;
    }
    for (double& v : c) v *= scale;
  }
  void reset() {}
  void update(const Step& s) {
    vectors(s);
    G.x = valuesG, A.x = valuesA;
    ECOS_updateData(work, G.x.data(), A.x.data(), c.data(), h.data(), b.data());
  }
  void solve() { flag = int(ECOS_solve(work)); }
  bool ok() { return flag == ECOS_OPTIMAL; }
  int iterations() { return int(work->info->iter); }
  void inputs(double* out) { sparse.inputs(work->x, out); }
};

int main(int argc, char** argv) { return replay<Ecos>(argc, argv); }
