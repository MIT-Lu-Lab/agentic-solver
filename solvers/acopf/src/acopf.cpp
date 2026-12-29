/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Structure-exploiting interior-point solver for polar AC optimal power flow.
// Model = PGLib-OPF / PowerModels "ACP" formulation:
//   min  sum c2 pg^2 + c1 pg + c0
//   s.t. AC power balance, |S_from| <= rate_a, |S_to| <= rate_a,
//        angmin <= th_i - th_j <= angmax, vmin<=v<=vmax, pg/qg boxes, th_ref = 0
// Everything but (theta, v, lambda_p, lambda_q) of each bus is eliminated, so each
// Newton system is a 4x4-tile matrix with exactly the sparsity of the grid.
#include <malloc.h>
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>

#include "kkt.hpp"

using std::vector;
using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static constexpr double INF = 1e300;

// ------------------------------------------------------------------ options --
struct Opt {
  // command line
  int threads = 4, max_iter = 300, verbose = 0;
  double tol = 1e-6;             // primal (p.u.), scaled dual and complementarity
  double gaptol = 1e-5;          // sum of the complementarity products relative to |objective|
  double mu0 = 10;               // first barrier parameter
  std::string sol, save, start;  // files: solution; full state to start another case from; state to start from
  int chain = 0;                 // start each case from the solution of the one before it

  double fscale = 100;          // max |objective gradient| after scaling
  double ulps = 4, dumax = 10;  // a dual residual up to dumax x tol is evaluated again in extended precision if ulps
                                // rounding errors explain it
  // starting point: a least-flow power-flow step with softened balance rows
  double ytie = 1e3;  // |y| above which buses start at a common voltage
  double init_wth = 1e-6, init_wdiff = 1, init_wv = 100, init_vmin = 0.2;
  double init_sp = 100, init_sq = 100;  // softness of the P and Q balance
  double finit = 0.7;                   // start flows inside this share of the rating
  // barrier
  double keps = 10, kmu = 0.2, thmu = 1.5, mufac = 20;
  double kappa = 100, kapf = 1e6, kapmu = 1e-4;  // bound multipliers stay within kappa of mu / slack; within kapf once
                                                 // mu <= kapmu, where the tight limit would undo the last, large drops
  // step length and line search
  double tau = 0.99, tauc = 0.9, thclip = 0.9;  // fraction to the boundary; the same for clipped steps, and their
                                                // required decrease
  int soc = 4, maxfail = 10;                    // second-order corrections; failed searches in a row
  int jam = 3;                                  // watchdog after this many heavily cut steps
  double dthmax = 1;                            // largest change of an angle difference (rad)
  int ncor = 2;                                 // centrality correctors per iteration
  double cdel = 0.3, cbeta = 0.1;
  // recovery: recentre at a larger mu after `stall` iterations without progress (error not below prog x best)
  int stall = 8, maxraise = 4;
  double prog = 0.7, raise = 1e3, kraise = 1e2;
  // recovery: restart from the current grid state after npin steps shorter than pin
  int npin = 3, maxrestart = 10;
  double pin = 1e-2, push = 0.1, pinmu = 10;
  // negative curvature: once mu <= lmu, up to lfix tries with a shift of the buses at fault only, before shifting all
  int lfix = 6, lmaxn = 8;
  double lsup = 0.1, lfac = 2, lgrow = 8, lmu = 0.1;
  // linear algebra
  double dw0 = 1e-4;                         // first inertia shift
  double hmin = 1e-8;                        // smallest generator curvature
  double regc = 1e-10;                       // regularization seen by the factors only
  double stiff = 1e7, stiffcap = 1e9;        // see Acopf::Stiff
  int refine = 20, kspace = 20;              // iterations and stored directions of the iterative solver
  double eta = 1e-1, etas = 1e-1, dcap = 1;  // its tolerance relative to the KKT residual and to the slack size; cap
  // warm start
  double wmu = 1e-4, wmu2 = 2e-3;  // barrier parameter to start from, and to try next
  double wacc = 0.1;               // a start is kept if one of its first wtry steps is at least wacc
  int wtry = 2;
};

// One settled point of a solve: the iterate when the barrier subproblem of parameter mu was solved,
// in units that do not depend on scaling or ordering. Buses go by number, generators and branches
// by their row in the case file.
struct State {
  double mu = 0;
  vector<int> bus, gen, br;
  vector<double> vb, vg, vl;  // th v lamP lamQ zl_v zu_v | p q zl_p zu_p zl_q zu_q | y_from y_to zl_angle zu_angle
};
// A solve for later warm starts: its settled points, from large to small mu.
struct States {
  vector<State> at;
  int cold = 0;  // iterations of the last solve from scratch
  bool write(const char* fn) const {
    FILE* f = std::fopen(fn, "wb");
    if (!f) return false;
    std::fprintf(f, "acopf-state 2 %zu %d\n", at.size(), cold);
    bool ok = true;
    auto put = [&](const auto& v) { ok = ok && std::fwrite(v.data(), sizeof(v[0]), v.size(), f) == v.size(); };
    for (const State& s : at) {
      const uint64_t n[3] = {s.bus.size(), s.gen.size(), s.br.size()};
      ok = ok && std::fwrite(n, sizeof n, 1, f) == 1 && std::fwrite(&s.mu, sizeof s.mu, 1, f) == 1;
      put(s.bus);
      put(s.gen);
      put(s.br);
      put(s.vb);
      put(s.vg);
      put(s.vl);
    }
    return (std::fclose(f) == 0) && ok;
  }
  bool read(const char* fn) {
    FILE* f = std::fopen(fn, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::rewind(f);
    size_t m = 0;
    bool ok = std::fscanf(f, "acopf-state 2 %zu %d", &m, &cold) == 2 && std::fgetc(f) == '\n' && m > 0 && m < 100;
    at.clear();
    auto get = [&](auto& v, size_t c) {
      v.resize(c);
      ok = ok && std::fread(v.data(), sizeof(v[0]), c, f) == c;
    };
    for (size_t i = 0; ok && i < m; ++i) {
      State s;
      uint64_t n[3];
      ok = std::fread(n, sizeof n, 1, f) == 1 && std::fread(&s.mu, sizeof s.mu, 1, f) == 1 && s.mu > 0 &&
           std::isfinite(s.mu);
      for (uint64_t c : n) ok = ok && c <= (uint64_t)size / 4;
      if (!ok) break;
      get(s.bus, n[0]);
      get(s.gen, n[1]);
      get(s.br, n[2]);
      get(s.vb, 6 * n[0]);
      get(s.vg, 6 * n[1]);
      get(s.vl, 4 * n[2]);
      for (auto* v : {&s.vb, &s.vg, &s.vl})
        for (double x : *v) ok = ok && std::fabs(x) < 1e300;
      for (auto* v : {&s.bus, &s.gen, &s.br})
        for (int x : *v) ok = ok && (v == &s.bus || x >= 0);
      at.push_back(std::move(s));
    }
    std::fclose(f);
    return ok;
  }
  // the settled point with mu closest to the wanted value
  const State& near(double mu) const {
    size_t b = 0;
    for (size_t i = 1; i < at.size(); ++i)
      if (std::fabs(std::log(at[i].mu / mu)) < std::fabs(std::log(at[b].mu / mu))) b = i;
    return at[b];
  }
};

// -------------------------------------------------------------------- input --
struct Case {
  double base = 100;
  vector<vector<double>> bus, gen, branch, cost;
};

static void parse_matrix(const char* s, const char* name, vector<vector<double>>& out) {
  std::string key = std::string("mpc.") + name;
  const char* p = s;
  while ((p = std::strstr(p, key.c_str()))) {
    const char* q = p + key.size();
    while (*q == ' ' || *q == '\t') ++q;
    if (*q == '=') {
      p = q + 1;
      break;
    }
    p = q;
  }
  if (!p) return;
  while (*p && *p != '[') ++p;
  if (!*p) return;
  ++p;
  vector<double> row;
  while (*p) {
    if (*p == '%') {
      while (*p && *p != '\n') ++p;
      continue;
    }
    if (*p == ']') {
      if (!row.empty()) out.push_back(row);
      return;
    }
    if (*p == ';' || *p == '\n') {
      if (!row.empty()) {
        out.push_back(row);
        row.clear();
      }
      ++p;
      continue;
    }
    if (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r') {
      ++p;
      continue;
    }
    char* e;
    double v = std::strtod(p, &e);
    if (e == p) {
      ++p;
      continue;
    }
    row.push_back(v);
    p = e;
  }
}

static bool read_case(const char* fn, Case& c) {
  FILE* f = std::fopen(fn, "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::string s((size_t)n, 0);
  if (std::fread(&s[0], 1, (size_t)n, f) != (size_t)n) {
    std::fclose(f);
    return false;
  }
  std::fclose(f);
  const char* p = std::strstr(s.c_str(), "mpc.baseMVA");
  if (p) {
    p = std::strchr(p, '=');
    c.base = std::strtod(p + 1, nullptr);
  }
  parse_matrix(s.c_str(), "bus", c.bus);
  parse_matrix(s.c_str(), "gen", c.gen);
  parse_matrix(s.c_str(), "branch", c.branch);
  parse_matrix(s.c_str(), "gencost", c.cost);
  return !c.bus.empty();
}

// One row per generator: a case with costs of reactive power has more.
static bool quadratic_costs(const Case& c) {
  for (const auto& q : c.cost)
    if (q[0] != 2 || q[3] > 3) return false;
  return c.cost.size() == c.gen.size();
}

// ------------------------------------------------------------------- solver --
struct Result {
  int status = 1, iters = 0, nfact = 0, nrestart = 0, ncor = 0, ncor_ok = 0;
  double obj = 0, pinf = 0, dinf = 0, comp = 0;
  double t_setup = 0, t_eval = 0, t_factor = 0, t_back = 0;
};

// The analysis of a network's graph, for the next case if it has the same buses and lines.
struct Analysis {
  std::unique_ptr<kkt::Solver> ls;
  int nb = 0, threads = 0;
  vector<int> ea, eb;
};

struct Acopf {
  const Opt& o;
  int nb = 0, ng = 0, nl = 0, ne = 0, ref = 0;
  // bus data (elimination order)
  vector<double> pd, qd, gs, bs, vlo, vhi;
  vector<int> bus_id;
  // generators sorted by bus. Boxes with zero width are constants.
  vector<int> gbus, gen_id;
  vector<double> c2, c1, c0;
  double fs = 1;
  // branches
  vector<int> bf, bt, be;  // from, to, edge
  vector<char> bflip;      // edge tile row is the from-bus?
  vector<double> A[4], C[4], S[4], rate, wt;
  vector<double> chg, alo, ahi;  // charging susceptance / 2, angle limits of every branch
  vector<int> br_id;             // row of each branch in the case file
  vector<int> ak;                // branches whose angle limits survive presolve
  int nA = 0;
  vector<double> ysr, tap, shf;  // |series admittance| / rating, tap ratio, phase shift
  std::unique_ptr<kkt::Solver> ls = std::make_unique<kkt::Solver>();

  // unified boxed scalars: v(nb) | pg(ng) | qg(ng) | angle difference(nl)
  int nB = 0, oP = 0, oQ = 0, oA = 0;
  vector<double> lo, hi, w, zl, zu, dw, dzl, dzu, tL, tU;
  vector<char> fixed;
  // thermal rows (from: 0..nl-1, to: nl..2nl-1), h + s = r
  vector<double> s, zs, ds, dzs, tS, rh, y, ya;
  vector<double> fl[4], dfl[4], nu[4], dnu[4], rF[4];  // flow variables, their multipliers and residuals
  vector<double> ra;                                   // angle rows: theta_i - theta_j - w = ra
  vector<double> th, dth, lam, dlam;                   // lam: 2 per bus
  // evaluation
  vector<double> F[4], G[4][3], F1[4], G1[4][3];  // at the iterate; at the trial point
  vector<double> cb;                              // balance residual, 2 per bus
  vector<double> gh;                              // thermal gradients, 6 per branch
  kkt::AlignedBuf<double> Kd, Ke, rhs, sol, res;
  Result R;

  explicit Acopf(const Opt& op) : o(op) {}

  // ------------------------------------------------------------- threads --
  // Each part owns a range of buses, contiguous in elimination order, and writes only to
  // those. Lines inside one part are computed once; the few lines that cross parts are
  // computed by both sides (mode 1: part of the earlier bus, also owns the line data;
  // mode 2: part of the later bus).
  int nt = 1;
  vector<int> pb, pg, pl, pc, pe, pec;
  vector<vector<int>> lghost, eghost;
  vector<int> eL, eH;  // earlier / later bus of each edge
  static constexpr int BL = 32;
  vector<double> nofix;  // 1 for a free variable, 0 for a fixed one
  template <class Fn>
  void par(Fn f) const {
    ls->pool.run(f);
  }
  template <class Fn>
  void lines(int t, Fn f) const {
    for (int k = pl[t]; k < pl[t + 1]; k += BL) f(k, std::min(BL, pl[t + 1] - k), 0);
    for (int k = pc[t]; k < pc[t + 1]; k += BL) f(k, std::min(BL, pc[t + 1] - k), 1);
    for (int k : lghost[t]) f(k, 1, 2);
  }
  template <class Fn>
  void own_lines(int t, Fn f) const {
    for (int k = pl[t]; k < pl[t + 1]; k += BL) f(k, std::min(BL, pl[t + 1] - k));
    for (int k = pc[t]; k < pc[t + 1]; k += BL) f(k, std::min(BL, pc[t + 1] - k));
  }
  // angle rows touching part t: f(a, updates the from-bus, updates the to-bus)
  vector<vector<int>> atouch;
  template <class Fn>
  void angles(int t, Fn f) const {
    const int b = pb[t], e = pb[t + 1];
    for (int a : atouch[t]) {
      const int i = bf[ak[a]], j = bt[ak[a]];
      f(a, i >= b && i < e, j >= b && j < e);
    }
  }
  int at(int n, int t) const { return (int)((int64_t)n * t / nt); }
  bool wr_i(int k, int mode) const { return mode == 0 || (mode == 1) == (bf[k] < bt[k]); }
  bool wr_j(int k, int mode) const { return mode == 0 || (mode == 1) == (bt[k] < bf[k]); }
  struct alignas(64) Acc {
    double a[8];
  };
  mutable vector<Acc> acc;
  vector<double> gacc;

  vector<int> old, br, fr, to, ea, eb,
      bedge;  // buses in service; lines in service and their ends; pairs of buses joined by lines
  std::unordered_map<int, int> hashed;
  vector<int> direct;
  bool flat = true, analysed = false;
  int find(int b) const {
    if (flat) return b >= 0 && b < (int)direct.size() ? direct[b] : -1;
    auto it = hashed.find(b);
    return it == hashed.end() ? -1 : it->second;
  }
  void map_case(const Case& cs) {
    // bus numbers -> positions
    int top = 0;
    for (auto& b : cs.bus) top = std::max(top, (int)b[0]);
    flat = top < 64 * (int)cs.bus.size() + 1000000;
    direct.assign(flat ? top + 1 : 0, -1);
    for (size_t i = 0; i < cs.bus.size(); ++i)
      if ((int)cs.bus[i][1] != 4) {
        (flat ? direct[(int)cs.bus[i][0]] : hashed[(int)cs.bus[i][0]]) = (int)old.size();
        old.push_back((int)i);
      }
    nb = (int)old.size();
    vector<int> ehead(nb, -1), enext;
    for (size_t k = 0; k < cs.branch.size(); ++k) {
      const auto& b = cs.branch[k];
      if (b[10] <= 0) continue;
      const int i = find((int)b[0]), j = find((int)b[1]);
      if (i < 0 || j < 0) continue;
      const int a = std::min(i, j), c = std::max(i, j);
      int e = ehead[a];
      while (e >= 0 && eb[e] != c) e = enext[e];
      if (e < 0) {
        e = (int)ea.size();
        ea.push_back(a);
        eb.push_back(c);
        enext.push_back(ehead[a]);
        ehead[a] = e;
      }
      br.push_back((int)k);
      fr.push_back(i);
      to.push_back(j);
      bedge.push_back(e);
    }
    nl = (int)br.size();
    ne = (int)ea.size();
  }
  void build(const Case& cs) {
    ls->dmax = 0;  // factors in single precision
    if (!analysed) ls->analyze(nb, ea, eb, o.threads);

    const double base = cs.base;
    pd.resize(nb);
    qd.resize(nb);
    gs.resize(nb);
    bs.resize(nb);
    bus_id.resize(nb);
    vlo.resize(nb);
    vhi.resize(nb);
    for (int k = 0; k < nb; ++k) {
      const auto& b = cs.bus[old[ls->perm[k]]];
      bus_id[k] = (int)b[0];
      pd[k] = b[2] / base;
      qd[k] = b[3] / base;
      gs[k] = b[4] / base;
      bs[k] = b[5] / base;
      vhi[k] = b[11];
      vlo[k] = b[12];
      if ((int)b[1] == 3) ref = k;
    }
    // generators
    vector<std::pair<int, int>> gl;
    for (size_t g = 0; g < cs.gen.size(); ++g) {
      if (cs.gen[g][7] <= 0) continue;
      const int i = find((int)cs.gen[g][0]);
      if (i >= 0) gl.push_back({ls->iperm[i], (int)g});
    }
    std::sort(gl.begin(), gl.end());
    ng = (int)gl.size();
    // branches ordered by (elimination position) for locality
    vector<int> bo(nl);
    vector<int64_t> key(nl);
    for (int k = 0; k < nl; ++k) {
      const int i = ls->iperm[fr[k]], j = ls->iperm[to[k]];
      key[k] = (int64_t)std::min(i, j) * nb + std::max(i, j);
    }
    {
      vector<int> cnt(nb + 1), aux(nl);
      auto pass = [&](const vector<int>* in, vector<int>& out, auto digit) {  // stable counting sort
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int k = 0; k < nl; ++k) ++cnt[digit(k) + 1];
        for (int i = 0; i < nb; ++i) cnt[i + 1] += cnt[i];
        for (int q = 0; q < nl; ++q) {
          const int k = in ? (*in)[q] : q;
          out[cnt[digit(k)]++] = k;
        }
      };
      pass(nullptr, aux, [&](int k) { return (int)(key[k] % nb); });
      pass(&aux, bo, [&](int k) { return (int)(key[k] / nb); });
    }
    nt = std::max(1, o.threads);
    acc.resize(nt);
    pb.assign(nt + 1, 0);
    pb[nt] = nb;
    {
      vector<double> wk(nb + 1, 0.0);
      for (int k = 0; k < nl; ++k) {
        wk[key[k] / nb + 1] += 1;
        wk[key[k] % nb + 1] += 0.3;
      }
      for (int i = 0; i < nb; ++i) wk[i + 1] += wk[i] + 0.5;
      for (int t = 1; t < nt; ++t) pb[t] = (int)(std::lower_bound(wk.begin(), wk.end(), wk[nb] * t / nt) - wk.begin());
    }
    auto part = [&](int i) { return (int)(std::upper_bound(pb.begin(), pb.end(), i) - pb.begin()) - 1; };
    vector<int> plo(nl), phi_(nl);
    for (int k = 0; k < nl; ++k) {
      plo[k] = part((int)(key[k] / nb));
      phi_[k] = part((int)(key[k] % nb));
    }
    std::stable_partition(bo.begin(), bo.end(), [&](int k) { return plo[k] == phi_[k]; });
    pl.assign(nt + 1, 0);
    pc.assign(nt + 1, 0);
    lghost.assign(nt, {});
    eghost.assign(nt, {});
    int nin = 0;
    for (int k = 0; k < nl; ++k) nin += plo[k] == phi_[k];
    {
      int a = 0, b = nin;
      for (int t = 0; t < nt; ++t) {
        pl[t] = a;
        pc[t] = b;
        while (a < nin && plo[bo[a]] == t) ++a;
        while (b < nl && plo[bo[b]] == t) ++b;
      }
      pl[nt] = a;
      pc[nt] = b;
    }
    {
      vector<int> en(ne, -1);
      vector<int64_t> pos(ne);
      eL.resize(ne);
      eH.resize(ne);
      pe.assign(nt + 1, 0);
      pec.assign(nt + 1, 0);
      int c = 0, t1 = 0, t2 = 0;
      for (int kk = 0; kk < nl; ++kk) {
        const int k = bo[kk];
        if (kk < nin)
          while (t1 < nt && kk >= pl[t1]) pe[t1++] = c;
        else {
          while (t1 <= nt) pe[t1++] = c;
          while (t2 < nt && kk >= pc[t2]) pec[t2++] = c;
        }
        if (kk >= nin) lghost[phi_[k]].push_back(kk);
        if (en[bedge[k]] < 0) {
          en[bedge[k]] = c;
          pos[c] = ls->epos[bedge[k]];
          eL[c] = (int)(key[k] / nb);
          eH[c] = (int)(key[k] % nb);
          if (kk >= nin) eghost[phi_[k]].push_back(c);
          ++c;
        }
      }
      while (t1 <= nt) pe[t1++] = c;
      while (t2 <= nt) pec[t2++] = c;
      if (!analysed) ls->reindex_edges(pos);
      for (int k = 0; k < nl; ++k) bedge[k] = en[bedge[k]];
    }

    oP = nb;
    oQ = nb + ng;
    oA = nb + 2 * ng;
    nB = oA + nl;
    lo.resize(nB);
    hi.resize(nB);
    fixed.assign(nB, 0);
    for (int k = 0; k < nb; ++k) {
      lo[k] = vlo[k];
      hi[k] = vhi[k];
    }
    gbus.resize(ng);
    gen_id.resize(ng);
    c2.resize(ng);
    c1.resize(ng);
    c0.resize(ng);
    double gmax = 0;
    for (int g = 0; g < ng; ++g) {
      const auto& r = cs.gen[gl[g].second];
      const auto& q = cs.cost[gl[g].second];
      gbus[g] = gl[g].first;
      gen_id[g] = gl[g].second;
      lo[oP + g] = r[9] / base;
      hi[oP + g] = r[8] / base;
      lo[oQ + g] = r[4] / base;
      hi[oQ + g] = r[3] / base;
      const int nc = (int)q[3];
      c0[g] = nc >= 1 ? q[4 + nc - 1] : 0;
      c1[g] = nc >= 2 ? q[4 + nc - 2] * base : 0;
      c2[g] = nc >= 3 ? q[4 + nc - 3] * base * base : 0;
      const double pm = 0.5 * (lo[oP + g] + hi[oP + g]);
      gmax = std::max(gmax, std::fabs(2 * c2[g] * pm + c1[g]));
    }
    pg.assign(nt + 1, ng);
    for (int t = 0; t < nt; ++t) pg[t] = (int)(std::lower_bound(gbus.begin(), gbus.end(), pb[t]) - gbus.begin());
    fs = gmax > o.fscale ? o.fscale / gmax : 1.0;
    bf.resize(nl);
    bt.resize(nl);
    be.resize(nl);
    bflip.resize(nl);
    br_id.resize(nl);
    for (int k = 0; k < nl; ++k) br_id[k] = br[bo[k]];
    {
      vector<vector<double>*> all{&ysr, &chg, &tap, &shf, &rate, &wt};
      for (int q = 0; q < 4; ++q) {
        for (auto* v : {&A[q], &C[q], &S[q], &F[q], &F1[q]}) all.push_back(v);
        for (int d = 0; d < 3; ++d) {
          all.push_back(&G[q][d]);
          all.push_back(&G1[q][d]);
        }
      }
      par([&](int t) {
        for (size_t q = t; q < all.size(); q += nt) all[q]->resize(nl);
      });
    }
    par([&](int t) {
      for (int kk = at(nl, t); kk < at(nl, t + 1); ++kk) {
        const int k = bo[kk];
        const auto& b = cs.branch[br[k]];
        bf[kk] = ls->iperm[fr[k]];
        bt[kk] = ls->iperm[to[k]];
        be[kk] = bedge[k];
        bflip[kk] = bf[kk] > bt[kk];
        const double r = b[2], x = b[3], den = r * r + x * x;
        const double g = den > 0 ? r / den : 0, bb = den > 0 ? -x / den : 0, bc = b[4] / 2;
        const double tm = b[8] == 0 ? 1.0 : b[8], sh = b[9] * M_PI / 180;
        const double tr = tm * std::cos(sh), ti = tm * std::sin(sh), t2 = tm * tm;
        A[0][kk] = g / t2;
        C[0][kk] = (-g * tr + bb * ti) / t2;
        S[0][kk] = (-bb * tr - g * ti) / t2;
        A[1][kk] = -(bb + bc) / t2;
        C[1][kk] = (bb * tr + g * ti) / t2;
        S[1][kk] = (-g * tr + bb * ti) / t2;
        A[2][kk] = g;
        C[2][kk] = (-g * tr - bb * ti) / t2;
        S[2][kk] = -(-bb * tr + g * ti) / t2;
        A[3][kk] = -(bb + bc);
        C[3][kk] = (bb * tr - g * ti) / t2;
        S[3][kk] = -(-g * tr - bb * ti) / t2;
        rate[kk] = b[5] > 0 ? b[5] / base : 1e4;
        wt[kk] = 1.0 / rate[kk];
        tap[kk] = tm;
        shf[kk] = sh;
        chg[kk] = bc;
        ysr[kk] = std::sqrt(g * g + bb * bb) / rate[kk];
        double al = b[11] * M_PI / 180, ah = b[12] * M_PI / 180;
        if (al <= -M_PI / 2) al = -1.0472;
        if (ah >= M_PI / 2) ah = 1.0472;
        if (al == 0 && ah == 0) {
          al = -1.0472;
          ah = 1.0472;
        }
        lo[oA + kk] = al;
        hi[oA + kk] = ah;
      }
    });
    // Presolve. |S_f| <= r and v_i >= vmin bound the series voltage drop |V_i/t - V_j| <= d,
    // and two phasors of length >= m that are d apart differ in angle by <= 2 asin(d / 2m).
    // Angle limits outside that range can never bind (all are re-checked on the solution).
    alo.resize(nl);
    ahi.resize(nl);
    ak.clear();
    for (int k = 0; k < nl; ++k) {
      alo[k] = lo[oA + k];
      ahi[k] = hi[oA + k];
      bool need = true;
      {
        const int i = bf[k], j = bt[k];
        const double yy = ysr[k] * rate[k], tm = tap[k], bc = std::fabs(chg[k]);
        const double d = std::min((rate[k] * tm / vlo[i] + bc * vhi[i] / tm), (rate[k] / vlo[j] + bc * vhi[j])) / yy;
        const double m = std::min(vlo[i] / tm, vlo[j]);
        if (yy > 0 && d < 2 * m) {
          const double am = 2 * std::asin(d / (2 * m)) + 1e-6;
          need = !(shf[k] + am < ahi[k] && shf[k] - am > alo[k]);
        }
      }
      if (need) {
        const int a = (int)ak.size();
        lo[oA + a] = alo[k];
        hi[oA + a] = ahi[k];
        ak.push_back(k);
      }
    }
    nA = (int)ak.size();
    nB = oA + nA;
    atouch.assign(nt, {});
    for (int a = 0; a < nA; ++a) {
      const int p = part(bf[ak[a]]), q = part(bt[ak[a]]);
      atouch[p].push_back(a);
      if (q != p) atouch[q].push_back(a);
    }
    lo.resize(nB);
    hi.resize(nB);
    fixed.resize(nB);
    for (int i = 0; i < nB; ++i) {
      if (hi[i] - lo[i] < 1e-9) {
        fixed[i] = 1;
        continue;
      }
      lo[i] -=
          std::min(1e-8 * std::max(1.0, std::fabs(lo[i])), 0.1 * o.tol);  // stays well inside the feasibility tolerance
      hi[i] += std::min(1e-8 * std::max(1.0, std::fabs(hi[i])), 0.1 * o.tol);
    }
    {
      vector<double>* all[] = {&w, &zl, &zu, &dw, &dzl, &dzu, &tL, &tU, &s, &zs, &ds, &dzs, &tS, &rh};
      par([&](int t) {
        for (int q = t; q < 14; q += nt) all[q]->assign(q < 8 ? nB : 2 * nl, 0.0);
      });
    }
    nofix.resize(nB);
    for (int i = 0; i < nB; ++i) nofix[i] = fixed[i] ? 0 : 1;
    ra.assign(nA, 0.0);
    th.assign(nb, 0.0);
    dth.assign(nb, 0.0);
    lam.assign(2 * nb, 0.0);
    dlam.assign(2 * nb, 0.0);
    cb.assign(2 * nb, 0.0);
    gh.assign(6 * (size_t)nl, 0.0);
    Kd.resize((size_t)nb * 16);
    Ke.resize((size_t)ne * 16);
    rhs.resize(4 * (size_t)nb);
    sol.resize(4 * (size_t)nb);
    res.resize(4 * (size_t)nb);
  }

  // ----------------------------------------------------------- evaluation --
  // The IPM works on the lifted model with branch flows f as variables:
  //   F(x) - f = 0,  balance(f) = 0,  wt |f_side|^2 + s = rate,  th_i - th_j - w = 0
  // f, nu, s, y, the boxes and the generators are all eliminated exactly.
  static inline __attribute__((always_inline)) void sincosv(double x, double& s, double& c) {
    const double q = __builtin_rint(x * 0.63661977236758134308);
    const double r = (x - q * 1.57079632679489655800) - q * 6.12323399573676603587e-17, z = r * r;
    const double sr = r + r * z *
                              (-1.66666666666666324348e-01 +
                               z * (8.33333333332248946124e-03 +
                                    z * (-1.98412698298579493134e-04 +
                                         z * (2.75573137070700676789e-06 +
                                              z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
    const double cr = 1 - 0.5 * z +
                      z * z *
                          (4.16666666666666019037e-02 +
                           z * (-1.38888888888741095749e-03 +
                                z * (2.48015872894767294178e-05 +
                                     z * (-2.75573143513906633035e-07 +
                                          z * (2.08757232129817482790e-09 - z * 1.13596475577881948265e-11)))));
    const double m = q - 4 * __builtin_floor(q * 0.25);
    const bool odd = m == 1 || m == 3;
    const double a = odd ? cr : sr, b = odd ? sr : cr;
    s = m >= 2 ? -a : a;
    c = m == 1 || m == 2 ? -b : b;
  }
  // flows and gradients of lines k0 .. k0 + n - 1
  void flow_block(int k0, int n, const double* Th, const double* V, vector<double>* Fo, vector<double> (*Go)[3]) const {
    const int *I = &bf[k0], *J = &bt[k0];
    double *f0 = &Fo[0][k0], *f1 = &Fo[1][k0], *f2 = &Fo[2][k0], *f3 = &Fo[3][k0];
    double *g00 = &Go[0][0][k0], *g01 = &Go[0][1][k0], *g02 = &Go[0][2][k0], *g10 = &Go[1][0][k0], *g11 = &Go[1][1][k0],
           *g12 = &Go[1][2][k0];
    double *g20 = &Go[2][0][k0], *g21 = &Go[2][1][k0], *g22 = &Go[2][2][k0], *g30 = &Go[3][0][k0], *g31 = &Go[3][1][k0],
           *g32 = &Go[3][2][k0];
    const double *A0 = &A[0][k0], *A1 = &A[1][k0], *A2 = &A[2][k0], *A3 = &A[3][k0], *C0 = &C[0][k0], *C1 = &C[1][k0],
                 *C2 = &C[2][k0], *C3 = &C[3][k0];
    const double *S0 = &S[0][k0], *S1 = &S[1][k0], *S2 = &S[2][k0], *S3 = &S[3][k0];
#pragma omp simd
    for (int q = 0; q < n; ++q) {
      const double vi = V[I[q]], vj = V[J[q]], vv = vi * vj, ii = 1 / vi, ij = 1 / vj;
      double sn, c;
      sincosv(Th[I[q]] - Th[J[q]], sn, c);
      c *= vv;
      sn *= vv;
      const double x0 = C0[q] * c + S0[q] * sn, x1 = C1[q] * c + S1[q] * sn, x2 = C2[q] * c + S2[q] * sn,
                   x3 = C3[q] * c + S3[q] * sn;
      const double a0 = A0[q] * vi, a1 = A1[q] * vi, a2 = A2[q] * vj, a3 = A3[q] * vj;
      f0[q] = a0 * vi + x0;
      f1[q] = a1 * vi + x1;
      f2[q] = a2 * vj + x2;
      f3[q] = a3 * vj + x3;
      g00[q] = S0[q] * c - C0[q] * sn;
      g10[q] = S1[q] * c - C1[q] * sn;
      g20[q] = S2[q] * c - C2[q] * sn;
      g30[q] = S3[q] * c - C3[q] * sn;
      g01[q] = x0 * ii + 2 * a0;
      g11[q] = x1 * ii + 2 * a1;
      g21[q] = x2 * ii;
      g31[q] = x3 * ii;
      g02[q] = x0 * ij;
      g12[q] = x1 * ij;
      g22[q] = x2 * ij + 2 * a2;
      g32[q] = x3 * ij + 2 * a3;
    }
  }
  void flows(const vector<double>& tht, const vector<double>& wv) {
    par([&](int t) { own_lines(t, [&](int k0, int n) { flow_block(k0, n, tht.data(), wv.data(), F, G); }); });
  }
  // balance residual for branch flows q
  void balance_part(int t, const vector<double>* q, const double* V, double* c) const {
    for (int i = pb[t]; i < pb[t + 1]; ++i) {
      const double v2 = V[i] * V[i];
      c[2 * i] = pd[i] + gs[i] * v2;
      c[2 * i + 1] = qd[i] - bs[i] * v2;
    }
    for (int g = pg[t]; g < pg[t + 1]; ++g) {
      c[2 * gbus[g]] -= V[oP + g];
      c[2 * gbus[g] + 1] -= V[oQ + g];
    }
    const double *q0 = q[0].data(), *q1 = q[1].data(), *q2 = q[2].data(), *q3 = q[3].data();
    lines(t, [&](int k0, int n, int mode) {
      for (int k = k0; k < k0 + n; ++k) {
        if (wr_i(k, mode)) {
          c[2 * bf[k]] += q0[k];
          c[2 * bf[k] + 1] += q1[k];
        }
        if (wr_j(k, mode)) {
          c[2 * bt[k]] += q2[k];
          c[2 * bt[k] + 1] += q3[k];
        }
      }
    });
  }
  void balance(const vector<double>* q, const vector<double>& wv, vector<double>& c) const {
    par([&](int t) { balance_part(t, q, wv.data(), c.data()); });
  }
  // flows, gradients and all primal residuals at a point; returns the 1-norm of the residuals
  double evaluate(const vector<double>& tht, const vector<double>& wv, const vector<double>& sv,
                  const vector<double>* fv, vector<double>* Fo, vector<double> (*Go)[3], vector<double>& c,
                  vector<double>* rf, vector<double>& r_h, vector<double>& r_a) {
    par([&](int t) {
      double sum = 0;
      own_lines(t, [&](int k0, int n) {
        flow_block(k0, n, tht.data(), wv.data(), Fo, Go);
        const double *a0 = &fv[0][k0], *a1 = &fv[1][k0], *a2 = &fv[2][k0], *a3 = &fv[3][k0], *s0 = &sv[k0],
                     *s1 = &sv[nl + k0], *W = &wt[k0], *rt = &rate[k0];
        const double *f0 = &Fo[0][k0], *f1 = &Fo[1][k0], *f2 = &Fo[2][k0], *f3 = &Fo[3][k0];
        double *r0 = &rf[0][k0], *r1 = &rf[1][k0], *r2 = &rf[2][k0], *r3 = &rf[3][k0], *h0 = &r_h[k0],
               *h1 = &r_h[nl + k0];
#pragma omp simd reduction(+ : sum)
        for (int q = 0; q < n; ++q) {
          r0[q] = f0[q] - a0[q];
          r1[q] = f1[q] - a1[q];
          r2[q] = f2[q] - a2[q];
          r3[q] = f3[q] - a3[q];
          h0[q] = W[q] * (a0[q] * a0[q] + a1[q] * a1[q]) + s0[q] - rt[q];
          h1[q] = W[q] * (a2[q] * a2[q] + a3[q] * a3[q]) + s1[q] - rt[q];
          sum += std::fabs(r0[q]) + std::fabs(r1[q]) + std::fabs(r2[q]) + std::fabs(r3[q]) + std::fabs(h0[q]) +
                 std::fabs(h1[q]);
        }
      });
      balance_part(t, fv, wv.data(), c.data());
      for (int i = 2 * pb[t]; i < 2 * pb[t + 1]; ++i) sum += std::fabs(c[i]);
      for (int a = at(nA, t); a < at(nA, t + 1); ++a) {
        r_a[a] = tht[bf[ak[a]]] - tht[bt[ak[a]]] - wv[oA + a];
        sum += std::fabs(r_a[a]);
      }
      acc[t].a[0] = sum;
    });
    double sum = 0;
    for (int t = 0; t < nt; ++t) sum += acc[t].a[0];
    return sum;
  }
  double objective(const vector<double>& wv) const {
    double f = 0;
    for (int g = 0; g < ng; ++g) {
      const double p = wv[oP + g];
      f += (c2[g] * p + c1[g]) * p + c0[g];
    }
    return f;
  }

  // ------------------------------------------------------- condensed matrix --
  double cur_dw = 0, reg_c = 0, rel_res = 0;
  vector<int> ref_br, ered;  // branches at the reference bus; one branch per edge
  // Stiff rows (active thermal / angle limits) are kept out of K0 = (Kd, Ke): a rank-one
  // term far larger than its surroundings would destroy the data it is added to.
  // a = (d/dtheta_ij, d/dvi, d/dvj), true weight sig, capped weight eff in the factor.
  // Rows with a huge weight, grouped per bus pair. Rows of one pair (both ends of a line,
  // parallel lines, the angle limit) can be nearly identical, so each group is rotated to
  // orthogonal rows s_i u_i; the heavy ones stay explicit in the linear system.
  struct Stiff {
    int i, j, e;
    double a[3], sig, eff, y, re, rt, dg, tq;
  };  // a: (th_i - th_j, v_i, v_j); rt = sqrt(eff), dg = eff / sig, tq = tolerance
  struct SRow {
    int e, i, j, type, idx, k;
    double a[3], sq;
  };  // type 0 angle, 1 from, 2 to
  struct Group {
    int r0, m, rot;
  };
  vector<SRow> srow;
  vector<Group> grp;
  vector<double> grot, gu, gs_, gt;
  vector<int> gst;  // rotation, unit rows, norms, stiff index
  vector<char> inS, inA;
  vector<Stiff> stiff;
  vector<double> save;
  static double row_n2(const double* a) { return 2 * a[0] * a[0] + a[1] * a[1] + a[2] * a[2]; }
  SRow stiff_row(int k, int type, int idx, const double* a, double sg) const {
    const bool f = bf[k] > bt[k];
    return {be[k],
            f ? bt[k] : bf[k],
            f ? bf[k] : bt[k],
            type,
            idx,
            k,
            {f ? -a[0] : a[0], f ? a[2] : a[1], f ? a[1] : a[2]},
            std::sqrt(sg)};
  }
  vector<vector<SRow>> srow_t;
  // One-sided Jacobi on the rows sq * a of each group: R B = diag(s) U.
  void build_groups() {
    std::sort(srow.begin(), srow.end(), [](const SRow& x, const SRow& y) {
      return x.e != y.e ? x.e < y.e : (x.type != y.type ? x.type < y.type : x.idx < y.idx);
    });
    grp.clear();
    grot.clear();
    gu.clear();
    gs_.clear();
    gst.clear();
    stiff.clear();
    const int N = (int)srow.size();
    for (int r0 = 0, r1; r0 < N; r0 = r1) {
      for (r1 = r0 + 1; r1 < N && srow[r1].e == srow[r0].e; ++r1) {}
      const int m = r1 - r0, off = (int)grot.size();
      grp.push_back({r0, m, off});
      grot.resize(off + m * m, 0.0);
      double* R = &grot[off];
      vector<double> B(3 * m);
      for (int q = 0; q < m; ++q) {
        R[q * m + q] = 1;
        for (int d = 0; d < 3; ++d) B[3 * q + d] = srow[r0 + q].sq * srow[r0 + q].a[d];
      }
      for (int sw = 0; sw < 30; ++sw) {
        bool any = false;
        for (int p = 0; p < m; ++p)
          for (int q = p + 1; q < m; ++q) {
            double *x = &B[3 * p], *y_ = &B[3 * q];
            const double xx = x[0] * x[0] + x[1] * x[1] + x[2] * x[2],
                         yy = y_[0] * y_[0] + y_[1] * y_[1] + y_[2] * y_[2];
            const double xy = x[0] * y_[0] + x[1] * y_[1] + x[2] * y_[2];
            if (!(std::fabs(xy) > 1e-15 * std::sqrt(xx * yy))) continue;
            if (std::min(xx, yy) < 1e-28 * std::max(xx, yy)) continue;
            any = true;
            const double z = (yy - xx) / (2 * xy), t = (z >= 0 ? 1.0 : -1.0) / (std::fabs(z) + std::sqrt(1 + z * z));
            const double c = 1 / std::sqrt(1 + t * t), sn = c * t;
            for (int d = 0; d < 3; ++d) {
              const double u = x[d], v = y_[d];
              x[d] = c * u - sn * v;
              y_[d] = sn * u + c * v;
            }
            for (int d = 0; d < m; ++d) {
              const double u = R[p * m + d], v = R[q * m + d];
              R[p * m + d] = c * u - sn * v;
              R[q * m + d] = sn * u + c * v;
            }
          }
        if (!any) break;
      }
      for (int q = 0; q < m; ++q) {
        const double* x = &B[3 * q];
        const double nn = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]), in = nn > 0 ? 1 / nn : 0;
        const double u[3] = {x[0] * in, x[1] * in, x[2] * in};
        gs_.push_back(nn);
        gu.insert(gu.end(), u, u + 3);
        const double n2 = 1 + u[0] * u[0], sg = nn * nn;
        Stiff r{srow[r0].i, srow[r0].j, srow[r0].e, {u[0], u[1], u[2]}, sg, std::min(sg, o.stiffcap / n2), 0, 0,
                0,          0,          0};
        r.rt = std::sqrt(r.eff);
        r.dg = r.eff / r.sig;
        if (sg * n2 > o.stiff) {
          gst.push_back((int)stiff.size());
          stiff.push_back(r);
        } else {
          gst.push_back(-1);
          if (nn > 0) add_row_tiles(r);
        }  // light combination: part of K0
      }
    }
    gt.resize(gs_.size());
  }
  // residual of stiff rows -> right-hand side; and back: total row multipliers
  double row_resid(const SRow& r) const {
    if (r.type == 0) return ra[r.idx];
    const int q = r.type == 2 ? 2 : 0;
    return rh[r.idx] + 2 * wt[r.k] * (fl[q][r.k] * rF[q][r.k] + fl[q + 1][r.k] * rF[q + 1][r.k]);
  }
  void groups_rhs(double* b) {
    for (auto& g : grp)
      for (int q = 0; q < g.m; ++q) {
        double t = 0;
        for (int d = 0; d < g.m; ++d) t += grot[g.rot + q * g.m + d] * srow[g.r0 + d].sq * row_resid(srow[g.r0 + d]);
        const int c = g.r0 + q;
        gt[c] = t;
        if (gst[c] >= 0)
          stiff[gst[c]].re = t / gs_[c];
        else
          row_add({srow[g.r0].i, srow[g.r0].j, 0, {gu[3 * c], gu[3 * c + 1], gu[3 * c + 2]}, 0, 0, 0, 0, 0, 0, 0},
                  -gs_[c] * t, b);
      }
  }
  void groups_back(const double* x) {
    for (auto& g : grp) {
      for (int q = 0; q < g.m; ++q) {
        const int c = g.r0 + q;
        if (gst[c] >= 0)
          gt[c] = stiff[gst[c]].y / gs_[c];
        else
          gt[c] +=
              gs_[c] *
              row_dot({srow[g.r0].i, srow[g.r0].j, 0, {gu[3 * c], gu[3 * c + 1], gu[3 * c + 2]}, 0, 0, 0, 0, 0, 0, 0},
                      x);
      }
      for (int d = 0; d < g.m; ++d) {
        const SRow& r = srow[g.r0 + d];
        double t = 0;
        for (int q = 0; q < g.m; ++q) t += grot[g.rot + q * g.m + d] * gt[g.r0 + q];
        if (r.type == 0)
          dw[oA + r.idx] = t / r.sq;
        else {
          ds[r.idx] = -t / r.sq;
          dzs[r.idx] = tS[r.idx] / s[r.idx] - zs[r.idx] + r.sq * t;
        }
      }
    }
  }
  void add_row_tiles(const Stiff& r) {
    double u[2] = {r.i == ref ? 0 : r.a[0], r.a[1]}, v[2] = {r.j == ref ? 0 : -r.a[0], r.a[2]};
    double *Ki = Kd.p + 16 * (size_t)r.i, *Kj = Kd.p + 16 * (size_t)r.j, *E = Ke.p + 16 * (size_t)r.e;
    for (int c = 0; c < 2; ++c)
      for (int q = 0; q < 2; ++q) {  // i < j, so tile rows belong to j
        Ki[q + 4 * c] += r.eff * u[q] * u[c];
        Kj[q + 4 * c] += r.eff * v[q] * v[c];
        E[q + 4 * c] += r.eff * v[q] * u[c];
      }
  }
  double row_dot(const Stiff& r, const double* x) const {
    const double *xi = x + 4 * (size_t)r.i, *xj = x + 4 * (size_t)r.j;
    return r.a[0] * (xi[0] - xj[0]) + r.a[1] * xi[1] + r.a[2] * xj[1];
  }
  void row_add(const Stiff& r, double t, double* x) const {
    double *xi = x + 4 * (size_t)r.i, *xj = x + 4 * (size_t)r.j;
    if (r.i != ref) xi[0] += t * r.a[0];
    if (r.j != ref) xj[0] -= t * r.a[0];
    xi[1] += t * r.a[1];
    xj[1] += t * r.a[2];
  }
  void factor_with_stiff() {
    save.resize(stiff.size() * 48);
    for (size_t q = 0; q < stiff.size(); ++q) {
      const Stiff& r = stiff[q];
      std::memcpy(&save[48 * q], Kd.p + 16 * (size_t)r.i, 128);
      std::memcpy(&save[48 * q + 16], Kd.p + 16 * (size_t)r.j, 128);
      std::memcpy(&save[48 * q + 32], Ke.p + 16 * (size_t)r.e, 128);
      add_row_tiles(stiff[q]);
    }
    // static quasi-definite regularization, seen by the factor only: a bus with v at a
    // bound and no generator has a singular 4x4 pivot; the iterative solver removes the bias
    ls->factor(Kd.p, Ke.p, reg_c);
    gnew = true;
    for (size_t q = stiff.size(); q-- > 0;) {
      const Stiff& r = stiff[q];
      std::memcpy(Kd.p + 16 * (size_t)r.i, &save[48 * q], 128);
      std::memcpy(Kd.p + 16 * (size_t)r.j, &save[48 * q + 16], 128);
      std::memcpy(Ke.p + 16 * (size_t)r.e, &save[48 * q + 32], 128);
    }
  }

  double sig(int i) const { return zl[i] / (w[i] - lo[i]) + zu[i] / (hi[i] - w[i]); }
  // Generator curvature. With linear cost and a wide box it falls to ~1e-10, and
  // (dlam - r) / h turns the rounding error of lambda into a power imbalance; the floor
  // is a proximal term that shifts the dual residual by at most hmin * |dw|.
  double hgp(int g, double dwr) const { return std::max(2 * c2[g] * fs + sig(oP + g), o.hmin) + dwr; }
  double hgq(int g, double dwr) const { return std::max(sig(oQ + g), o.hmin) + dwr; }
  double gbar(int i) const { return -tL[i] / (w[i] - lo[i]) + tU[i] / (hi[i] - w[i]); }

  // Shift only the buses that carry a direction of negative curvature: for each pivot with a
  // surplus eigenvalue recover d with d'Kd = e < 0 and raise the diagonal where d is large, by
  // enough to make d'Kd positive, or by a factor if those buses are shifted already.
  vector<double> dloc;
  int nloc = 0;
  bool localise() {
    auto cul = ls->culprits();
    if (cul.empty() || (int)cul.size() > o.lmaxn) return false;
    if ((int)dloc.size() < nb) dloc.assign(nb, 0.0);
    sol.resize(4 * (size_t)nb);
    double* d = sol.p;
    vector<double> old(dloc);
    int nfix = 0;
    for (auto& c : cul) {
      if (!(c.e < 0) || !std::isfinite(c.e)) return false;
      ls->curvature(c, d);
      // what the cap leaves out
      for (const Stiff& r : stiff) {
        const double v = row_dot(r, d);
        c.e += (r.sig - r.eff) * v * v;
      }
      if (!(c.e < 0)) continue;
      ++nfix;
      double big = 0, sum = 0, in = 0;
      for (int i = 0; i < nb; ++i) {
        const double q = d[4 * i] * d[4 * i] + d[4 * i + 1] * d[4 * i + 1];
        big = std::max(big, q);
      }
      const double lim = o.lsup * o.lsup * big;
      for (int i = 0; i < nb; ++i) {
        const double q = d[4 * i] * d[4 * i] + d[4 * i + 1] * d[4 * i + 1];
        sum += q;
        if (q >= lim) in += q;
      }
      if (!(in > 0) || !std::isfinite(sum)) return false;
      const double s = std::max(o.lfac * -c.e / in, 1e-4);
      for (int i = 0; i < nb; ++i) {
        const double q = d[4 * i] * d[4 * i] + d[4 * i + 1] * d[4 * i + 1];
        if (q >= lim) dloc[i] = std::max(dloc[i], std::max(old[i] + s, o.lgrow * old[i]));
      }
      if (o.verbose > 2) {
        int n = 0;
        for (int i = 0; i < nb; ++i) n += d[4 * i] * d[4 * i] + d[4 * i + 1] * d[4 * i + 1] >= lim;
        std::printf(" <bus %d e %.1e shift %.1e on %d>", c.bus, c.e, s, n);
      }
    }
    if (nfix == 0) return false;
    nloc = 0;
    for (double x : dloc) nloc += x > 0;
    return true;
  }
  void assemble(double dwreg) {
    srow_t.resize(nt);
    inS.resize(2 * nl);
    inA.assign(nA, 0);
    par([&](int t) {
      auto& mine = srow_t[t];
      mine.clear();
      std::memset(Ke.p + 16 * (size_t)pe[t], 0, (size_t)(pe[t + 1] - pe[t]) * 128);
      std::memset(Ke.p + 16 * (size_t)pec[t], 0, (size_t)(pec[t + 1] - pec[t]) * 128);
      for (int i = pb[t]; i < pb[t + 1]; ++i) {
        double* K = Kd.p + 16 * (size_t)i;
        std::memset(K, 0, 128);
        const double dw_i = nloc ? dwreg + dloc[i] : dwreg;
        K[0] = dw_i;
        K[5] = dw_i + sig(i) + 2 * (gs[i] * lam[2 * i] - bs[i] * lam[2 * i + 1]);
        K[6] = 2 * gs[i] * w[i];   // (lp, v)
        K[7] = -2 * bs[i] * w[i];  // (lq, v)
      }
      for (int g = pg[t]; g < pg[t + 1]; ++g) {
        double* K = Kd.p + 16 * (size_t)gbus[g];
        if (!fixed[oP + g]) K[10] -= 1.0 / hgp(g, dwreg);
        if (!fixed[oQ + g]) K[15] -= 1.0 / hgq(g, dwreg);
      }
      lines(t, [&](int k0, int n, int mode) {
        alignas(64) double h00[BL], h01[BL], h02[BL], h11[BL], h12[BL], h22[BL], d0[3][BL], d1[3][BL], w0[BL], w1[BL],
            b0[BL], b1[BL];
        const int *I = &bf[k0], *J = &bt[k0];
        const double *V = w.data(), *W = &wt[k0];
        const double *n0 = &nu[0][k0], *n1 = &nu[1][k0], *n2 = &nu[2][k0], *n3 = &nu[3][k0], *f0 = &fl[0][k0],
                     *f1 = &fl[1][k0], *f2 = &fl[2][k0], *f3 = &fl[3][k0];
        const double *g00 = &G[0][0][k0], *g01 = &G[0][1][k0], *g02 = &G[0][2][k0], *g10 = &G[1][0][k0],
                     *g11 = &G[1][1][k0], *g12 = &G[1][2][k0];
        const double *g20 = &G[2][0][k0], *g21 = &G[2][1][k0], *g22 = &G[2][2][k0], *g30 = &G[3][0][k0],
                     *g31 = &G[3][1][k0], *g32 = &G[3][2][k0];
        const double *A0 = &A[0][k0], *A1 = &A[1][k0], *A2 = &A[2][k0], *A3 = &A[3][k0];
        const double *y0 = &y[k0], *y1 = &y[nl + k0], *z0 = &zs[k0], *z1 = &zs[nl + k0], *s0 = &s[k0],
                     *s1 = &s[nl + k0];
        const double thr = o.stiff;
#pragma omp simd
        for (int q = 0; q < n; ++q) {
          const double vi = V[I[q]], vj = V[J[q]], ii = 1 / vi, ij = 1 / vj, a = 2 * W[q];
          // thermal rows: 2 wt f_side . grad F_side
          const double p0 = a * (f0[q] * g00[q] + f1[q] * g10[q]), p1 = a * (f0[q] * g01[q] + f1[q] * g11[q]),
                       p2 = a * (f0[q] * g02[q] + f1[q] * g12[q]);
          const double r0 = a * (f2[q] * g20[q] + f3[q] * g30[q]), r1 = a * (f2[q] * g21[q] + f3[q] * g31[q]),
                       r2 = a * (f2[q] * g22[q] + f3[q] * g32[q]);
          d0[0][q] = p0;
          d0[1][q] = p1;
          d0[2][q] = p2;
          d1[0][q] = r0;
          d1[1][q] = r1;
          d1[2][q] = r2;
          double e0 = z0[q] / s0[q], e1 = z1[q] / s1[q];
          w0[q] = e0;
          w1[q] = e1;
          b0[q] = e0 * (2 * p0 * p0 + p1 * p1 + p2 * p2) > thr ? 1.0 : 0.0;
          b1[q] = e1 * (2 * r0 * r0 + r1 * r1 + r2 * r2) > thr ? 1.0 : 0.0;
          e0 = b0[q] > 0 ? 0 : e0;
          e1 = b1[q] > 0 ? 0 : e1;
          const double X = (n0[q] * g02[q] + n1[q] * g12[q]) * vj + (n2[q] * g21[q] + n3[q] * g31[q]) * vi;
          const double Y = n0[q] * g00[q] + n1[q] * g10[q] + n2[q] * g20[q] + n3[q] * g30[q];
          const double c0 = a * y0[q], c1 = a * y1[q];
          h00[q] = -X + c0 * (g00[q] * g00[q] + g10[q] * g10[q]) + c1 * (g20[q] * g20[q] + g30[q] * g30[q]) +
                   e0 * p0 * p0 + e1 * r0 * r0;
          h01[q] = Y * ii + c0 * (g00[q] * g01[q] + g10[q] * g11[q]) + c1 * (g20[q] * g21[q] + g30[q] * g31[q]) +
                   e0 * p0 * p1 + e1 * r0 * r1;
          h02[q] = Y * ij + c0 * (g00[q] * g02[q] + g10[q] * g12[q]) + c1 * (g20[q] * g22[q] + g30[q] * g32[q]) +
                   e0 * p0 * p2 + e1 * r0 * r2;
          h12[q] = X * ii * ij + c0 * (g01[q] * g02[q] + g11[q] * g12[q]) + c1 * (g21[q] * g22[q] + g31[q] * g32[q]) +
                   e0 * p1 * p2 + e1 * r1 * r2;
          h11[q] = 2 * (n0[q] * A0[q] + n1[q] * A1[q]) + c0 * (g01[q] * g01[q] + g11[q] * g11[q]) +
                   c1 * (g21[q] * g21[q] + g31[q] * g31[q]) + e0 * p1 * p1 + e1 * r1 * r1;
          h22[q] = 2 * (n2[q] * A2[q] + n3[q] * A3[q]) + c0 * (g02[q] * g02[q] + g12[q] * g12[q]) +
                   c1 * (g22[q] * g22[q] + g32[q] * g32[q]) + e0 * p2 * p2 + e1 * r2 * r2;
        }
        for (int q = 0; q < n; ++q) {
          const int k = k0 + q, i = I[q], j = J[q];
          if (wr_i(k, mode)) {
            double* K = Kd.p + 16 * (size_t)i;
            K[0] += h00[q];
            K[1] += h01[q];
            K[5] += h11[q];
            K[2] += g00[q];
            K[3] += g10[q];
            K[6] += g01[q];
            K[7] += g11[q];
          }
          if (wr_j(k, mode)) {
            double* K = Kd.p + 16 * (size_t)j;
            K[0] += h00[q];
            K[1] -= h02[q];
            K[5] += h22[q];
            K[2] -= g20[q];
            K[3] -= g30[q];
            K[6] += g22[q];
            K[7] += g32[q];
          }
          if (mode == 2) continue;
          const double M[16] = {-h00[q], -h01[q], -g00[q], -g10[q], h02[q], h12[q], g02[q], g12[q],
                                g20[q],  g21[q],  0,       0,       g30[q], g31[q], 0,      0};
          add_edge_tile(k, M);
          double* g = &gh[6 * (size_t)k];
          for (int d = 0; d < 3; ++d) {
            g[d] = d0[d][q];
            g[3 + d] = d1[d][q];
          }
          inS[k] = b0[q] > 0;
          inS[nl + k] = b1[q] > 0;
          if (b0[q] > 0) mine.push_back(stiff_row(k, 1, k, g, w0[q]));
          if (b1[q] > 0) mine.push_back(stiff_row(k, 2, nl + k, g + 3, w1[q]));
        }
      });
      angles(t, [&](int a, bool oi, bool oj) {
        const int k = ak[a];
        const bool own = bf[k] < bt[k] ? oi : oj;  // the part of the earlier bus owns the edge
        const double sg = sig(oA + a), e[3] = {1, 0, 0};
        if (sg * row_n2(e) > o.stiff) {
          if (own) {
            mine.push_back(stiff_row(k, 0, a, e, sg));
            inA[a] = 1;
          }
          return;
        }
        if (oi) Kd[16 * (size_t)bf[k]] += sg;
        if (oj) Kd[16 * (size_t)bt[k]] += sg;
        if (own) Ke[16 * (size_t)be[k]] -= sg;
      });
      for (int i = pb[t]; i < pb[t + 1]; ++i) {
        double* K = Kd.p + 16 * (size_t)i;
        K[4] = K[1];
        K[8] = K[2];
        K[12] = K[3];
        K[9] = K[6];
        K[13] = K[7];
        K[14] = K[11];
      }
    });
    srow.clear();
    for (auto& v : srow_t) srow.insert(srow.end(), v.begin(), v.end());
    finish_ref();
    build_groups();
  }
  // M: rows (th,v,lp,lq) of the from-bus, columns of the to-bus
  void add_edge_tile(int k, const double* M) {
    double* E = Ke.p + 16 * (size_t)be[k];
    if (bflip[k])
      for (int q = 0; q < 16; ++q) E[q] += M[q];
    else
      for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) E[c + 4 * r] += M[r + 4 * c];
  }
  void finish_tiles() {
    for (int i = 0; i < nb; ++i) {
      double* K = Kd.p + 16 * (size_t)i;
      K[4] = K[1];
      K[8] = K[2];
      K[12] = K[3];
      K[9] = K[6];
      K[13] = K[7];
      K[14] = K[11];
    }
    finish_ref();
  }
  void finish_ref() {
    double* K = Kd.p + 16 * (size_t)ref;
    for (int q = 0; q < 4; ++q) K[q] = K[4 * q] = 0;
    K[0] = 1;
    for (int k : ref_br) {
      double* E = Ke.p + 16 * (size_t)be[k];
      const bool refrow = std::max(bf[k], bt[k]) == ref;
      for (int q = 0; q < 4; ++q) (refrow ? E[4 * q] : E[q]) = 0;
    }
  }
  static inline __m256d tmul(const double* E, const double* x, __m256d a) {  // a - E x
    for (int c = 0; c < 4; ++c) a = _mm256_fnmadd_pd(_mm256_load_pd(E + 4 * c), _mm256_broadcast_sd(x + c), a);
    return a;
  }
  static inline __m256d tmult(const double* E, const double* x, __m256d a) {  // a - E' x
    const __m256d v = _mm256_loadu_pd(x);
    const __m256d p = _mm256_hadd_pd(_mm256_mul_pd(_mm256_load_pd(E), v), _mm256_mul_pd(_mm256_load_pd(E + 4), v));
    const __m256d q = _mm256_hadd_pd(_mm256_mul_pd(_mm256_load_pd(E + 8), v), _mm256_mul_pd(_mm256_load_pd(E + 12), v));
    return _mm256_sub_pd(a, _mm256_add_pd(_mm256_permute2f128_pd(p, q, 0x20), _mm256_permute2f128_pd(p, q, 0x31)));
  }
  void kmul_part(int t, const double* x, const double* b, double* r) const {  // r = b - K0 x on part t (b may be null)
    const double* K = Kd.p;
    const double* E = Ke.p;
    for (size_t i = pb[t]; i < (size_t)pb[t + 1]; ++i)
      _mm256_storeu_pd(r + 4 * i, tmul(K + 16 * i, x + 4 * i, b ? _mm256_loadu_pd(b + 4 * i) : _mm256_setzero_pd()));
    auto hi_ = [&](size_t e) {
      const size_t h = eH[e], l = eL[e];
      _mm256_storeu_pd(r + 4 * h, tmul(E + 16 * e, x + 4 * l, _mm256_loadu_pd(r + 4 * h)));
    };
    auto lo_ = [&](size_t e) {
      const size_t h = eH[e], l = eL[e];
      _mm256_storeu_pd(r + 4 * l, tmult(E + 16 * e, x + 4 * h, _mm256_loadu_pd(r + 4 * l)));
    };
    for (int e = pe[t]; e < pe[t + 1]; ++e) {
      hi_(e);
      lo_(e);
    }
    for (int e = pec[t]; e < pec[t + 1]; ++e) lo_(e);
    for (int e : eghost[t]) hi_(e);
  }
  void kmul_sub(const double* x, const double* b, double* r) const {
    par([&](int t) { kmul_part(t, x, b, r); });
  }

  // Solve A (x, q) = (rhs, 0) by flexible GMRES, preconditioned with the factor.
  // The stiff rows stay uneliminated in A: with t = sqrt(eff),
  //   A = [ K0  t a' ; t a  -eff/sig ],   true row multiplier y = t q.
  // The factor differs from A by the stiffness cap, reg_c and rounding only.
  kkt::AlignedBuf<double> gz, gq;
  size_t gM = 0;
  int n_solve = 0;
  // out = b - A x; b covers the bus part, the stiff rows' right-hand side is added when b is given
  void resid_A(const double* x, const double* b, double* out) const {
    const size_t N = 4 * (size_t)nb;
    kmul_sub(x, b, out);
    for (size_t j = 0; j < stiff.size(); ++j) {
      const Stiff& r = stiff[j];
      const double t = r.rt;
      row_add(r, -t * x[N + j], out);
      out[N + j] = -(t * row_dot(r, x) - r.dg * x[N + j]) - (b ? t * r.re : 0);
    }
  }
  void apply_M(double* x) {  // x := M^-1 x
    const size_t N = 4 * (size_t)nb;
    for (size_t j = 0; j < stiff.size(); ++j) row_add(stiff[j], stiff[j].rt * x[N + j], x);
    const int k = (int)capped.size();
    cval.resize(k);
    for (int q = 0; q < k; ++q) cval[q] = x[N + capped[q]];
    ls->solve(x, k ? cval.data() : nullptr);
    if (ls->lr.k)
      for (int q = 0; q < k; ++q) x[N + capped[q]] -= cval[q];
    for (size_t j = 0; j < stiff.size(); ++j) x[N + j] = stiff[j].rt * row_dot(stiff[j], x) - x[N + j];
    ++n_solve;
  }
  // The factor holds the stiffest rows with a capped weight. Undo the cap exactly.
  vector<int> capped;
  vector<double> cval, ced;
  vector<kkt::Solver::Entry> cent;
  void uncap() {
    capped.clear();
    cent.clear();
    ced.clear();
    ls->lr.k = 0;
    for (size_t j = 0; j < stiff.size(); ++j)
      if (stiff[j].dg < 1 - 1e-9) {
        const Stiff& r = stiff[j];
        capped.push_back((int)j);
        cent.push_back({4 * r.i, r.i == ref ? 0 : r.rt * r.a[0]});
        cent.push_back({4 * r.i + 1, r.rt * r.a[1]});
        cent.push_back({4 * r.j, r.j == ref ? 0 : -r.rt * r.a[0]});
        cent.push_back({4 * r.j + 1, r.rt * r.a[2]});
        ced.push_back(r.dg / (1 - r.dg));
      }
    if (!ls->low_rank((int)capped.size(), cent, ced)) capped.clear();  // then the iterative solver does it
  }
  // Row weights: a residual of 1 is what the Newton step tolerates. Dual rows (th, v),
  // balance rows, and stiff rows (scaled by sqrt(eff)) have different units.
  double tol_d = 1e-9, tol_p = 1e-9, tol_s = 1e-9;
  // a stiff row moves a slack of size sqrt(mu / sig): its error must be small against that
  double tol_q(const Stiff& r) const {
    return std::min(r.rt * tol_p, std::max(std::min(tol_p, tol_d), tol_s * std::sqrt(r.dg)));
  }
  void weigh(double* v) const {
    const __m256d f = _mm256_setr_pd(1 / tol_d, 1 / tol_d, 1 / tol_p, 1 / tol_p);
    par([&](int t) {
      for (size_t i = 4 * (size_t)pb[t]; i < 4 * (size_t)pb[t + 1]; i += 4)
        _mm256_storeu_pd(v + i, _mm256_mul_pd(_mm256_loadu_pd(v + i), f));
    });
    for (size_t j = 0; j < stiff.size(); ++j) v[4 * (size_t)nb + j] /= stiff[j].tq;
  }
  void weigh_block(double* v, size_t a, size_t e) const {
    const size_t N = 4 * (size_t)nb;
    if (a >= N) {
      for (size_t j = a; j < e; ++j) v[j] /= stiff[j - N].tq;
      return;
    }
    const __m256d f = _mm256_setr_pd(1 / tol_d, 1 / tol_d, 1 / tol_p, 1 / tol_p);
    for (size_t i = a; i < e; i += 4) _mm256_storeu_pd(v + i, _mm256_mul_pd(_mm256_loadu_pd(v + i), f));
  }
  void unweigh(double* z, const double* v) const {  // z = W^-1 v
    const __m256d f = _mm256_setr_pd(tol_d, tol_d, tol_p, tol_p);
    par([&](int t) {
      for (size_t i = 4 * (size_t)pb[t]; i < 4 * (size_t)pb[t + 1]; i += 4)
        _mm256_storeu_pd(z + i, _mm256_mul_pd(_mm256_loadu_pd(v + i), f));
    });
    for (size_t j = 0; j < stiff.size(); ++j) z[4 * (size_t)nb + j] = v[4 * (size_t)nb + j] * stiff[j].tq;
  }
  double maxabs(const double* v) const {
    par([&](int t) {
      double m = 0;
#pragma omp simd reduction(max : m)
      for (size_t i = 4 * (size_t)pb[t]; i < 4 * (size_t)pb[t + 1]; ++i) m = std::max(m, std::fabs(v[i]));
      acc[t].a[0] = m;
    });
    double m = 0;
    for (int t = 0; t < nt; ++t) m = std::max(m, acc[t].a[0]);
    for (size_t j = 0; j < stiff.size(); ++j) m = std::max(m, std::fabs(v[4 * (size_t)nb + j]));
    return m < INF ? m : INF;
  }
  // GCR, preconditioned by the factors: W A Z = Q R with Q orthonormal, x = Z R^-1 c. The space
  // is kept for every right-hand side solved with the same factors, so correctors start from it.
  // Each step makes two passes over the vectors, in blocks that fit in cache.
  int gk = 0;
  bool gnew = true;  // set after each factorization
  vector<double> gR, gc;
  static constexpr size_t VB = 512;
  template <class Fn>
  void blocks(Fn f) const {  // f(thread, begin, end), blocks of VB entries
    par([&](int t) {
      for (size_t a = 4 * (size_t)pb[t], e = 4 * (size_t)pb[t + 1]; a < e; a += VB) f(t, a, std::min(a + VB, e));
      if (t == 0 && !stiff.empty()) f(t, 4 * (size_t)nb, 4 * (size_t)nb + stiff.size());
    });
  }
  static double dot(const double* a, const double* b, size_t i, size_t e) {
    double t = 0;
#pragma omp simd reduction(+ : t)
    for (size_t k = i; k < e; ++k) t += a[k] * b[k];
    return t;
  }
  void solve_kkt() {
    const size_t N = 4 * (size_t)nb, M = N + stiff.size();
    const int mm = o.kspace, st = mm + 8;
    for (auto& r : stiff) r.tq = tol_q(r);
    if (gnew || gM != M) {
      gk = 0;
      gnew = false;
      gM = M;
    }
    if (sol.n < M || gz.n < M * mm) {  // the number of stiff rows varies: leave room, and touch pages only when used
      const size_t cap = N + 2 * stiff.size() + N / 8 + 64;
      sol.resize(cap);
      res.resize(cap);
      gz.renew(cap * mm);
      gq.renew(cap * mm);
    }
    gR.resize(mm * mm);
    gc.assign(mm, 0.0);
    gacc.resize((size_t)nt * st);
    double *x = sol.p, *r = res.p;
    par([&](int t) {
      std::memset(x + 4 * (size_t)pb[t], 0, 32 * (size_t)(pb[t + 1] - pb[t]));
      std::memcpy(r + 4 * (size_t)pb[t], rhs.p + 4 * (size_t)pb[t], 32 * (size_t)(pb[t + 1] - pb[t]));
    });
    for (size_t j = 0; j < stiff.size(); ++j) {
      x[N + j] = 0;
      r[N + j] = -stiff[j].rt * stiff[j].re;
    }
    weigh(r);
    auto clear = [&] { std::fill(gacc.begin(), gacc.end(), 0.0); };
    auto total = [&](int k) {
      double v = 0;
      for (int t = 0; t < nt; ++t) v += gacc[(size_t)t * st + k];
      return v;
    };
    auto largest = [&] {
      double v = 0;
      for (int t = 0; t < nt; ++t) {
        const double a = gacc[(size_t)t * st];
        if (!(a <= v)) v = a;
      }
      return v < INF ? v : INF;
    };
    auto big = [](const double* v, size_t a, size_t e) {
      double m = 0, z = 0;
#pragma omp simd reduction(max : m) reduction(+ : z)
      for (size_t i = a; i < e; ++i) {
        m = std::max(m, std::fabs(v[i]));
        z += v[i];
      }
      return z - z == 0 ? m : INF;
    };
    auto flush = [&] {  // x += Z R^-1 c
      if (gk == 0) return;
      vector<double> y(gc.begin(), gc.begin() + gk);
      for (int k = gk - 1; k >= 0; --k) {
        for (int q = k + 1; q < gk; ++q) y[k] -= gR[k + (size_t)mm * q] * y[q];
        y[k] /= gR[k + (size_t)mm * k];
      }
      blocks([&](int, size_t a, size_t e) {
        for (int k = 0; k < gk; ++k) {
          const double *z = gz.p + M * k, c = y[k];
          for (size_t i = a; i < e; ++i) x[i] += c * z[i];
        }
      });
      std::fill(gc.begin(), gc.end(), 0.0);
    };
    if (gk > 0) {
      clear();
      blocks([&](int t, size_t a, size_t e) {
        for (int k = 0; k < gk; ++k) gacc[(size_t)t * st + k] += dot(gq.p + M * k, r, a, e);
      });
      for (int k = 0; k < gk; ++k) gc[k] = total(k);
      clear();
      blocks([&](int t, size_t a, size_t e) {
        for (int k = 0; k < gk; ++k) {
          const double *q = gq.p + M * k, c = gc[k];
          for (size_t i = a; i < e; ++i) r[i] -= c * q[i];
        }
        double& m = gacc[(size_t)t * st];
        m = std::max(m, big(r, a, e));
      });
      rel_res = largest();
    } else
      rel_res = maxabs(r);
    double last = INF, first = rel_res;
    for (int it = 0; it <= o.refine && rel_res > 1 && rel_res < INF; ++it) {
      if (it % 4 == 0) {
        if (rel_res > 0.5 * last) break;
        last = rel_res;
      }
      if (gk == mm) {
        flush();
        gk = 0;
      }
      double *z = gz.p + M * gk, *q = gq.p + M * gk;
      unweigh(z, r);
      apply_M(z);
      resid_A(z, nullptr, q);  // q = -W A z, weighted in the first pass below
      double* R = &gR[(size_t)mm * gk];
      std::fill(R, R + mm, 0.0);
      double n0 = 0, n1 = 0, qr = 0, sg = -1;
      for (int pass = 0; pass < 3; ++pass) {
        clear();
        blocks([&](int t, size_t a, size_t e) {
          double* g = &gacc[(size_t)t * st];
          if (pass == 0) weigh_block(q, a, e);
          for (int k = 0; k < gk; ++k) g[k] += dot(gq.p + M * k, q, a, e);
          g[gk] += dot(q, q, a, e);
          g[gk + 1] += dot(q, r, a, e);
        });
        vector<double> c(gk);
        double s2 = 0;
        for (int k = 0; k < gk; ++k) {
          c[k] = total(k);
          R[k] += sg * c[k];
          s2 += c[k] * c[k];
        }
        const double nn = total(gk);
        n0 = std::sqrt(nn);
        qr = total(gk + 1);
        const bool good = nn - s2 > 0.01 * nn;  // else cancellation: orthogonalise again
        n1 = good ? std::sqrt(nn - s2) : 1;
        // r is orthogonal to Q, so r.(q - Q c) = r.q
        const double f = good ? sg / n1 : 1, al = good ? qr * f : 0;
        clear();
        blocks([&](int t, size_t a, size_t e) {
          for (int k = 0; k < gk; ++k) {
            const double *qk = gq.p + M * k, ck = c[k];
            for (size_t i = a; i < e; ++i) q[i] -= ck * qk[i];
          }
          for (size_t i = a; i < e; ++i) {
            q[i] *= f;
            r[i] -= al * q[i];
          }
          double& m = gacc[(size_t)t * st];
          m = std::max(m, big(r, a, e));
        });
        if (good) {
          R[gk] = n1;
          gc[gk] = al;
          break;
        }
        n1 = 0;
      }
      if (!(n1 > 0) || !(n0 < INF)) break;
      ++gk;
      rel_res = largest();
      if (rel_res <= 1 && first > 1e7) {  // r was updated many digits down: recompute it
        first = 0;
        flush();
        resid_A(x, rhs.p, r);
        weigh(r);
        rel_res = maxabs(r);
      }
    }
    flush();
    for (size_t j = 0; j < stiff.size(); ++j) stiff[j].y = stiff[j].rt * sol[N + j];
  }

  // Newton direction for residuals (cb, rF, rh, ra) and barrier targets (tL, tU, tS).
  // cb is the balance residual written with the flow variables f.
  vector<double> rg;  // dual residuals of the generators: stored, because if the compiler merges dlam - rg into
                      // (lam + dlam) - ..., the rounding of lam divided by a curvature of ~1e-8 unbalances the bus
  void direction() {
    rg.resize(2 * (size_t)ng);
    auto t0 = Clock::now();
    double* b = rhs.p;
    auto rp_ = [&](int g) { return (2 * c2[g] * w[oP + g] + c1[g]) * fs - lam[2 * gbus[g]] + gbar(oP + g); };
    auto rq = [&](int g) { return -lam[2 * gbus[g] + 1] + gbar(oQ + g); };
    par([&](int t) {
      for (int i = pb[t]; i < pb[t + 1]; ++i) {
        b[4 * i] = 0;
        b[4 * i + 1] = -2 * w[i] * (gs[i] * lam[2 * i] - bs[i] * lam[2 * i + 1]) - gbar(i);
        b[4 * i + 2] = -cb[2 * i];
        b[4 * i + 3] = -cb[2 * i + 1];
      }
      lines(t, [&](int k0, int n, int mode) {
        alignas(64) double u0[BL], u1[BL], u2[BL];
        const int *I = &bf[k0], *J = &bt[k0];
        const double *W = &wt[k0], *r0 = &rF[0][k0], *r1 = &rF[1][k0], *r2 = &rF[2][k0], *r3 = &rF[3][k0],
                     *L = lam.data();
        const double *f0 = &fl[0][k0], *f1 = &fl[1][k0], *f2 = &fl[2][k0], *f3 = &fl[3][k0], *y0 = &y[k0],
                     *y1 = &y[nl + k0];
        const double *z0 = &zs[k0], *z1 = &zs[nl + k0], *s0 = &s[k0], *s1 = &s[nl + k0], *h0 = &rh[k0],
                     *h1 = &rh[nl + k0], *t0_ = &tS[k0], *t1_ = &tS[nl + k0];
        const char *in0 = &inS[k0], *in1 = &inS[nl + k0];
        const double* g = &gh[6 * (size_t)k0];
        const double *g00 = &G[0][0][k0], *g01 = &G[0][1][k0], *g02 = &G[0][2][k0], *g10 = &G[1][0][k0],
                     *g11 = &G[1][1][k0], *g12 = &G[1][2][k0];
        const double *g20 = &G[2][0][k0], *g21 = &G[2][1][k0], *g22 = &G[2][2][k0], *g30 = &G[3][0][k0],
                     *g31 = &G[3][1][k0], *g32 = &G[3][2][k0];
#pragma omp simd
        for (int q = 0; q < n; ++q) {
          const double a = 2 * W[q];
          const double e0 = (t0_[q] + (in0[q] ? 0.0 : z0[q]) * (h0[q] + a * (f0[q] * r0[q] + f1[q] * r1[q]))) / s0[q];
          const double e1 = (t1_[q] + (in1[q] ? 0.0 : z1[q]) * (h1[q] + a * (f2[q] * r2[q] + f3[q] * r3[q]))) / s1[q];
          const double m0 = L[2 * I[q]] + a * y0[q] * r0[q], m1 = L[2 * I[q] + 1] + a * y0[q] * r1[q];
          const double m2 = L[2 * J[q]] + a * y1[q] * r2[q], m3 = L[2 * J[q] + 1] + a * y1[q] * r3[q];
          u0[q] = m0 * g00[q] + m1 * g10[q] + m2 * g20[q] + m3 * g30[q] + e0 * g[6 * q] + e1 * g[6 * q + 3];
          u1[q] = m0 * g01[q] + m1 * g11[q] + m2 * g21[q] + m3 * g31[q] + e0 * g[6 * q + 1] + e1 * g[6 * q + 4];
          u2[q] = m0 * g02[q] + m1 * g12[q] + m2 * g22[q] + m3 * g32[q] + e0 * g[6 * q + 2] + e1 * g[6 * q + 5];
        }
        for (int q = 0; q < n; ++q) {
          if (wr_i(k0 + q, mode)) {
            double* x = b + 4 * (size_t)I[q];
            x[0] -= u0[q];
            x[1] -= u1[q];
            x[2] -= r0[q];
            x[3] -= r1[q];
          }
          if (wr_j(k0 + q, mode)) {
            double* x = b + 4 * (size_t)J[q];
            x[0] += u0[q];
            x[1] -= u2[q];
            x[2] -= r2[q];
            x[3] -= r3[q];
          }
        }
      });
      for (int g = pg[t]; g < pg[t + 1]; ++g) {
        rg[2 * g] = rp_(g);
        rg[2 * g + 1] = rq(g);
        if (!fixed[oP + g]) b[4 * gbus[g] + 2] -= rg[2 * g] / hgp(g, cur_dw);
        if (!fixed[oQ + g]) b[4 * gbus[g] + 3] -= rg[2 * g + 1] / hgq(g, cur_dw);
      }
      angles(t, [&](int a, bool oi, bool oj) {
        const double v = gbar(oA + a) + (inA[a] ? 0 : sig(oA + a) * ra[a]);
        if (oi) b[4 * bf[ak[a]]] -= v;
        if (oj) b[4 * bt[ak[a]]] += v;
      });
    });
    groups_rhs(b);
    b[4 * (size_t)ref] = 0;
    solve_kkt();
    par([&](int t) {
      for (int i = pb[t]; i < pb[t + 1]; ++i) {
        dth[i] = sol[4 * i];
        dw[i] = sol[4 * i + 1];
        dlam[2 * i] = sol[4 * i + 2];
        dlam[2 * i + 1] = sol[4 * i + 3];
      }
      for (int g = pg[t]; g < pg[t + 1]; ++g) {
        if (!fixed[oP + g]) dw[oP + g] = (dlam[2 * gbus[g]] - rg[2 * g]) / hgp(g, cur_dw);
        if (!fixed[oQ + g]) dw[oQ + g] = (dlam[2 * gbus[g] + 1] - rg[2 * g + 1]) / hgq(g, cur_dw);
      }
    });
    par([&](int t) {
      const double* X = sol.p;
      own_lines(t, [&](int k0, int n) {
        const int *I = &bf[k0], *J = &bt[k0];
        const double *W = &wt[k0], *r0 = &rF[0][k0], *r1 = &rF[1][k0], *r2 = &rF[2][k0], *r3 = &rF[3][k0];
        const double *f0 = &fl[0][k0], *f1 = &fl[1][k0], *f2 = &fl[2][k0], *f3 = &fl[3][k0], *h0 = &rh[k0],
                     *h1 = &rh[nl + k0];
        const double *z0 = &zs[k0], *z1 = &zs[nl + k0], *s0 = &s[k0], *s1 = &s[nl + k0], *t0_ = &tS[k0],
                     *t1_ = &tS[nl + k0];
        double *d0 = &dfl[0][k0], *d1 = &dfl[1][k0], *d2 = &dfl[2][k0], *d3 = &dfl[3][k0], *e0 = &ds[k0],
               *e1 = &ds[nl + k0], *q0 = &dzs[k0], *q1 = &dzs[nl + k0];
        const double *g00 = &G[0][0][k0], *g01 = &G[0][1][k0], *g02 = &G[0][2][k0], *g10 = &G[1][0][k0],
                     *g11 = &G[1][1][k0], *g12 = &G[1][2][k0];
        const double *g20 = &G[2][0][k0], *g21 = &G[2][1][k0], *g22 = &G[2][2][k0], *g30 = &G[3][0][k0],
                     *g31 = &G[3][1][k0], *g32 = &G[3][2][k0];
#pragma omp simd
        for (int q = 0; q < n; ++q) {
          const size_t i = 4 * (size_t)I[q], j = 4 * (size_t)J[q];
          const double dt = X[i] - X[j], vi = X[i + 1], vj = X[j + 1], a = 2 * W[q];
          d0[q] = g00[q] * dt + g01[q] * vi + g02[q] * vj + r0[q];
          d1[q] = g10[q] * dt + g11[q] * vi + g12[q] * vj + r1[q];
          d2[q] = g20[q] * dt + g21[q] * vi + g22[q] * vj + r2[q];
          d3[q] = g30[q] * dt + g31[q] * vi + g32[q] * vj + r3[q];
          e0[q] = -h0[q] - a * (f0[q] * d0[q] + f1[q] * d1[q]);
          e1[q] = -h1[q] - a * (f2[q] * d2[q] + f3[q] * d3[q]);
          q0[q] = (t0_[q] - z0[q] * e0[q]) / s0[q] - z0[q];
          q1[q] = (t1_[q] - z1[q] * e1[q]) / s1[q] - z1[q];
        }
      });
    });
    if (nA > 0)
      par([&](int t) {
        for (int a = at(nA, t); a < at(nA, t + 1); ++a) dw[oA + a] = dth[bf[ak[a]]] - dth[bt[ak[a]]] + ra[a];
      });
    groups_back(sol.p);  // overwrites ds, dzs, dw of stiff rows with accurate values
    par([&](int t) {
      const double *X = w.data(), *A_ = lo.data(), *B_ = hi.data(), *P = zl.data(), *Q = zu.data(), *N = nofix.data(),
                   *D = dw.data(), *TL = tL.data(), *TU = tU.data();
      double *dP = dzl.data(), *dQ = dzu.data();
#pragma omp simd
      for (int i = at(nB, t); i < at(nB, t + 1); ++i) {
        dP[i] = N[i] > 0 ? (TL[i] - P[i] * D[i]) / (X[i] - A_[i]) - P[i] : 0.0;
        dQ[i] = N[i] > 0 ? (TU[i] + Q[i] * D[i]) / (B_[i] - X[i]) - Q[i] : 0.0;
      }
    });
    R.t_back += secs(t0, Clock::now());
  }
  // step of the flow multipliers; only the direction finally used needs it
  void flow_multipliers() {
    par([&](int t) {
      own_lines(t, [&](int k0, int n) {
        const int *I = &bf[k0], *J = &bt[k0];
        const double *W = &wt[k0], *L = lam.data(), *D = dlam.data(), *y0 = &y[k0], *y1 = &y[nl + k0], *z0 = &zs[k0],
                     *z1 = &zs[nl + k0], *q0 = &dzs[k0], *q1 = &dzs[nl + k0];
        const double *f0 = &fl[0][k0], *f1 = &fl[1][k0], *f2 = &fl[2][k0], *f3 = &fl[3][k0], *d0 = &dfl[0][k0],
                     *d1 = &dfl[1][k0], *d2 = &dfl[2][k0], *d3 = &dfl[3][k0];
        const double *n0 = &nu[0][k0], *n1 = &nu[1][k0], *n2 = &nu[2][k0], *n3 = &nu[3][k0];
        double *m0 = &dnu[0][k0], *m1 = &dnu[1][k0], *m2 = &dnu[2][k0], *m3 = &dnu[3][k0];
#pragma omp simd
        for (int q = 0; q < n; ++q) {
          const double a = 2 * W[q], c0 = a * (z0[q] + q0[q]), c1 = a * (z1[q] + q1[q]), e0 = a * y0[q], e1 = a * y1[q];
          const int i = 2 * I[q], j = 2 * J[q];
          m0[q] = L[i] + D[i] + c0 * f0[q] + e0 * d0[q] - n0[q];
          m1[q] = L[i + 1] + D[i + 1] + c0 * f1[q] + e0 * d1[q] - n1[q];
          m2[q] = L[j] + D[j] + c1 * f2[q] + e1 * d2[q] - n2[q];
          m3[q] = L[j + 1] + D[j + 1] + c1 * f3[q] + e1 * d3[q] - n3[q];
        }
      });
    });
  }

  void max_step(double tau, double& ap, double& ad) const {
    par([&](int t) {
      double p = 1, d = 1;
      const double *X = w.data(), *A_ = lo.data(), *B_ = hi.data(), *P = zl.data(), *Q = zu.data(), *V = dw.data(),
                   *dP = dzl.data(), *dQ = dzu.data();
#pragma omp simd reduction(min : p, d)
      for (int i = at(nB, t); i < at(nB, t + 1); ++i) {  // fixed variables have zero steps
        p = std::min(p, V[i] < 0 ? -tau * (X[i] - A_[i]) / V[i] : V[i] > 0 ? tau * (B_[i] - X[i]) / V[i] : 1.0);
        d = std::min(d, std::min(dP[i] < 0 ? -tau * P[i] / dP[i] : 1.0, dQ[i] < 0 ? -tau * Q[i] / dQ[i] : 1.0));
      }
      const double *S = s.data(), *D = ds.data(), *Z = zs.data(), *E = dzs.data();
#pragma omp simd reduction(min : p, d)
      for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i) {
        p = std::min(p, D[i] < 0 ? -tau * S[i] / D[i] : 1.0);
        d = std::min(d, E[i] < 0 ? -tau * Z[i] / E[i] : 1.0);
      }
      acc[t].a[0] = p;
      acc[t].a[1] = d;
    });
    ap = ad = 1;
    for (int t = 0; t < nt; ++t) {
      ap = std::min(ap, acc[t].a[0]);
      ad = std::min(ad, acc[t].a[1]);
    }
  }

  // --------------------------------------------------------- starting point --
  // Weighted least-squares step onto the linearized balance that minimizes line loading
  // and ignores all inequalities (restored by clipping into the boxes).
  void powerflow_step(bool first) {
    auto t0 = Clock::now();
    if (first) {
      for (int k = 0; k < nl; ++k) {
        const double vi = w[bf[k]], vj = w[bt[k]], c = vi * vj * std::cos(shf[k]), t = vi * vj * std::sin(shf[k]);
        const double d = th[bf[k]] - th[bt[k]] - shf[k];
        for (int q = 0; q < 4; ++q) {
          const double x = C[q][k] * c + S[q][k] * t, v2 = q < 2 ? vi * vi : vj * vj;
          G[q][0][k] = -C[q][k] * t + S[q][k] * c;
          G[q][1][k] = (x + (q < 2 ? 2 * A[q][k] * v2 : 0)) / vi;
          G[q][2][k] = (x + (q < 2 ? 0 : 2 * A[q][k] * v2)) / vj;
          F[q][k] = A[q][k] * v2 + x + G[q][0][k] * d;
        }
      }
    }
    std::memset(Kd.p, 0, (size_t)nb * 16 * sizeof(double));
    std::memset(Ke.p, 0, (size_t)ne * 16 * sizeof(double));
    balance(F, w, cb);
    auto wid = [&](int i) {
      const double d = std::min(hi[i] - lo[i], 100.0);
      return d * d;
    };
    auto mid = [&](int i) { return 0.5 * (lo[i] + hi[i]); };
    for (int i = 0; i < nb; ++i) {
      double *K = Kd.p + 16 * (size_t)i, *b = rhs.p + 4 * (size_t)i;
      const double wv = o.init_wv / wid(i);
      K[0] = o.init_wth;
      K[5] = wv;
      K[6] = 2 * gs[i] * w[i];
      K[7] = -2 * bs[i] * w[i];
      K[10] = -o.init_sp;
      K[15] = -o.init_sq;  // soft balance: the IPM closes the rest
      b[0] = 0;
      b[1] = -wv * (w[i] - mid(i));
      b[2] = -cb[2 * i];
      b[3] = -cb[2 * i + 1];
    }
    for (int g = 0; g < ng; ++g) {
      double *K = Kd.p + 16 * (size_t)gbus[g], *b = rhs.p + 4 * (size_t)gbus[g];
      if (!fixed[oP + g]) {
        K[10] -= wid(oP + g);
        b[2] += mid(oP + g) - w[oP + g];
      }
      if (!fixed[oQ + g]) {
        K[15] -= wid(oQ + g);
        b[3] += mid(oQ + g) - w[oQ + g];
      }
    }
    for (int k = 0; k < nl; ++k) {
      double *Ki = Kd.p + 16 * (size_t)bf[k], *Kj = Kd.p + 16 * (size_t)bt[k];
      const double a = std::min(o.init_wdiff * ysr[k] * ysr[k], 1e10), ti = 1 / tap[k];
      Ki[0] += a;
      Kj[0] += a;
      Ki[5] += a * ti * ti;
      Kj[5] += a;
      const double et = th[bf[k]] - th[bt[k]] - shf[k], ev = w[bf[k]] * ti - w[bt[k]];
      double *bi = rhs.p + 4 * (size_t)bf[k], *bj = rhs.p + 4 * (size_t)bt[k];
      bi[0] -= a * et;
      bj[0] += a * et;
      bi[1] -= a * ti * ev;
      bj[1] += a * ev;
      Ki[2] += G[0][0][k];
      Ki[3] += G[1][0][k];
      Ki[6] += G[0][1][k];
      Ki[7] += G[1][1][k];
      Kj[2] -= G[2][0][k];
      Kj[3] -= G[3][0][k];
      Kj[6] += G[2][2][k];
      Kj[7] += G[3][2][k];
      const double M[16] = {-a, 0, -G[0][0][k], -G[1][0][k], 0, -a * ti, G[0][2][k], G[1][2][k], G[2][0][k], G[2][1][k],
                            0,  0, G[3][0][k],  G[3][1][k],  0, 0};
      add_edge_tile(k, M);
    }
    finish_tiles();
    rhs[4 * (size_t)ref] = 0;
    ls->factor(Kd.p, Ke.p);
    ++R.nfact;
    std::memcpy(sol.p, rhs.p, 4 * (size_t)nb * sizeof(double));
    ls->solve(sol.p);
    double rn = 0, rn0 = 0;
    for (int it = 0; it < 3; ++it) {
      kmul_sub(sol.p, rhs.p, res.p);
      rn = 0;
      for (int i = 0; i < 4 * nb; ++i) rn = std::max(rn, std::fabs(res[i]));
      if (it == 0) rn0 = rn;
      if (it == 2 || rn < 1e-9) break;
      ls->solve(res.p);
      for (int i = 0; i < 4 * nb; ++i) sol[i] += res[i];
    }
    const double* d = sol.p;
    double chk = 0;
    for (int i = 0; i < 4 * nb; ++i) chk += d[i];
    if (!std::isfinite(chk)) return;
    auto clip = [&](int i, double v) {
      const double m = 0.05 * (hi[i] - lo[i]);
      return std::min(std::max(v, lo[i] + m), hi[i] - m);
    };
    double av = 1;
    for (int i = 0; i < nb; ++i) {
      const double x = d[4 * (size_t)i + 1], m = 0.05 * (hi[i] - lo[i]);
      if (x > 0) av = std::min(av, std::max(0.0, hi[i] - m - w[i]) / x);
      if (x < 0) av = std::min(av, std::max(0.0, w[i] - lo[i] - m) / -x);
    }
    for (int i = 0; i < nb; ++i) {
      w[i] = av < o.init_vmin ? clip(i, w[i] + d[4 * i + 1]) : w[i] + av * d[4 * i + 1];
      th[i] += d[4 * i];
    }
    for (int g = 0; g < ng; ++g) {
      const double* q = d + 4 * (size_t)gbus[g];
      if (!fixed[oP + g]) w[oP + g] = clip(oP + g, mid(oP + g) + wid(oP + g) * q[2]);
      if (!fixed[oQ + g]) w[oQ + g] = clip(oQ + g, mid(oQ + g) + wid(oQ + g) * q[3]);
    }
    if (o.verbose > 2) {
      int kk = 0;
      double e = 0;
      for (int k = 0; k < nl; ++k)
        if (std::fabs(shf[k]) * ysr[k] * rate[k] > e) {
          e = std::fabs(shf[k]) * ysr[k] * rate[k];
          kk = k;
        }
      double mc = 0;
      int mi = 0;
      for (int i = 0; i < 2 * nb; ++i)
        if (std::fabs(cb[i]) > mc) {
          mc = std::fabs(cb[i]);
          mi = i;
        }
      std::printf(
          "start: solve residual %.1e -> %.1e, balance before %.1e at bus %d; line %d-%d shift %.4f angle now %.4f dv "
          "%.4f %.4f av %.2f\n",
          rn0, rn, mc, bus_id[mi / 2], bus_id[bf[kk]], bus_id[bt[kk]], shf[kk], th[bf[kk]] - th[bt[kk]],
          d[4 * (size_t)bf[kk] + 1], d[4 * (size_t)bt[kk] + 1], av);
    }
    tie_voltages(0.05);
    flows(th, w);
    R.t_factor += secs(t0, Clock::now());
  }

  vector<int> clus;  // representative bus of each low-impedance cluster
  vector<double> clo, chi, cv, cn;
  void build_clusters() {
    clus.resize(nb);
    std::iota(clus.begin(), clus.end(), 0);
    auto find = [&](int i) {
      while (clus[i] != i) i = clus[i] = clus[clus[i]];
      return i;
    };
    clo = vlo;
    chi = vhi;
    for (int k = 0; k < nl; ++k) {
      if (ysr[k] * rate[k] < o.ytie || std::fabs(tap[k] - 1) > 1e-9) continue;
      const int a = find(bf[k]), b = find(bt[k]);
      if (a == b) continue;
      const double l = std::max(clo[a], clo[b]), h = std::min(chi[a], chi[b]);
      if (h - l < 0.2 * std::min(chi[a] - clo[a], chi[b] - clo[b])) continue;  // boxes barely overlap
      clus[b] = a;
      clo[a] = l;
      chi[a] = h;
    }
    for (int i = 0; i < nb; ++i) clus[i] = find(i);
  }
  void tie_voltages(double margin) {
    cv.assign(nb, 0.0);
    cn.assign(nb, 0.0);
    for (int i = 0; i < nb; ++i) {
      cv[clus[i]] += w[i];
      cn[clus[i]] += 1;
    }
    for (int i = 0; i < nb; ++i) {
      const int c = clus[i];
      const double m = margin * (chi[c] - clo[c]);
      w[i] = std::min(std::max(cv[c] / cn[c], clo[c] + m), chi[c] - m);
    }
  }
  void start_common() {
    vector<char> seen(ne, 0);
    for (int k = 0; k < nl; ++k) {
      if (!seen[be[k]]) {
        seen[be[k]] = 1;
        ered.push_back(k);
      }
      if (bf[k] == ref || bt[k] == ref) ref_br.push_back(k);
    }
    for (int q = 0; q < 4; ++q)
      for (auto* v : {&fl[q], &dfl[q], &nu[q], &dnu[q], &rF[q]}) v->assign(nl, 0.0);
    reg_c = o.regc;
  }
  // Starts from a settled point of an earlier solve. Voltages stay where they were unless a limit
  // moved: shifting neighbors on a line of low impedance apart changes its flow by tens of p.u.
  bool warm_point(const State& st) {
    const double mu = st.mu;
    std::unordered_map<int, int> at_bus;
    at_bus.reserve(2 * st.bus.size());
    for (size_t i = 0; i < st.bus.size(); ++i) at_bus[st.bus[i]] = (int)i;
    for (int i = 0; i < nb; ++i)
      if (!at_bus.count(bus_id[i])) return false;  // another network
    build_clusters();
    start_common();
    y.assign(2 * nl, 0.0);
    ya.assign(nA, 0.0);
    // x with x - mu / x = d - z: the slack that suits both the old slack d and the old multiplier z
    auto pair = [mu](double d, double z) {
      d -= z;
      const double e = std::sqrt(d * d + 4 * mu);
      return d > 0 ? 0.5 * (d + e) : 2 * mu / (e - d);
    };
    auto put = [&](int i, double v, double a, double b) {  // variable i: old value and multipliers
      if (fixed[i]) {
        w[i] = 0.5 * (lo[i] + hi[i]);
        return;
      }
      const double h = 0.5 * (hi[i] - lo[i]), m = 0.01;
      if (v - lo[i] < m * std::min(h, mu / a))
        v = lo[i] + std::min(h, pair(v - lo[i], a));
      else if (hi[i] - v < m * std::min(h, mu / b))
        v = hi[i] - std::min(h, pair(hi[i] - v, b));
      const double p = mu / (v - lo[i]), q = mu / (hi[i] - v);
      w[i] = v;
      zl[i] = std::min(std::max(a, p / o.kappa), p * o.kappa);
      zu[i] = std::min(std::max(b, q / o.kappa), q * o.kappa);
    };
    auto mid = [&](int i) {
      const double h = 0.5 * (hi[i] - lo[i]);
      put(i, lo[i] + h, mu / h, mu / h);
    };
    for (int i = 0; i < nb; ++i) {
      const double* v = &st.vb[6 * (size_t)at_bus[bus_id[i]]];
      th[i] = v[0];
      lam[2 * i] = fs * v[2];
      lam[2 * i + 1] = fs * v[3];
      put(i, v[1], fs * v[4], fs * v[5]);
    }
    const double tr = th[ref];
    for (double& x : th) x -= tr;
    auto rows = [](const vector<int>& id) {
      int m = 0;
      for (int x : id) m = std::max(m, x + 1);
      vector<int> p(m, -1);
      for (size_t i = 0; i < id.size(); ++i) p[id[i]] = (int)i;
      return p;
    };
    const auto pg_ = rows(st.gen), pl_ = rows(st.br);
    for (int g = 0; g < ng; ++g) {
      const int q = gen_id[g] < (int)pg_.size() ? pg_[gen_id[g]] : -1;
      if (q < 0) {
        mid(oP + g);
        mid(oQ + g);
        continue;
      }
      const double* v = &st.vg[6 * (size_t)q];
      put(oP + g, v[0], fs * v[2], fs * v[3]);
      put(oQ + g, v[1], fs * v[4], fs * v[5]);
    }
    flows(th, w);
    for (int k = 0, a = 0; k < nl; ++k) {
      const int c = br_id[k] < (int)pl_.size() ? pl_[br_id[k]] : -1;
      const double* v = c < 0 ? nullptr : &st.vl[4 * (size_t)c];
      if (a < nA && ak[a] == k) {
        const int i = oA + a;
        if (v)
          put(i, th[bf[k]] - th[bt[k]], fs * v[2], fs * v[3]);
        else
          mid(i);
        ya[a] = zu[i] - zl[i];
        ++a;
      }
      for (int e = 0; e < 2; ++e) {
        const int i = k + e * nl, j = 2 * (e ? bt[k] : bf[k]);
        const double p = F[2 * e][k], q = F[2 * e + 1][k];
        fl[2 * e][k] = p;
        fl[2 * e + 1][k] = q;
        s[i] = pair(rate[k] - wt[k] * (p * p + q * q), v ? fs * v[e] : 0.0);
        y[i] = zs[i] = mu / s[i];
        nu[2 * e][k] = lam[j] + 2 * wt[k] * y[i] * p;
        nu[2 * e + 1][k] = lam[j + 1] + 2 * wt[k] * y[i] * q;
      }
    }
    return true;
  }
  bool keep = false;  // store the settled points
  States kept;
  void save_state(double mu) {
    kept.at.emplace_back();
    State& st = kept.at.back();
    st.mu = mu;
    st.bus = bus_id;
    st.gen = gen_id;
    st.br = br_id;
    st.vb.assign(6 * (size_t)nb, 0.0);
    st.vg.assign(6 * (size_t)ng, 0.0);
    st.vl.assign(4 * (size_t)nl, 0.0);
    auto z = [&](double* v, int i) {
      v[0] = fixed[i] ? 0 : zl[i] / fs;
      v[1] = fixed[i] ? 0 : zu[i] / fs;
    };
    for (int i = 0; i < nb; ++i) {
      double* v = &st.vb[6 * (size_t)i];
      v[0] = th[i];
      v[1] = w[i];
      v[2] = lam[2 * i] / fs;
      v[3] = lam[2 * i + 1] / fs;
      z(v + 4, i);
    }
    for (int g = 0; g < ng; ++g) {
      double* v = &st.vg[6 * (size_t)g];
      v[0] = w[oP + g];
      v[1] = w[oQ + g];
      z(v + 2, oP + g);
      z(v + 4, oQ + g);
    }
    for (int k = 0; k < nl; ++k) {
      st.vl[4 * (size_t)k] = zs[k] / fs;
      st.vl[4 * (size_t)k + 1] = zs[nl + k] / fs;
    }
    for (int a = 0; a < nA; ++a) z(&st.vl[4 * (size_t)ak[a] + 2], oA + a);
  }
  void initial_point(double mu) {
    build_clusters();
    start_common();
    for (int i = 0; i < nB; ++i) {
      const double d = hi[i] - lo[i];
      w[i] = i < nb ? std::min(std::max(1.0, lo[i] + 0.25 * d), hi[i] - 0.25 * d) : 0.5 * (lo[i] + hi[i]);
    }
    tie_voltages(0.25);
    flows(th, w);
    powerflow_step(true);
    // angle rows, flows and slacks start strictly inside; the equality residuals take the rest
    y.assign(2 * nl, 0.0);
    ya.assign(nA, 0.0);
    for (int a = 0; a < nA; ++a) {
      const int j = oA + a, k = ak[a];
      const double m = 0.05 * (hi[j] - lo[j]);
      w[j] = std::min(std::max(th[bf[k]] - th[bt[k]], lo[j] + m), hi[j] - m);
    }
    for (int k = 0; k < nl; ++k) {
      for (int a = 0; a < 2; ++a) {
        const double p = F[2 * a][k], q = F[2 * a + 1][k], n = std::sqrt(p * p + q * q), c = o.finit * rate[k];
        const double sc = n > c ? c / n : 1;
        fl[2 * a][k] = sc * p;
        fl[2 * a + 1][k] = sc * q;
        s[k + a * nl] = rate[k] - wt[k] * sc * sc * n * n;
      }
    }
    for (int i = 0; i < nB; ++i)
      if (!fixed[i]) {
        zl[i] = mu / (w[i] - lo[i]);
        zu[i] = mu / (hi[i] - w[i]);
      }
    for (int i = 0; i < 2 * nl; ++i) y[i] = zs[i] = mu / s[i];
  }

  // Diagnostics (--verbose=4): compare every residual block at x + e d with the Newton prediction.
  // Residuals are written out independently of the solver's own evaluation.
  void check_direction(double mu) {
    struct St {
      vector<double> th, w, s, fl[4], lam, nu[4], y, ya, zl, zu, zs;
    };
    auto residuals = [&](const St& x) {
      vector<vector<double>> r(9);
      vector<double> gt_(nb, 0.0), gv(nb, 0.0), bal(2 * nb);
      for (int i = 0; i < nb; ++i) {
        bal[2 * i] = pd[i] + gs[i] * x.w[i] * x.w[i];
        bal[2 * i + 1] = qd[i] - bs[i] * x.w[i] * x.w[i];
        gv[i] = 2 * x.w[i] * (gs[i] * x.lam[2 * i] - bs[i] * x.lam[2 * i + 1]) - x.zl[i] + x.zu[i];
      }
      for (int g = 0; g < ng; ++g) {
        bal[2 * gbus[g]] -= x.w[oP + g];
        bal[2 * gbus[g] + 1] -= x.w[oQ + g];
        if (!fixed[oP + g])
          r[2].push_back(fs * (2 * c2[g] * x.w[oP + g] + c1[g]) - x.lam[2 * gbus[g]] - x.zl[oP + g] + x.zu[oP + g]);
        if (!fixed[oQ + g]) r[2].push_back(-x.lam[2 * gbus[g] + 1] - x.zl[oQ + g] + x.zu[oQ + g]);
      }
      for (int k = 0; k < nl; ++k) {
        const int i = bf[k], j = bt[k];
        const double vi = x.w[i], vj = x.w[j], t = x.th[i] - x.th[j], co = std::cos(t), si = std::sin(t);
        for (int q = 0; q < 4; ++q) {
          const double f = A[q][k] * (q < 2 ? vi * vi : vj * vj) + vi * vj * (C[q][k] * co + S[q][k] * si),
                       n = x.nu[q][k];
          r[3].push_back(f - x.fl[q][k]);
          bal[2 * (q < 2 ? i : j) + (q & 1)] += x.fl[q][k];
          const double dt = vi * vj * (-C[q][k] * si + S[q][k] * co);
          gt_[i] += n * dt;
          gt_[j] -= n * dt;
          gv[i] += n * ((q < 2 ? 2 * A[q][k] * vi : 0) + vj * (C[q][k] * co + S[q][k] * si));
          gv[j] += n * ((q < 2 ? 0 : 2 * A[q][k] * vj) + vi * (C[q][k] * co + S[q][k] * si));
          r[1].push_back(x.lam[2 * (q < 2 ? i : j) + (q & 1)] - n + 2 * wt[k] * x.y[q < 2 ? k : nl + k] * x.fl[q][k]);
        }
        for (int e = 0; e < 2; ++e) {
          const double p = x.fl[2 * e][k], q = x.fl[2 * e + 1][k];
          r[4].push_back(wt[k] * (p * p + q * q) + x.s[e * nl + k] - rate[k]);
          r[6].push_back(x.y[e * nl + k] - x.zs[e * nl + k]);
          r[7].push_back(x.s[e * nl + k] * x.zs[e * nl + k] - mu);
        }
      }
      for (int a = 0; a < nA; ++a) {
        const int i = bf[ak[a]], j = bt[ak[a]];
        r[5].push_back(x.th[i] - x.th[j] - x.w[oA + a]);
        gt_[i] += x.ya[a];
        gt_[j] -= x.ya[a];
        r[6].push_back(-x.ya[a] - x.zl[oA + a] + x.zu[oA + a]);
      }
      for (int i = 0; i < nB; ++i)
        if (!fixed[i]) {
          r[8].push_back((x.w[i] - lo[i]) * x.zl[i] - mu);
          r[8].push_back((hi[i] - x.w[i]) * x.zu[i] - mu);
        }
      gt_[ref] = 0;
      for (int i = 0; i < nb; ++i) {
        r[0].push_back(gt_[i]);
        r[0].push_back(gv[i]);
      }
      r.push_back(bal);
      return r;
    };
    St x0{th, w, s, {fl[0], fl[1], fl[2], fl[3]}, lam, {nu[0], nu[1], nu[2], nu[3]}, y, ya, zl, zu, zs};
    const char* nm[10] = {"d/d(th,v)", "d/df", "d/d(pg,qg)", "F-f",   "thermal",
                          "angle",     "y-z",  "s*zs",       "box*z", "balance"};
    double err[2][10], mag[10];
    auto r0 = residuals(x0);
    for (int pass = 0; pass < 2; ++pass) {
      const double e = pass ? 1e-4 : 1e-3;
      St x = x0;
      for (int i = 0; i < nb; ++i) x.th[i] += e * dth[i];
      for (int i = 0; i < nB; ++i)
        if (!fixed[i]) {
          x.w[i] += e * dw[i];
          x.zl[i] += e * dzl[i];
          x.zu[i] += e * dzu[i];
        }
      for (int i = 0; i < 2 * nl; ++i) {
        x.s[i] += e * ds[i];
        x.zs[i] += e * dzs[i];
        x.y[i] += e * (zs[i] + dzs[i] - y[i]);
      }
      for (int i = 0; i < 2 * nb; ++i) x.lam[i] += e * dlam[i];
      for (int q = 0; q < 4; ++q)
        for (int k = 0; k < nl; ++k) {
          x.fl[q][k] += e * dfl[q][k];
          x.nu[q][k] += e * dnu[q][k];
        }
      for (int a = 0; a < nA; ++a) {
        const int j = oA + a;
        x.ya[a] += e * (-(zl[j] + dzl[j]) + zu[j] + dzu[j] - ya[a]);
      }
      auto r1 = residuals(x);
      for (int b = 0; b < 10; ++b) {
        err[pass][b] = mag[b] = 0;
        for (size_t i = 0; i < r0[b].size(); ++i) {
          err[pass][b] = std::max(err[pass][b], std::fabs(r1[b][i] - (1 - e) * r0[b][i]) / e);
          mag[b] = std::max(mag[b], std::fabs(r0[b][i]));
        }
      }
    }
    std::printf("\n    newton check (error/e must fall 10x when e does):");
    for (int b = 0; b < 10; ++b)
      std::printf("\n      %-11s |r|=%.1e  e=1e-3: %.1e  e=1e-4: %.1e  %s", nm[b], mag[b], err[0][b], err[1][b],
                  err[1][b] <= 0.15 * err[0][b] + 1e-6 * (1 + mag[b]) ? "ok" : "BAD");
  }

  // Diagnostics: largest residual of each kind and the variables blocking the primal step.
  void diagnose() const {
    auto top = [&](const char* t, const vector<double>& v) {
      int b = 0;
      for (int i = 0; i < (int)v.size(); ++i)
        if (std::fabs(v[i]) > std::fabs(v[b])) b = i;
      std::printf("\n    max %s = %.2e at %d", t, v[b], b);
      return b;
    };
    int i = top("balance", cb);
    std::printf(" (bus %d)", bus_id[i / 2]);
    for (int q = 0; q < 4; ++q)
      if (q != 1 && q != 3) {
        const int k = top(q ? "rF to" : "rF from", rF[q]);
        std::printf(
            " line %d-%d F=%.1f,%.1f f=%.1f,%.1f |y|=%.1e rate=%.2f tap=%.3f shift=%.3f dth=%.4f vi=%.4f vj=%.4f",
            bus_id[bf[k]], bus_id[bt[k]], F[q][k], F[q + 1][k], fl[q][k], fl[q + 1][k], ysr[k] * rate[k], rate[k],
            tap[k], shf[k], th[bf[k]] - th[bt[k]], w[bf[k]], w[bt[k]]);
      }
    vector<std::pair<double, int>> bl;
    for (int j = 0; j < nB; ++j)
      if (!fixed[j]) {
        if (dw[j] < 0) bl.push_back({-(w[j] - lo[j]) / dw[j], j});
        if (dw[j] > 0) bl.push_back({(hi[j] - w[j]) / dw[j], j});
      }
    for (int j = 0; j < 2 * nl; ++j)
      if (ds[j] < 0) bl.push_back({-s[j] / ds[j], nB + j});
    std::sort(bl.begin(), bl.end());
    int cnt = 0;
    for (auto& x : bl) cnt += x.first < 1;
    std::printf("\n    %d variables would leave their bounds; tightest:", cnt);
    for (int q = 0; q < 6 && q < (int)bl.size(); ++q) {
      const int j = bl[q].second;
      if (j < nb)
        std::printf(" v@%d(d=%.1e)", bus_id[j], dw[j]);
      else if (j < oA)
        std::printf(" %s@%d(d=%.1e of %.1e)", j < oQ ? "pg" : "qg", bus_id[gbus[j < oQ ? j - oP : j - oQ]], dw[j],
                    hi[j] - lo[j]);
      else if (j < nB)
        std::printf(" ang%d-%d(d=%.1e)", bus_id[bf[ak[j - oA]]], bus_id[bt[ak[j - oA]]], dw[j]);
      else
        std::printf(" th%d-%d(s=%.1e d=%.1e)", bus_id[bf[(j - nB) % nl]], bus_id[bt[(j - nB) % nl]], s[j - nB],
                    ds[j - nB]);
    }
  }

  // The dual residuals g of the buses of thread t miss tol, top being the largest. If rounding errors in the sums over
  // the lines can be the reason, evaluate the sums in extended precision and return what they really are if that is
  // within tol. With multipliers of 1e4 on lines of admittance 1e4 their terms reach 1e8 and one rounding error is
  // 1.5e-8, so in double a point that meets 1e-8 need not look like it. The last digit of a price is as coarse, so some
  // points do miss: there the multiplier of a voltage limit takes up the rest, if its complementarity product stays
  // within tol. Called from inside a parallel region.
  double taken = 0;  // largest complementarity product after that
  [[gnu::noinline, gnu::cold]] double precise_dual(const double* g, int t, double top) {
    // Nearly always the worst bus alone shows that rounding is not the reason: one pass over the lines, no lock.
    int c = 2 * pb[t];
    while (c < 2 * pb[t + 1] - 1 && std::fabs(g[c]) != top) ++c;
    const int i = c / 2, d = c % 2;
    double sum = d ? 2 * w[i] * (std::fabs(gs[i] * lam[2 * i]) + std::fabs(bs[i] * lam[2 * i + 1])) : 0;
    const int *I = bf.data(), *J = bt.data();
    for (int k = 0; k < nl; ++k)
      if ((I[k] == i) | (J[k] == i))
        for (int q = 0; q < 4; ++q) sum += std::fabs(nu[q][k] * G[q][d ? (I[k] == i ? 1 : 2) : 0][k]);
    double b = top;
    if (!(top <= o.tol + o.ulps * 2.2e-16 * sum)) return b;
#pragma omp critical(precise)
    b = precise_dual1(g, t, top);
    return b;
  }
  [[gnu::noinline, gnu::cold]] double precise_dual1(const double* g, int t, double top) {
    vector<double> m(2 * nb, 0.0);  // sum of the absolute terms
    for (int i = 0; i < nb; ++i)
      m[2 * i + 1] = 2 * w[i] * (std::fabs(gs[i] * lam[2 * i]) + std::fabs(bs[i] * lam[2 * i + 1])) + zl[i] + zu[i];
    for (int k = 0; k < nl; ++k)
      for (int q = 0; q < 4; ++q) {
        const double n = std::fabs(nu[q][k]), a = n * std::fabs(G[q][0][k]);
        m[2 * bf[k]] += a;
        m[2 * bt[k]] += a;
        m[2 * bf[k] + 1] += n * std::fabs(G[q][1][k]);
        m[2 * bt[k] + 1] += n * std::fabs(G[q][2][k]);
      }
    const double eps = o.ulps * 2.2e-16;
    for (int i = 2 * pb[t]; i < 2 * pb[t + 1]; ++i)
      if (!(std::fabs(g[i]) <= o.tol + eps * m[i])) return top;
    typedef long double T;
    vector<char> big(nb);  // the buses, of all threads, where rounding matters
    vector<T> r(2 * nb, 0);
    for (int i = 0; i < nb; ++i) {
      big[i] = eps * std::max(m[2 * i], m[2 * i + 1]) > 0.1 * o.tol;
      r[2 * i + 1] = 2 * (T)w[i] * ((T)gs[i] * lam[2 * i] - (T)bs[i] * lam[2 * i + 1]) - zl[i] + zu[i];
    }
    for (int k = 0; k < nl; ++k) {
      const int i = bf[k], j = bt[k];
      if (!big[i] && !big[j]) continue;
      const T vi = w[i], vj = w[j], a = (T)th[i] - th[j], c = vi * vj * cosl(a), s = vi * vj * sinl(a);
      for (int q = 0; q < 4; ++q) {
        const T x = C[q][k] * c + S[q][k] * s, d = S[q][k] * c - C[q][k] * s, n = nu[q][k], v = q < 2 ? vi : vj,
                e = 2 * n * A[q][k] * v;
        r[2 * i] += n * d;
        r[2 * j] -= n * d;
        r[2 * i + 1] += n * x / vi;
        r[2 * j + 1] += n * x / vj;
        r[2 * (q < 2 ? i : j) + 1] += e;
      }
    }
    for (int a = 0; a < nA; ++a) {
      r[2 * bf[ak[a]]] += ya[a];
      r[2 * bt[ak[a]]] -= ya[a];
    }
    double b = 0, b0 = 0, comp = 0;
    vector<std::pair<int, double>> move;
    for (int i = 0; i < nb; ++i) {
      if (!big[i]) {
        if (i >= pb[t] && i < pb[t + 1]) b = std::max(b, std::max(std::fabs(g[2 * i]), std::fabs(g[2 * i + 1])));
        continue;
      }
      if (i != ref) b = std::max(b, (double)fabsl(r[2 * i]));
      const double v = (double)r[2 * i + 1], c = v > 0 ? (w[i] - lo[i]) * (zl[i] + v) : (hi[i] - w[i]) * (zu[i] - v);
      b0 = std::max(b0, std::fabs(v));
      if (std::fabs(v) > 0.5 * o.tol && !fixed[i] && c <= o.tol) {
        move.push_back({i, v});
        comp = std::max(comp, c);
      } else
        b = std::max(b, std::fabs(v));
    }
    if (o.verbose > 1)
      std::printf(
          "    dual residual %.1e: in extended precision %.1e, voltage limits take up %d, then %.1e, complementarity "
          "%.1e\n",
          top, std::max(b, b0), (int)move.size(), b, comp);
    if (!(b <= o.tol)) return top;
    for (auto [i, v] : move) (v > 0 ? zl[i] : zu[i]) += std::fabs(v);
    taken = std::max(taken, comp);
    return b;
  }

  // ------------------------------------------------------------- main loop --
  // Monotone barrier method with filter line search (Waechter & Biegler 2006).
  // Warm start: tries the levels in turn, and gives up if the first steps from all of them are short.
  int build_and_solve(const Case& c, double& t_setup, const vector<const State*>& from = {}, int limit = 0,
                      Analysis* an = nullptr) {
    keep = !o.save.empty() || o.chain;
    int r = 0;
    auto t0 = Clock::now();
    map_case(c);
    if (an && an->ls && an->nb == nb && an->threads == o.threads && an->ea == ea && an->eb == eb) {
      ls = std::move(an->ls);
      analysed = true;
    }
    ls->pool.region(std::max(1, o.threads), [&] {
      build(c);
      t_setup = secs(t0, Clock::now());
      if (from.empty()) {
        r = solve(nullptr, o.max_iter);
        return;
      }
      for (const State* s : from) {
        ered.clear();
        ref_br.clear();
        kept.at.clear();
        nloc = 0;
        std::fill(dloc.begin(), dloc.end(), 0.0);
        R.nrestart = 0;
        const int before = R.iters;
        r = solve(s, std::min(o.max_iter, limit - before));
        R.iters += before;
        if (r == 0) break;
        if (o.verbose > 0)
          std::printf("warm start from mu %.1e left after %d iterations (%d)\n", s->mu, R.iters - before, r);
        if (r != 7) break;  // it looked good but was slow or failed: start from scratch
      }
    });
    return r;
  }
  void hand_over(Analysis& an) {
    an.nb = nb;
    an.threads = o.threads;
    an.ea = std::move(ea);
    an.eb = std::move(eb);
    an.ls = std::move(ls);
  }
  int solve(const State* from, int max_iter) {
    double mu = from ? from->mu : o.mu0;
    if (!from)
      initial_point(mu);
    else if (!warm_point(*from))
      return R.status = 6;
    bool watch = from && o.wtry > 0;
    const int ncomp = [&] {
      int c = 2 * nl;
      for (int i = 0; i < nB; ++i) c += fixed[i] ? 0 : 2;
      return c;
    }();
    vector<std::pair<double, double>> filt;
    vector<double> th1(nb), w1(nB), s1(2 * nl), f1[4], cbt(2 * nb), rFt[4], rht(2 * nl), rat(nA);
    vector<double> cbk, rhk, rak, rFk[4];
    for (int q = 0; q < 4; ++q) {
      f1[q].resize(nl);
      rFt[q].resize(nl);
    }
    vector<double> c_dth(nb, 0.0), c_dw(nB, 0.0), c_dzl(nB, 0.0), c_dzu(nB, 0.0), c_ds(2 * nl, 0.0), c_dzs(2 * nl, 0.0),
        c_dlam(2 * nb, 0.0), c_dfl[4];
    for (int q = 0; q < 4; ++q) c_dfl[q].assign(nl, 0.0);
    int jam = 0, pinned = 0;
    bool shifted = false;
    double ebest = INF;
    double lastdw = 0, th_min = 0, th_max = INF;
    int it = 0, fails = 0, ncent = 0, nraise = 0;
    double tht0 = evaluate(th, w, s, fl, F, G, cb, rF, rh, ra);
    // sum of logs, taken over products of eight factors
    auto phi_of = [&](const vector<double>& wv, const vector<double>& sv) {
      par([&](int t) {
        double b = 0, pr_ = 1;
        int c = 0;
        for (int i = at(nB, t); i < at(nB, t + 1); ++i)
          if (!fixed[i]) {
            pr_ *= (wv[i] - lo[i]) * (hi[i] - wv[i]);
            if (++c == 4) {
              b += std::log(pr_);
              pr_ = 1;
              c = 0;
            }
          }
        int i = at(2 * nl, t);
        const int e = at(2 * nl, t + 1);
        for (; i + 8 <= e; i += 8)
          b += std::log((sv[i] * sv[i + 1]) * (sv[i + 2] * sv[i + 3]) *
                        ((sv[i + 4] * sv[i + 5]) * (sv[i + 6] * sv[i + 7])));
        for (; i < e; ++i) b += std::log(sv[i]);
        acc[t].a[0] = b + std::log(pr_);
      });
      double b = 0;
      for (int t = 0; t < nt; ++t) b += acc[t].a[0];
      return fs * objective(wv) - mu * b;
    };
    for (;; ++it) {
      auto t0 = Clock::now();
      double pr = 0, du = 0, zsum = 0, lsum = 0, csum = 0, cmax = 0, cmin = INF, chk = tht0;
      double* g = res.p;
      par([&](int t) {
        double pr = 0, du = 0, zsum = 0, lsum = 0, csum = 0, cmax = 0, cmin = INF, chk = 0;
        auto up = [](double& a, double x) {
          x = std::fabs(x);
          if (x > a) a = x;
        };
        const double *S_ = s.data(), *Z = zs.data(), *Y = y.data(), *H = rh.data();
#pragma omp simd reduction(max : pr, du, cmax) reduction(min : cmin) reduction(+ : zsum, lsum, csum)
        for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i) {
          pr = std::max(pr, std::fabs(H[i]));
          du = std::max(du, std::fabs(Y[i] - Z[i]));
          const double c = S_[i] * Z[i];
          cmax = std::max(cmax, c);
          cmin = std::min(cmin, c);
          csum += c;
          zsum += Z[i];
          lsum += std::fabs(Y[i]);
        }
        const double *X = w.data(), *A_ = lo.data(), *B_ = hi.data(), *P = zl.data(), *Q = zu.data(), *N = nofix.data();
#pragma omp simd reduction(max : cmax) reduction(min : cmin) reduction(+ : zsum, csum)
        for (int i = at(nB, t); i < at(nB, t + 1); ++i) {  // N is 1, or 0 for a fixed variable
          const double a = N[i] * ((X[i] - A_[i]) * P[i]), b = N[i] * ((B_[i] - X[i]) * Q[i]);
          cmax = std::max(cmax, std::max(a, b));
          cmin = std::min(cmin, N[i] > 0 ? std::min(a, b) : INF);
          csum += a + b;
          zsum += N[i] * (P[i] + Q[i]);
        }
        for (int i = pb[t]; i < pb[t + 1]; ++i) {
          up(pr, cb[2 * i]);
          up(pr, cb[2 * i + 1]);
          lsum += std::fabs(lam[2 * i]) + std::fabs(lam[2 * i + 1]);
          g[2 * i] = 0;
          g[2 * i + 1] = 2 * w[i] * (gs[i] * lam[2 * i] - bs[i] * lam[2 * i + 1]) - zl[i] + zu[i];
        }
        lines(t, [&](int k0, int n, int mode) {
          alignas(64) double u0[BL], u1[BL], u2[BL];
          const int *I = &bf[k0], *J = &bt[k0];
          const double *W = &wt[k0], *L = lam.data(), *y0 = &y[k0], *y1 = &y[nl + k0], *r0 = &rF[0][k0],
                       *r1 = &rF[1][k0], *r2 = &rF[2][k0], *r3 = &rF[3][k0];
          const double *f0 = &fl[0][k0], *f1 = &fl[1][k0], *f2 = &fl[2][k0], *f3 = &fl[3][k0], *n0 = &nu[0][k0],
                       *n1 = &nu[1][k0], *n2 = &nu[2][k0], *n3 = &nu[3][k0];
          const double *g00 = &G[0][0][k0], *g01 = &G[0][1][k0], *g02 = &G[0][2][k0], *g10 = &G[1][0][k0],
                       *g11 = &G[1][1][k0], *g12 = &G[1][2][k0];
          const double *g20 = &G[2][0][k0], *g21 = &G[2][1][k0], *g22 = &G[2][2][k0], *g30 = &G[3][0][k0],
                       *g31 = &G[3][1][k0], *g32 = &G[3][2][k0];
          double p = 0, d = 0, l = 0;
#pragma omp simd reduction(max : p, d) reduction(+ : l)
          for (int q = 0; q < n; ++q) {
            const double a = 2 * W[q], c0 = a * y0[q], c1 = a * y1[q];
            const int i = 2 * I[q], j = 2 * J[q];
            u0[q] = n0[q] * g00[q] + n1[q] * g10[q] + n2[q] * g20[q] + n3[q] * g30[q];
            u1[q] = n0[q] * g01[q] + n1[q] * g11[q] + n2[q] * g21[q] + n3[q] * g31[q];
            u2[q] = n0[q] * g02[q] + n1[q] * g12[q] + n2[q] * g22[q] + n3[q] * g32[q];
            p = std::max(p, std::max(std::max(std::fabs(r0[q]), std::fabs(r1[q])),
                                     std::max(std::fabs(r2[q]), std::fabs(r3[q]))));
            d = std::max(d, std::max(std::fabs(L[i] - n0[q] + c0 * f0[q]), std::fabs(L[i + 1] - n1[q] + c0 * f1[q])));
            d = std::max(d, std::max(std::fabs(L[j] - n2[q] + c1 * f2[q]), std::fabs(L[j + 1] - n3[q] + c1 * f3[q])));
            l += std::fabs(n0[q]) + std::fabs(n1[q]) + std::fabs(n2[q]) + std::fabs(n3[q]);
          }
          pr = std::max(pr, p);
          du = std::max(du, d);
          if (mode < 2) lsum += l;
          for (int q = 0; q < n; ++q) {
            if (wr_i(k0 + q, mode)) {
              g[2 * I[q]] += u0[q];
              g[2 * I[q] + 1] += u1[q];
            }
            if (wr_j(k0 + q, mode)) {
              g[2 * J[q]] -= u0[q];
              g[2 * J[q] + 1] += u2[q];
            }
          }
        });
        for (int q = pg[t]; q < pg[t + 1]; ++q) {
          if (!fixed[oP + q]) up(du, (2 * c2[q] * w[oP + q] + c1[q]) * fs - lam[2 * gbus[q]] - zl[oP + q] + zu[oP + q]);
          if (!fixed[oQ + q]) up(du, -lam[2 * gbus[q] + 1] - zl[oQ + q] + zu[oQ + q]);
        }
        double* a = acc[t].a;
        a[0] = pr;
        a[1] = du;
        a[2] = zsum;
        a[3] = lsum;
        a[4] = cmax;
        a[5] = cmin;
        a[6] = chk;
        a[7] = csum;
      });
      auto up = [&](double& a, double x) {
        x = std::fabs(x);
        if (x > a) a = x;
      };
      for (int t = 0; t < nt; ++t) {
        const double* a = acc[t].a;
        pr = std::max(pr, a[0]);
        du = std::max(du, a[1]);
        zsum += a[2];
        lsum += a[3];
        csum += a[7];
        cmax = std::max(cmax, a[4]);
        cmin = std::min(cmin, a[5]);
      }
      par([&](int t) {
        double m = 0, c = 0, d1 = 0, d2 = 0, d3 = 0;
        angles(t, [&](int a, bool oi, bool oj) {
          if (oi) {
            d1 = std::max(d1, std::fabs(ra[a]));
            d2 = std::max(d2, std::fabs(ya[a] + zl[oA + a] - zu[oA + a]));
            d3 += std::fabs(ya[a]);
            g[2 * bf[ak[a]]] += ya[a];
          }
          if (oj) g[2 * bt[ak[a]]] -= ya[a];
        });
        if (ref >= pb[t] && ref < pb[t + 1]) g[2 * ref] = 0;
        acc[t].a[2] = d1;
        acc[t].a[3] = d2;
        acc[t].a[4] = d3;
#pragma omp simd reduction(max : m) reduction(+ : c)
        for (int i = 2 * pb[t]; i < 2 * pb[t + 1]; ++i) {
          m = std::max(m, std::fabs(g[i]));
          c += g[i];
        }
        acc[t].a[0] = m > o.tol && m <= o.dumax * o.tol ? precise_dual(g, t, m) : m;
        acc[t].a[1] = c;
      });
      for (int t = 0; t < nt; ++t) {
        const double* a = acc[t].a;
        du = std::max(du, std::max(a[0], a[3]));
        chk += a[1];
        pr = std::max(pr, a[2]);
        lsum += a[4];
      }
      const double sd = std::max(100.0, (zsum + lsum) / (ncomp + 2 * nb + 6 * nl + nA)) / 100,
                   sc = std::max(100.0, zsum / ncomp) / 100;
      du /= sd;
      R.pinf = pr;
      R.dinf = du;
      R.comp = cmax / sc;
      R.obj = objective(w);
      if (!std::isfinite(chk + R.obj + zsum + lsum)) {
        R.status = 3;
        R.pinf = R.dinf = R.comp = INF;
        break;
      }
      // the complementarity products add up to the error in the objective
      const double gap = csum / std::max(fs * std::fabs(R.obj), 1e-3);
      const double mumin = std::min(o.tol / o.mufac, 0.1 * o.gaptol * std::max(fs * std::fabs(R.obj), 1e-3) / ncomp);
      if (pr <= o.tol && du <= o.tol && R.comp <= o.tol && gap <= o.gaptol) {
        // accept only if the delivered point (theta, v, pg, qg) itself is feasible, i.e.
        // with the true flows F(x) instead of the flow variables
        balance(F, w, cbt);
        double tr = 0;
        for (int i = 0; i < 2 * nb; ++i) up(tr, cbt[i]);
        for (int k = 0; k < nl; ++k) {
          tr = std::max(tr, std::sqrt(F[0][k] * F[0][k] + F[1][k] * F[1][k]) - rate[k]);
          tr = std::max(tr, std::sqrt(F[2][k] * F[2][k] + F[3][k] * F[3][k]) - rate[k]);
          const double t = th[bf[k]] - th[bt[k]];
          tr = std::max(tr, std::max(t - ahi[k], alo[k] - t));
        }
        if (tr <= o.tol) {
          R.pinf = tr;
          R.status = 0;
          break;
        }
      }
      if (it >= max_iter) {
        R.status = 1;
        break;
      }
      // ---- barrier parameter
      bool newmu = false;
      double settled = 0;
      while (mu > mumin) {
        const double e = std::max(pr, std::max(du, std::max(cmax - mu, mu - cmin) / sc));
        if (e > o.keps * mu) break;
        settled = mu;
        mu = std::max(mumin, std::min(o.kmu * mu, std::pow(mu, o.thmu)));
        newmu = true;
      }
      {
        const double e = std::max(pr, std::max(du, std::max(cmax - mu, mu - cmin) / sc));
        if (newmu || e < o.prog * ebest) {
          ebest = e;
          ncent = 0;
        }  // still converging at this mu
        else if (cmax <= o.keps * mu && pr <= std::max(o.keps * mu, 1e-5))
          ++ncent;
      }
      if (newmu) {
        filt.clear();
        ncent = 0;
      }
      if (keep && newmu && settled <= 1) save_state(settled);
      // stuck at one barrier value: the active set is wrong for this mu. Recentre at a
      // larger mu, where it can still change, and come down again.
      else if (o.stall > 0 && ncent >= o.stall && nraise < o.maxraise && mu < 1e-2) {
        mu = std::min(1e-2, mu * o.raise);
        filt.clear();
        ncent = 0;
        ++nraise;
        ebest = INF;
        for (int i = 0; i < nB; ++i)
          if (!fixed[i]) {
            zl[i] = std::max(zl[i], mu / (o.kraise * (w[i] - lo[i])));
            zu[i] = std::max(zu[i], mu / (o.kraise * (hi[i] - w[i])));
          }
        for (int i = 0; i < 2 * nl; ++i) zs[i] = std::max(zs[i], mu / (o.kraise * s[i]));
        if (o.verbose > 1) std::printf("    raise mu to %.1e\n", mu);
      }
      if (it == 0) {
        th_min = 1e-4 * std::max(1.0, tht0);
        th_max = 1e4 * std::max(1.0, tht0);
      }
      if (o.verbose > 1)
        std::printf("%3d f=%.8e pr=%.2e du=%.2e mu=%.1e c=[%.1e,%.1e]", it, R.obj, pr, du, mu, cmin, cmax);
      R.t_eval += secs(t0, Clock::now());

      const double rtol = 1e-3 * o.tol;
      tol_p = std::max(rtol, o.eta * std::min(1.0, std::max(pr, mu)));
      tol_d = std::max(rtol, o.eta * std::min(o.dcap, std::max(du, mu)));
      tol_s = o.etas * std::sqrt(mu);
      // ---- factorize with inertia correction
      // If the last step needed a global shift, start from a third of it rather than from zero.
      double dwr = shifted && lastdw > 1e-3 ? lastdw / 3 : 0;
      bool ok = false, have_lr = false;
      if (o.lfix && nloc) {
        nloc = 0;
        for (double& d : dloc) {
          d /= 3;
          if (d > 1e-3)
            ++nloc;
          else
            d = 0;
        }
      }
      for (int tr = 0, nl_ = 0; tr < 40; ++tr) {
        auto t1 = Clock::now();
        assemble(dwr);
        auto t2 = Clock::now();
        factor_with_stiff();
        ++R.nfact;
        R.t_eval += secs(t1, t2);
        R.t_factor += secs(t2, Clock::now());
        cur_dw = dwr;
        if (o.verbose > 2)
          std::printf(" [neg+%d odd %d dw %.1e nloc %d]", ls->neg - 2 * nb, (int)ls->odd.size(), dwr, nloc);
        int excess = ls->neg - 2 * nb;
        have_lr = false;
        if (excess > 0 &&
            !stiff.empty()) {  // negative curvature that only the cap on stiff rows has let in does not count
          t2 = Clock::now();
          uncap();
          have_lr = true;
          excess -= ls->lr.neg;
          R.t_factor += secs(t2, Clock::now());
        }
        if (excess <= 0) {
          ok = true;
          break;
        }
        if (mu <= o.lmu && nl_ < o.lfix && localise()) {
          ++nl_;
          continue;
        }
        if (dwr == 0)
          dwr = lastdw == 0 ? o.dw0 : std::max(1e-20, lastdw / 3);
        else
          dwr *= lastdw == 0 ? 100 : 8;
        if (dwr > 1e20) break;
      }
      if (!ok) {
        R.status = 4;
        break;
      }
      if (!have_lr) {
        auto t1 = Clock::now();
        uncap();
        R.t_factor += secs(t1, Clock::now());
      }
      if (dwr > 0) lastdw = dwr;
      shifted = dwr > 0;
      par([&](int t) {
        std::fill(tL.begin() + at(nB, t), tL.begin() + at(nB, t + 1), mu);
        std::fill(tU.begin() + at(nB, t), tU.begin() + at(nB, t + 1), mu);
        std::fill(tS.begin() + at(2 * nl, t), tS.begin() + at(2 * nl, t + 1), mu);
      });
      direction();
      const double tau = std::max(o.tau, 1 - mu), rr = rel_res;
      double ap, ad;
      max_step(tau, ap, ad);
      // Centrality correctors (Gondzio 1996): aim at a longer step, push the complementarity
      // products that would leave [cbeta, 1/cbeta] mu back into that range, and re-solve with
      // the same factors. Kept only if the step does get longer.
      for (int c = 0; c < o.ncor && std::min(ap, ad) < 0.9 && rel_res < 10; ++c) {
        const double p1 = std::min(1.0, ap + o.cdel), d1 = std::min(1.0, ad + o.cdel), bl = o.cbeta * mu,
                     bu = mu / o.cbeta;
        auto shift = [=](double x, double dx, double z, double dz) {
          const double v = (x + p1 * dx) * (z + d1 * dz);
          return v < bl ? std::min(bl - v, bu) : v > bu ? std::max(bu - v, -bu) : 0.0;
        };
        par([&](int t) {
          const double *X = w.data(), *A_ = lo.data(), *B_ = hi.data(), *P = zl.data(), *Q = zu.data(),
                       *N = nofix.data(), *V = dw.data(), *dP = dzl.data(), *dQ = dzu.data();
          double *TL = tL.data(), *TU = tU.data(), *TS = tS.data();
#pragma omp simd
          for (int i = at(nB, t); i < at(nB, t + 1); ++i) {
            TL[i] += N[i] * shift(X[i] - A_[i], V[i], P[i], dP[i]);
            TU[i] += N[i] * shift(B_[i] - X[i], -V[i], Q[i], dQ[i]);
          }
          const double *S_ = s.data(), *D = ds.data(), *Z = zs.data(), *E = dzs.data();
#pragma omp simd
          for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i) TS[i] += shift(S_[i], D[i], Z[i], E[i]);
        });
        auto flip = [&] {
          dth.swap(c_dth);
          dw.swap(c_dw);
          dzl.swap(c_dzl);
          dzu.swap(c_dzu);
          ds.swap(c_ds);
          dzs.swap(c_dzs);
          dlam.swap(c_dlam);
          for (int q = 0; q < 4; ++q) {
            dfl[q].swap(c_dfl[q]);
          }
        };
        flip();
        direction();
        double p2, d2;
        max_step(tau, p2, d2);
        ++R.ncor;
        if (p2 + d2 < ap + ad + 0.1 * o.cdel || p2 < 0.9 * ap) {
          flip();
          break;
        }
        ap = p2;
        ad = d2;
        ++R.ncor_ok;
      }

      if (o.verbose > 2) diagnose();
      if (o.verbose > 3) {
        flow_multipliers();
        check_direction(mu);
      }
      // ---- filter line search
      t0 = Clock::now();
      const double tb0 = R.t_back;
      const double ph0 = phi_of(w, s);
      double dphi = 0;
      for (int q = 0; q < ng; ++q)
        if (!fixed[oP + q]) dphi += fs * (2 * c2[q] * w[oP + q] + c1[q]) * dw[oP + q];
      par([&](int t) {
        double r = 0;
        const double *X = w.data(), *A_ = lo.data(), *B_ = hi.data(), *D = dw.data(), *S_ = s.data(), *E = ds.data();
#pragma omp simd reduction(+ : r)
        // fixed: D = 0
        for (int i = at(nB, t); i < at(nB, t + 1); ++i)
          r += D[i] == 0 ? 0.0 : D[i] * (1 / (X[i] - A_[i]) - 1 / (B_[i] - X[i]));
#pragma omp simd reduction(+ : r)
        for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i) r += E[i] / S_[i];
        this->acc[t].a[0] = r;
      });
      for (int t = 0; t < nt; ++t) dphi -= mu * this->acc[t].a[0];
      auto advance = [&](double a, double r) {  // r < 0: no clipping
        par([&](int t) {
          for (int i = pb[t]; i < pb[t + 1]; ++i) th1[i] = th[i] + a * dth[i];
          {
            const double *X = w.data(), *A_ = lo.data(), *B_ = hi.data(), *N = nofix.data(), *V = dw.data();
            double* Y = w1.data();
#pragma omp simd
            for (int i = at(nB, t); i < at(nB, t + 1); ++i) {
              const double y_ = X[i] + a * V[i],
                           c = std::min(std::max(y_, A_[i] + r * (X[i] - A_[i])), B_[i] - r * (B_[i] - X[i]));
              Y[i] = N[i] > 0 ? (r < 0 ? y_ : c) : X[i];
            }
          }
          const double *S_ = s.data(), *D = ds.data();
          double* S1_ = s1.data();
#pragma omp simd
          for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i) S1_[i] = std::max(S_[i] + a * D[i], r * S_[i]);
          for (int q = 0; q < 4; ++q) {
            const double *x = fl[q].data(), *d = dfl[q].data();
            double* z = f1[q].data();
#pragma omp simd
            for (int k = at(nl, t); k < at(nl, t + 1); ++k) z[k] = x[k] + a * d[k];
          }
        });
        return evaluate(th1, w1, s1, f1, F1, G1, cbt, rFt, rht, rat);
      };
      double t1v = 0;
      auto trial = [&](double a) { return t1v = advance(a, -1e300); };
      // Full step with each blocked variable stopped short of its own bound. The clipped part
      // only shows up in the residual of the one equation that variable belongs to.
      auto trial_clip = [&](double a) { return t1v = advance(a, 1 - o.tauc); };
      const double gth = 1e-5, gph = 1e-8, eta = 1e-8;
      double amin = gth;
      if (dphi < 0) {
        amin = std::min(amin, gph * tht0 / -dphi);
        if (tht0 <= th_min) amin = std::min(amin, std::pow(tht0, 1.1) / std::pow(-dphi, 2.3));
      }
      amin *= 0.05;
      bool acc = false, ftype = false;
      auto accept = [&](double a, double t1v) {
        if (!std::isfinite(t1v) || t1v > th_max) return false;
        const double p1 = phi_of(w1, s1);
        if (!std::isfinite(p1)) return false;
        for (auto& f : filt)
          if (t1v >= f.first && p1 >= f.second) return false;
        const double slack = 10 * 2.2e-16 * std::fabs(ph0);
        ftype = false;
        if (tht0 <= th_min && dphi < 0 && a * std::pow(-dphi, 2.3) > std::pow(tht0, 1.1)) {
          ftype = p1 - ph0 - slack <= eta * a * dphi;
          return ftype;
        }
        return t1v <= (1 - gth) * tht0 || p1 - ph0 - slack <= -gph * tht0;
      };
      // Angles have no bounds of their own: keep the change across every line below dthmax.
      double ath = 1;
      {
        par([&](int t) {
          double m = 0;
#pragma omp simd reduction(max : m)
          for (int k = at(nl, t); k < at(nl, t + 1); ++k) m = std::max(m, std::fabs(dth[bf[k]] - dth[bt[k]]));
          this->acc[t].a[0] = m;
        });
        double m = 0;
        for (int t = 0; t < nt; ++t) m = std::max(m, this->acc[t].a[0]);
        if (m > o.dthmax) ath = o.dthmax / m;
      }
      const double apmax = ap;
      // Long first steps mean that the old point suits the new case; short ones, that it does not.
      if (watch) {
        if (std::min(ap, ad) >= o.wacc)
          watch = false;
        else if (it + 1 >= o.wtry) {
          ++it;
          R.status = 7;
          if (o.verbose > 1) std::printf(" ap=%.1e ad=%.1e\n", ap, ad);
          break;
        }
      }
      double a = std::min(ap, ath);
      int ntr = 0;
      bool clipped = false;
      if (ap < 0.9 * ath) {
        trial_clip(ath);
        if (t1v <= std::max(1 - (1 - o.thclip) * ath, 1 - ap) * tht0 && accept(ath, t1v)) {
          acc = clipped = true;
          a = ath;
        }
      }
      // Watchdog: when the filter has cut several steps in a row to a small fraction of what the
      // bounds allow, forget it and take the whole step.
      bool forced = false;
      if (!acc && o.jam > 0 && jam >= o.jam) {
        trial(a);
        if (std::isfinite(t1v) && t1v <= th_max && std::isfinite(phi_of(w1, s1))) {
          acc = forced = ftype = true;
          filt.clear();
        }
        jam = 0;
      }
      for (; !acc; a *= 0.5, ++ntr) {
        if (a < amin && ntr > 0) break;
        trial(a);
        if (accept(a, t1v)) {
          acc = true;
          break;
        }
        if (ntr == 0 && t1v >= tht0 && o.soc > 0) {  // second-order correction
          cbk = cb;
          rhk = rh;
          rak = ra;
          for (int q = 0; q < 4; ++q) rFk[q] = rF[q];
          auto dth0 = dth;
          auto dw0 = dw;
          auto ds0 = ds;
          auto dl0 = dlam;
          auto dz1 = dzl;
          auto dz2 = dzu;
          auto dz3 = dzs;
          vector<double> df0[4];
          for (int q = 0; q < 4; ++q) df0[q] = dfl[q];
          double asoc = a, told = INF;
          for (int c = 0; c < o.soc && t1v <= 0.99 * told; ++c) {
            for (int i = 0; i < 2 * nb; ++i) cb[i] = asoc * cb[i] + cbt[i];
            for (int i = 0; i < 2 * nl; ++i) rh[i] = asoc * rh[i] + rht[i];
            for (int a_ = 0; a_ < nA; ++a_) ra[a_] = asoc * ra[a_] + rat[a_];
            for (int q = 0; q < 4; ++q)
              for (int k = 0; k < nl; ++k) rF[q][k] = asoc * rF[q][k] + rFt[q][k];
            direction();
            double ad2;
            max_step(tau, asoc, ad2);
            told = t1v;
            trial(asoc);
            if (accept(a, t1v)) {
              acc = true;
              a = asoc;
              ad = ad2;
              break;
            }
          }
          cb = cbk;
          rh = rhk;
          ra = rak;
          for (int q = 0; q < 4; ++q) rF[q] = rFk[q];
          if (acc) break;
          dth = dth0;
          dw = dw0;
          ds = ds0;
          dlam = dl0;
          dzl = dz1;
          dzu = dz2;
          dzs = dz3;
          for (int q = 0; q < 4; ++q) dfl[q] = df0[q];
        }
      }
      if (o.verbose > 1)
        std::printf(" dw=%.1e rr=%.0e nst=%d ap=%.1e ad=%.1e a=%.1e ls=%d%s\n", dwr, rr, (int)stiff.size(), apmax, ad,
                    a, ntr,
                    clipped  ? "c"
                    : forced ? "w"
                    : acc    ? (ftype ? "f" : "h")
                             : "FAIL");
      jam = acc && !clipped && ntr >= 4 ? jam + 1 : 0;
      if (!acc) {
        // no restoration phase: move on a few times with a fresh filter
        if (++fails > o.maxfail) {
          R.status = 5;
          break;
        }
        filt.clear();
        a = apmax * 0.5;
        trial(a);
      } else if (!ftype)
        filt.push_back({(1 - gth) * tht0, ph0 - gph * tht0});

      // ---- update: lambda, nu, y, ya move with the primal step, z with the dual step
      flow_multipliers();
      par([&](int t) {
        for (int i = 2 * pb[t]; i < 2 * pb[t + 1]; ++i) lam[i] += a * dlam[i];
        const double *Z = zs.data(), *E = dzs.data();
        double* Y = y.data();
#pragma omp simd
        for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i) Y[i] += a * (Z[i] + E[i] - Y[i]);
        for (int q = 0; q < 4; ++q) {
          double* x = nu[q].data();
          const double* d = dnu[q].data();
#pragma omp simd
          for (int k = at(nl, t); k < at(nl, t + 1); ++k) x[k] += a * d[k];
        }
      });
      if (nA > 0)
        par([&](int t) {
          for (int q = at(nA, t); q < at(nA, t + 1); ++q) {
            const int j = oA + q;
            ya[q] += a * (-(zl[j] + dzl[j]) + zu[j] + dzu[j] - ya[q]);
          }
        });
      // the last trial point becomes the iterate, with its flows and residuals
      th.swap(th1);
      w.swap(w1);
      s.swap(s1);
      cb.swap(cbt);
      rh.swap(rht);
      ra.swap(rat);
      for (int q = 0; q < 4; ++q) {
        fl[q].swap(f1[q]);
        F[q].swap(F1[q]);
        rF[q].swap(rFt[q]);
        for (int d = 0; d < 3; ++d) G[q][d].swap(G1[q][d]);
      }
      tht0 = t1v;
      const double ks = mu <= o.kapmu ? o.kapf : o.kappa;
      if (clipped) {  // same treatment for the bound multipliers
        const double r = 1 - o.tauc;
        par([&](int t) {
          for (int i = at(nB, t); i < at(nB, t + 1); ++i)
            if (!fixed[i]) {
              dzl[i] = std::max(dzl[i], -(1 - r) * zl[i]);
              dzu[i] = std::max(dzu[i], -(1 - r) * zu[i]);
            }
          for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i) dzs[i] = std::max(dzs[i], -(1 - r) * zs[i]);
        });
        ad = a;
      }
      par([&](int t) {
        const double *X = w.data(), *A_ = lo.data(), *B_ = hi.data(), *N = nofix.data(), *dP = dzl.data(),
                     *dQ = dzu.data();
        double *P = zl.data(), *Q = zu.data();
#pragma omp simd
        for (int i = at(nB, t); i < at(nB, t + 1); ++i) {
          const double x = mu / (X[i] - A_[i]), z = mu / (B_[i] - X[i]);
          P[i] = N[i] > 0 ? std::min(std::max(P[i] + ad * dP[i], x / ks), ks * x) : P[i];
          Q[i] = N[i] > 0 ? std::min(std::max(Q[i] + ad * dQ[i], z / ks), ks * z) : Q[i];
        }
        const double *S_ = s.data(), *E = dzs.data();
        double* Z = zs.data();
#pragma omp simd
        for (int i = at(2 * nl, t); i < at(2 * nl, t + 1); ++i)
          Z[i] = std::min(std::max(Z[i] + ad * E[i], mu / (ks * S_[i])), ks * mu / S_[i]);
      });
      // Pinned: a few variables sit on their bounds far from feasibility and block every step.
      // Keep the grid state, move them back inside, and rebuild the multipliers at a larger mu.
      pinned = !clipped && apmax < o.pin && a < o.pin ? pinned + 1 : 0;
      if (pinned >= o.npin && R.nrestart < o.maxrestart) {
        pinned = 0;
        fails = 0;
        jam = 0;
        ++R.nrestart;
        mu = std::min(std::max(mu, o.mu0), mu * o.pinmu);
        for (int i = 0; i < nB; ++i)
          if (!fixed[i]) {
            const double m = o.push * (hi[i] - lo[i]);
            w[i] = std::min(std::max(w[i], lo[i] + m), hi[i] - m);
            zl[i] = mu / (w[i] - lo[i]);
            zu[i] = mu / (hi[i] - w[i]);
          }
        for (int k = 0; k < nl; ++k)
          for (int e = 0; e < 2; ++e) {
            const int i = k + e * nl;
            s[i] = std::max(s[i], o.push * rate[k]);
            y[i] = zs[i] = mu / s[i];
          }
        std::fill(lam.begin(), lam.end(), 0.0);
        for (int q = 0; q < 4; ++q) std::fill(nu[q].begin(), nu[q].end(), 0.0);
        std::fill(ya.begin(), ya.end(), 0.0);
        filt.clear();
        tht0 = evaluate(th, w, s, fl, F, G, cb, rF, rh, ra);
        th_max = std::max(th_max, 1e4 * tht0);
        if (o.verbose > 1) std::printf("restart %d: mu=%.1e theta=%.2e\n", R.nrestart, mu, tht0);
      }
      R.t_eval += secs(t0, Clock::now()) - (R.t_back - tb0);
    }
    if (o.verbose > 1) std::printf("\n");
    if (o.verbose > 0) std::printf("correctors %d, kept %d, restarts %d\n", R.ncor, R.ncor_ok, R.nrestart);
    R.iters = it;
    return R.status;
  }

  void write_solution(const char* fn) const {
    FILE* f = std::fopen(fn, "w");
    if (!f) return;
    std::fprintf(f, "objective %.12e\n", R.obj);
    for (int i = 0; i < nb; ++i) std::fprintf(f, "bus %d %.15g %.15g\n", bus_id[i], th[i], w[i]);
    for (int g = 0; g < ng; ++g) std::fprintf(f, "gen %d %.15g %.15g\n", gen_id[g], w[oP + g], w[oQ + g]);
    std::fclose(f);
  }
};

int main(int argc, char** argv) {
  // One heap that grows in large steps and is never given back: the kernel can then use huge
  // pages, and the first touch of the work arrays costs far fewer page faults.
  mallopt(M_ARENA_MAX, 1);
  mallopt(M_MMAP_THRESHOLD, 32 << 20);
  mallopt(M_TOP_PAD, 64 << 20);
  mallopt(M_TRIM_THRESHOLD, 1 << 30);

  Opt o;
  vector<std::string> files;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto eq = a.find('=');
    if (a.rfind("--", 0) == 0 && eq != std::string::npos) {
      const std::string k = a.substr(2, eq - 2), v = a.substr(eq + 1);
      const double d = std::atof(v.c_str());
      if (k == "threads")
        o.threads = (int)d;
      else if (k == "verbose")
        o.verbose = (int)d;
      else if (k == "max_iter")
        o.max_iter = (int)d;
      else if (k == "tol")
        o.tol = d;
      else if (k == "gaptol")
        o.gaptol = d;
      else if (k == "mu0")
        o.mu0 = d;
      else if (k == "sol")
        o.sol = v;
      else if (k == "save")
        o.save = v;
      else if (k == "start")
        o.start = v;
      else if (k == "chain")
        o.chain = (int)d;
      else {
        std::fprintf(stderr, "unknown option %s\n", k.c_str());
        return 2;
      }
    } else
      files.push_back(a);
  }
  std::printf("%-28s %6s %3s %4s %4s %15s %8s %8s %8s | %8s %8s %8s %8s %8s\n", "case", "buses", "st", "it", "fac",
              "objective", "pinf", "dinf", "comp", "total_s", "setup", "eval", "factor", "backsol");
  States prev;
  bool have = false;
  Analysis an;
  if (!o.start.empty() && !(have = prev.read(o.start.c_str()))) {
    std::fprintf(stderr, "cannot read state %s\n", o.start.c_str());
    return 2;
  }
  for (auto& f : files) {
    bool warm = have;
    Case c;
    if (!read_case(f.c_str(), c)) {
      std::fprintf(stderr, "cannot read %s\n", f.c_str());
      continue;
    }
    if (!quadratic_costs(c)) {
      std::fprintf(stderr, "%s: only quadratic generation costs are supported\n", f.c_str());
      continue;
    }
    auto t0 = Clock::now();
    auto P = std::make_unique<Acopf>(o);
    double t_setup = 0;
    int cold = 0;  // iterations if solved from scratch
    vector<const State*> from;
    if (have) {
      from.push_back(&prev.near(o.wmu));
      if (o.wmu2 > 0 && prev.near(o.wmu2).mu > from[0]->mu) from.push_back(&prev.near(o.wmu2));
    }
    P->build_and_solve(c, t_setup, from, std::max(10, prev.cold), &an);
    if (have && P->R.status) {  // warm start failed: solve from scratch, and count both
      warm = false;
      const Result a = P->R;
      const double ts = t_setup;
      if (o.verbose > 0) std::printf("warm start given up after %d iterations\n", a.iters);
      P->hand_over(an);
      P = std::make_unique<Acopf>(o);
      P->build_and_solve(c, t_setup, {}, 0, &an);
      Result& b = P->R;
      cold = b.iters;
      b.iters += a.iters;
      b.nfact += a.nfact;
      b.t_eval += a.t_eval;
      b.t_factor += a.t_factor;
      b.t_back += a.t_back;
      t_setup += ts;
    }
    Acopf& p = *P;
    auto t2 = Clock::now();
    std::string nm = f.substr(f.find_last_of('/') + 1);
    if (nm.rfind("pglib_opf_case", 0) == 0) nm = nm.substr(14);
    nm = nm.substr(0, nm.size() - 2);
    if (p.taken > 0 && p.R.status == 0) p.R.comp = std::max(p.R.comp, p.taken);
    const Result& r = p.R;
    std::printf("%-28s %6d %3d %4d %4d %15.8e %8.1e %8.1e %8.1e | %8.4f %8.4f %8.4f %8.4f %8.4f %5d\n", nm.c_str(),
                p.nb, r.status, r.iters, r.nfact, r.obj, r.pinf, r.dinf, r.comp, secs(t0, t2), t_setup, r.t_eval,
                r.t_factor, r.t_back, p.n_solve);
    if (o.verbose > 0)
      std::printf("  ntiles(L)=%ld flops=%.3g maxfront=%d supernodes=%d\n", (long)p.ls->ltiles, (double)p.ls->flops,
                  p.ls->maxfront, p.ls->ns);
    std::fflush(stdout);
    if (!o.sol.empty()) p.write_solution(o.sol.c_str());
    if (p.R.status == 0 && (!o.save.empty() || o.chain)) {
      States& now = p.kept;
      now.cold = warm ? prev.cold : cold ? cold : p.R.iters;
      if (warm) {  // a warm start skips the first levels: keep the earlier ones
        const double top = now.at.empty() ? 0 : now.at[0].mu;
        vector<State> a;
        for (State& s : prev.at)
          if (s.mu > top) a.push_back(s);
        now.at.insert(now.at.begin(), a.begin(), a.end());
      }
      if (!o.save.empty() && (now.at.empty() || !now.write(o.save.c_str())))
        std::fprintf(stderr, "cannot write %s\n", o.save.c_str());
      if (o.chain) {
        prev = std::move(now);
        have = true;
      }
    }
    if (o.chain) p.hand_over(an);
  }
}
