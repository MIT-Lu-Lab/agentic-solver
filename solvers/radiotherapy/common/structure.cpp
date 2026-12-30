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

/* The structure of a planning problem, found in its matrices and vectors alone,

     minimize 1/2 x'Qx + q'x + c0   subject to   G x <= h,   l <= x <= u,

   and the slack-free form the solver works on,

     minimize_{lb <= u <= ub}  1/2 u'Hu + c'u + sum_i f_i(r_i) + groups,      r = Gd (A u) + Gu u,

   with what the way back needs (verify.py).  Every step is exact; a variable that fits no rule stays a variable of u.

   1. Dominated columns.  A column without quadratic term whose cost is >= 0 and whose entries in G are all >= 0 is fixed at its
      lower bound (cost <= 0 and entries <= 0: at its upper bound); rows left without a free column are dropped.  Repeated until
      nothing changes.
   2. Penalty slacks.  A column j with no off-diagonal entry in Q, cost q_j >= 0 and Q_jj >= 0 (not both zero), a finite lower
      bound and only negative entries in G is a slack: each of its rows reads  g_i'x - c_i s_j <= h_i, so
      s_j = max(l_j, max_i (g_i'x - h_i) / c_i)  and its cost  q_j s + Q_jj s^2 / 2  becomes a function of the rows:
        one row      a hinge  a (r - t)_+ + b (r - t)_+^2   (and r <= h + c u_j when u_j is finite)
        two rows     two hinges, one per row, when the bounds of the variables prove that the two rows cannot both exceed their
                     thresholds:  sup_box (g_1/c_1 + g_2/c_2)'x <= h_1/c_1 + h_2/c_2 + 2 l_j  (an absolute value: g_2 = -g_1; a
                     speed limit: the sum is -2 v t)
        otherwise    the slack stays in u (model() turns it into a max-type group when it can)
   3. Budget variables.  A column without cost or quadratic term in exactly two rows,  e_i'x - c_i b_j <= h_i  and a row
      sum_j v_j b_j <= L  that holds only such columns, is eliminated into the group  sum_j (v_j / c_j)(r_j - t)_+ <= L',
      r_j <= cap  (t and cap common to the group).
   4. Levels.  Two columns t, b without cost or quadratic term, bounded by the same expressions,  e_i'x - h_i <= c_i t  and
      c_i b <= e_i'x - h_i,  and a row  c (t - b) + g'x - s <= h  with a slack s of linear cost q in no other row, are eliminated: t is
      the largest and b the smallest of  x_i = (e_i'x - h_i) / c_i,  and the group is  q (c (max_i x_i - min_i x_i) + g'x - h)_+.
      Bounds  t >= x_0  and  b <= x_0  are one more x_i, a constant.
   5. Rows that share one affine expression of the remaining variables (up to a factor) share one row of A; the solver then holds
      one function per expression.  The dense block of Q on the remaining variables is H as it is: the dose matrix and its weights
      are not separated out of it.

   This file is compiled without fused multiply-adds, so that its results depend on the data alone. */
#include "structure.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace radopt {
namespace {
const double INF = std::numeric_limits<double>::infinity();
const double RTOL = 1e-9;                       /* two numbers of the model are the same */
const i64 LONG = 32;                            /* rows that one row of A serves at most */
const i64 LARGE = 20000;                        /* loops from this length on run in parallel */

bool close(double a, double b) { return std::fabs(a - b) <= RTOL * (1.0 + std::max(std::fabs(a), std::fabs(b))); }
bool finite(double a) { return std::fabs(a) < INF; }
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

/* the positions of the mask */
Ints where(const Mask& a) {
    Ints out;
    for (i64 i = 0; i < (i64)a.size(); ++i) if (a[i]) out.push_back(i);
    return out;
}

template <class T> void parallel_sort(std::vector<T>& a) {
    const i64 n = (i64)a.size();
#ifdef _OPENMP
    const int k = n < LARGE ? 1 : omp_get_max_threads();
#else
    const int k = 1;
#endif
    if (k == 1) { std::sort(a.begin(), a.end()); return; }
    std::vector<T> b(n);
    auto cut = [&](i64 t) { return n * std::min<i64>(t, k) / k; };
#pragma omp parallel for schedule(static, 1)
    for (int t = 0; t < k; ++t) std::sort(a.begin() + cut(t), a.begin() + cut(t + 1));
    for (i64 w = 1; w < k; w *= 2) {
#pragma omp parallel for schedule(static, 1)
        for (i64 t = 0; t < k; t += 2 * w)
            std::merge(a.begin() + cut(t), a.begin() + cut(t + w), a.begin() + cut(t + w), a.begin() + cut(t + 2 * w), b.begin() + cut(t));
        a.swap(b);
    }
}

/* the transpose, rows increasing within a column */
void transpose(const Csr& A, Csr& B) {
    B.m = A.n; B.n = A.m;
    B.p.assign(A.n + 1, 0); B.i.resize(A.i.size()); B.v.resize(A.v.size());
    for (i32 j : A.i) B.p[j + 1]++;
    for (i64 j = 0; j < A.n; ++j) B.p[j + 1] += B.p[j];
    Ints at(B.p.begin(), B.p.end() - 1);
    for (i64 i = 0; i < A.m; ++i)
        for (i64 k = A.p[i]; k < A.p[i + 1]; ++k) { i64 e = at[A.i[k]]++; B.i[e] = (i32)i; B.v[e] = A.v[k]; }
}
}  // namespace

Structure::Structure(Matrices* matrices) : M(*matrices), m(M.m), n(M.n), qd(n), tied(n), rest(m), cpos(n, -1) {
    M.coupled(tied.data());
    for (i64 j = 0; j < n; ++j) if (!tied[j]) { cpos[j] = (i32)free_col.size(); free_col.push_back(j); }
    M.loose(cpos.data(), (i64)free_col.size(), C, rest.data());
    transpose(C, Ct);
}

char Structure::array(const std::string& name, const void** address, i64* length) const {
    auto e = out_.find(name);
    if (e == out_.end()) return 0;
    *address = e->second.p; *length = e->second.n;
    return e->second.type;
}

/* ---- the structured form ---- */
void Structure::recover(const double* q, const double* h, const double* l, const double* u, double c) {
    q_ = q; h_ = h; l_ = l; u_ = u;
    M.diagonal(qd.data());
    dominated();
    candidates();
    levels();
    certificates();
    demote();
    ucols.clear(); pos_u.assign(n, -1); amap.assign(n, -1);
    for (i64 j = 0; j < n; ++j) if (never[j] || aux[j]) { pos_u[j] = (i32)ucols.size(); ucols.push_back(j); }
    for (i64 j = 0; j < n; ++j) if (never[j]) amap[j] = pos_u[j];
    lone_rows();
    rows();
    budgets();
    spans();
    repeat_long();

    fixed_at = where(fixed); elim_at = where(elim);
    xfix_at.clear(); c_u.clear(); kind.assign(n, 0); row_el_out.assign(m, -1);
    double c_fixed = 0.0, c_elim = 0.0;
    for (i64 j : fixed_at) { xfix_at.push_back(xfix[j]); c_fixed += q[j] * xfix[j]; }
    for (i64 j : elim_at) c_elim += q[j] * l_eff[j] + 0.5 * qd[j] * l_eff[j] * l_eff[j];
    for (i64 j : ucols) c_u.push_back(q[j]);
    i64 slacks = 0, slacks2 = 0, budget = 0, kept = 0, primary = 0, dropped = 0, nlone = 0;
    for (i64 j = 0; j < n; ++j) {
        const bool s = slack[j] && elim[j], b = budv[j] && elim[j];
        slacks += s; slacks2 += s && nneg[j] == 2; budget += b; kept += aux[j]; primary += never[j];
        kind[j] = fixed[j] ? 3 : s ? 1 : elim[j] ? 2 : level[j] ? 4 : 0;
    }
    for (i64 i = 0; i < m; ++i) {
        dropped += !alive[i] && !lone[i]; nlone += lone[i];
        if ((plain_reg[i] || lone[i]) && row_el[i] >= 0) row_el_out[i] = row_el[i];
    }
    numbers = {c + c_fixed + c_elim};
    i64 nnz = 0;
    for (i64 k : rep_nz) nnz += k;
    stats = {(i64)fixed_at.size(), dropped, nlone, slacks, slacks2, budget, (i64)g_row.size(), sizes[2], sizes[3], kept, primary, (i64)ucols.size(),
             (i64)rep.size(), (i64)par.lo.size() - sizes[0], sizes[0], nnz, (i64)span.size()};
    show("ucols", ucols); show("fixed", fixed_at); show("xfix", xfix_at); show("h_eff", h_eff);
    show("srow", srow); show("side", side); show("row_el", row_el_out); show("row_co", row_co); show("kind", kind);
    show("lo", par.lo); show("hi", par.hi); show("t_up", par.t_up); show("a_up", par.a_up); show("b_up", par.b_up);
    show("t_lo", par.t_lo); show("a_lo", par.a_lo); show("b_lo", par.b_lo);
    show("gd_col", gd_col); show("gd_val", gd_val); show("Gu_p", Gu.p); show("Gu_i", Gu.i); show("Gu_v", Gu.v);
    show("a_row", a_row); show("a_ptr", a_ptr); show("a_sign", a_sign); show("a_map", amap); show("c", c_u);
    show("g_ptr", g_ptr); show("g_off", g_off); show("g_row", g_row); show("g_cols", g_cols); show("g_t", g_t); show("g_cap", g_cap);
    show("g_L", g_L); show("g_coef", g_coef); show("g_vol", g_vol);
    show("lv_ptr", lv_ptr); show("lv_up", lv_up); show("lv_dn", lv_dn); show("lv_co", lv_co); show("lv_hi", lv_hi); show("lv_lo", lv_lo);
    show("lv_row", lv_row); show("lv_c", lv_c); show("sp_ptr", sp_ptr); show("sp_first", sp_first); show("sp_s", sp_s); show("sp_b", sp_b); show("sp_c", sp_c);
    show("sp_least", sp_least); show("sp_most", sp_most);
    show("numbers", numbers); show("stats", stats);
}

void Structure::dominated() {
    alive.assign(m, 1); fixed.assign(n, 0); xfix.assign(n, 0.0); npos.assign(n, 0); nneg.assign(n, 0);
    for (size_t k = 0; k < C.i.size(); ++k) { const i64 j = free_col[C.i[k]]; npos[j] += C.v[k] > 0.0; nneg[j] += C.v[k] < 0.0; }
    for (int round = 0; round <= 20; ++round) {
        bool more = false;
        for (i64 j : free_col) {
            if (fixed[j] || qd[j] != 0.0) continue;
            if (q_[j] >= 0.0 && nneg[j] == 0 && finite(l_[j])) xfix[j] = l_[j];
            else if (q_[j] <= 0.0 && npos[j] == 0 && finite(u_[j])) xfix[j] = u_[j];
            else continue;
            fixed[j] = more = true;
        }
        if (!more) break;
        for (i64 i = 0; i < m; ++i) {
            bool on = rest[i];
            if (!alive[i]) continue;
            for (i64 k = C.p[i]; k < C.p[i + 1] && !on; ++k) on = C.v[k] != 0.0 && !fixed[free_col[C.i[k]]];
            if (on) continue;
            alive[i] = 0;
            for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) { const i64 j = free_col[C.i[k]]; npos[j] -= C.v[k] > 0.0; nneg[j] -= C.v[k] < 0.0; }
        }
    }
    h_eff.assign(h_, h_ + m);
    for (i64 i = 0; i < m; ++i) {
        double y = 0.0;
        for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) y += C.v[k] * xfix[free_col[C.i[k]]];
        h_eff[i] -= y;
        require(alive[i] || !(h_eff[i] < -1e-9 * (1.0 + std::fabs(h_[i]))), "a row without free columns is violated");
    }
}

void Structure::candidates() {
    slack.assign(n, 0); budv.assign(n, 0); never.assign(n, 0); cand.clear();
    for (i64 j = 0; j < n; ++j) {
        if (fixed[j]) continue;
        if (!tied[j] && finite(l_[j])) {
            /* the cost of a slack must be nondecreasing from its lower bound on (q_j + Q_jj l_j >= 0): only then is the smallest
               feasible value optimal */
            slack[j] = q_[j] >= 0.0 && qd[j] >= 0.0 && (q_[j] > 0.0 || qd[j] > 0.0) && npos[j] == 0 && nneg[j] >= 1 && q_[j] + qd[j] * l_[j] >= 0.0;
            budv[j] = qd[j] == 0.0 && q_[j] == 0.0 && npos[j] == 1 && nneg[j] == 1;
        }
        never[j] = !(slack[j] || budv[j]);          /* the primary variables: they define the expressions */
        if (!never[j]) cand.push_back(j);
    }
}

/* the pairs of levels, and the expressions of the rows without them */
void Structure::levels() {
    span.clear(); level.assign(n, 0); in_span.assign(m, 0);
    auto free_of_cost = [&](i64 j) { return never[j] && q_[j] == 0.0 && qd[j] == 0.0; };
    auto top = [&](i64 j) { return free_of_cost(j) && npos[j] == 1 && nneg[j] >= 1 && !finite(u_[j]); };
    auto bottom = [&](i64 j) { return free_of_cost(j) && nneg[j] == 1 && npos[j] >= 1 && !finite(l_[j]); };
    /* the rows of column j other than row i; false if one of them holds a candidate */
    auto members = [&](i64 j, i64 i, Ints& rows) {
        for (i64 k = Ct.p[cpos[j]]; k < Ct.p[cpos[j] + 1]; ++k) {
            const i64 r = Ct.i[k];
            if (r == i || !alive[r] || Ct.v[k] == 0.0) continue;
            for (i64 e = C.p[r]; e < C.p[r + 1]; ++e) if (C.v[e] != 0.0 && (slack[free_col[C.i[e]]] || budv[free_col[C.i[e]]])) return false;
            rows.push_back(r);
        }
        return true;
    };
    for (i64 j : free_col) if (top(j)) {
        i64 i = -1, el = -1, nel = 0, ndn = 0;
        Span g; g.hi = j; g.lo = -1;
        for (i64 k = Ct.p[cpos[j]]; k < Ct.p[cpos[j] + 1]; ++k) if (alive[Ct.i[k]] && Ct.v[k] > 0.0) { i = Ct.i[k]; g.c = Ct.v[k]; }
        for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) {
            const i64 e = free_col[C.i[k]];
            if (C.v[k] == 0.0) continue;
            if (slack[e] || budv[e]) { ++nel; el = e; }
            else if (C.v[k] < 0.0 && bottom(e) && close(-C.v[k], g.c)) { ++ndn; g.lo = e; }
        }
        if (nel != 1 || ndn != 1 || !slack[el] || nneg[el] != 1 || qd[el] != 0.0 || finite(u_[el])) continue;
        /* bounds of the two levels are a member that does not move */
        if (finite(l_[j]) != finite(u_[g.lo]) || (finite(l_[j]) && !close(l_[j], u_[g.lo]))) continue;
        g.row = i;
        if (members(j, i, g.up) && members(g.lo, i, g.dn) && g.up.size() == g.dn.size()) span.push_back(g);
    }
    for (const Span& g : span) { level[g.hi] = level[g.lo] = 1; never[g.hi] = never[g.lo] = 0; }
    expressions();
    std::vector<Span> good;
    for (size_t k = 0; k < span.size(); ++k) {
        if (paired(k)) { good.push_back(span[k]); continue; }
        for (i64 j : {span[k].hi, span[k].lo}) { level[j] = 0; never[j] = 1; }
    }
    const bool all = good.size() == span.size();
    span.swap(good);
    if (!all) expressions();
    for (const Span& g : span) { in_span[g.row] = 1; for (const Ints* a : {&g.up, &g.dn}) for (i64 i : *a) in_span[i] = 1; }
}

/* whether the rows of the two levels of a span bound the same expressions; puts them in the same order */
bool Structure::paired(size_t k) {
    Span& g = span[k];
    struct End { i64 e; double a, b, c; i64 row; bool operator<(const End& o) const { return e != o.e ? e < o.e : a != o.a ? a < o.a : b != o.b ? b < o.b : row < o.row; } };
    auto levels_of = [&](i64 i, double& c) {
        i64 k = 0;
        for (i64 e = C.p[i]; e < C.p[i + 1]; ++e) if (C.v[e] != 0.0 && level[free_col[C.i[e]]]) { ++k; c = std::fabs(C.v[e]); }
        return k;
    };
    /* member = a * expression - b */
    auto ends = [&](const Ints& rows, double sgn, std::vector<End>& out) {
        for (i64 i : rows) {
            double c = 0.0;
            if (levels_of(i, c) != 1) return false;
            out.push_back({eid[i], sgn * gam[i] / c, sgn * h_eff[i] / c, c, i});
        }
        std::sort(out.begin(), out.end());
        return true;
    };
    std::vector<End> up, dn;
    double c = 0.0;
    if (eid[g.row] < 0 || levels_of(g.row, c) != 2 || !ends(g.up, 1.0, up) || !ends(g.dn, -1.0, dn)) return false;
    g.co.clear();
    for (size_t i = 0; i < up.size(); ++i) {
        if (up[i].e < 0 || up[i].e != dn[i].e || !close(up[i].a, dn[i].a) || !close(up[i].b, dn[i].b) || !close(up[i].c, dn[i].c)) return false;
        g.up[i] = up[i].row; g.dn[i] = dn[i].row; g.co.push_back(up[i].c);
    }
    return true;
}

/* Rows that are multiples of one another on the primary columns: the id of the expression of every row (-1: an empty row) and the
   factor gam with row = gam * expression; gam = +-1 for the first row of an expression.  The rows are told apart by their number of
   entries and their products with two random vectors. */
void Structure::expressions() {
    if (!eid.empty() && never == never0 && alive == alive0) return;      /* another call with the same rows and columns */
    struct Key { double v; i64 nz, row; bool operator<(const Key& o) const { return nz != o.nz ? nz < o.nz : v != o.v ? v < o.v : row < o.row; } };
    Vec w1(n, 0.0), w2(n, 0.0), p1(m), p2(m), big(m);
    std::mt19937 gen(11);
    auto random = [&] { const uint32_t a = gen() >> 5, b = gen() >> 6; return (a * 67108864.0 + b) / 9007199254740992.0; };
    for (i64 j = 0; j < n; ++j) if (never[j]) w1[j] = random() + 0.5;
    for (i64 j = 0; j < n; ++j) if (never[j]) w2[j] = random() - 0.5;
    nz.resize(m);
    M.keys(never.data(), alive.data(), w1.data(), w2.data(), nz.data(), big.data(), p1.data(), p2.data());
    gam.assign(m, 1.0); eid.assign(m, -1); rep.clear(); rep_nz.clear(); rep_sign.clear();
    std::vector<Key> o;
    o.reserve(m);
    for (i64 i = 0; i < m; ++i) if (nz[i]) {
        gam[i] = (p1[i] >= 0.0 ? 1.0 : -1.0) * (big[i] > 0.0 ? big[i] : 1.0);
        p2[i] /= gam[i];
        o.push_back({p1[i] / gam[i], nz[i], i});
    }
    parallel_sort(o);
    double g0 = 1.0;
    for (size_t k = 0; k < o.size(); ++k) {
        const i64 i = o[k].row;
        if (!k || o[k].nz != o[k - 1].nz || !close(o[k].v, o[k - 1].v) || !close(p2[i], p2[o[k - 1].row])) {
            /* the expression keeps the scale of the first row that holds it (the units the model wrote it in), not a norm: the
               factors of the other rows are relative to it */
            g0 = std::fabs(gam[i]);
            rep.push_back(i); rep_nz.push_back(o[k].nz); rep_sign.push_back(gam[i] > 0.0 ? 1.0 : -1.0);
        }
        eid[i] = (i64)rep.size() - 1;
        gam[i] /= g0;
    }
    never0 = never; alive0 = alive;
}

/* the slacks in two rows whose two hinges never act together */
void Structure::certificates() {
    cert.assign(n, 0);
    Ints js, k1, k2; Vec c1, c2;
    for (i64 j : cand) {
        if (!slack[j] || nneg[j] != 2) continue;
        i64 k[2] = {0, 0}; double c[2] = {1.0, 1.0}; int e = 0;
        for (i64 a = Ct.p[cpos[j]]; a < Ct.p[cpos[j] + 1]; ++a) if (alive[Ct.i[a]] && Ct.v[a] != 0.0 && e < 2) { k[e] = Ct.i[a]; c[e++] = -Ct.v[a]; }
        js.push_back(j); k1.push_back(k[0]); k2.push_back(k[1]); c1.push_back(c[0]); c2.push_back(c[1]);
    }
    const i64 np = (i64)js.size();
    if (!np) return;
    Vec sup(np); Mask open(np);
    M.pairs(np, k1.data(), k2.data(), c1.data(), c2.data(), never.data(), l_, u_, sup.data(), open.data());
    for (i64 e = 0; e < np; ++e) {
        const double rhs = h_eff[k1[e]] / c1[e] + h_eff[k2[e]] / c2[e] + 2.0 * l_[js[e]];
        cert[js[e]] = !open[e] && sup[e] <= rhs + 1e-9 * (1.0 + std::fabs(rhs));
    }
}

/* candidates that cannot be eliminated stay variables (aux), until the rest is consistent */
void Structure::demote() {
    aux.assign(n, 0); elim.assign(n, 0); is_sum.assign(m, 0);
    Ints nel(m), nax(m);
    Mask down(n);
    for (int it = 0; it < 50; ++it) {
        for (i64 j = 0; j < n; ++j) { elim[j] = (slack[j] || budv[j]) && !aux[j]; down[j] = 0; }
        for (i64 i = 0; i < m; ++i) {
            i64 a = 0, b = 0, c = 0;
            if (alive[i]) for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) if (C.v[k] != 0.0) { const i64 j = free_col[C.i[k]]; a += aux[j]; b += elim[j]; c += elim[j] && budv[j]; }
            nax[i] = a; nel[i] = b;
            /* a sum row: only budget variables (and fixed columns), no expression */
            is_sum[i] = alive[i] && eid[i] < 0 && a == 0 && c >= 1 && c == b;
            if (alive[i] && !is_sum[i] && (b >= 2 || (b == 1 && a >= 1)))
                for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) if (C.v[k] != 0.0 && elim[free_col[C.i[k]]]) down[free_col[C.i[k]]] = 1;
        }
        bool any = false;
        for (i64 j : cand) if (!aux[j]) {
            if (budv[j]) {
                /* a budget variable needs its sum row and an own row with a positive expression */
                i64 up = 0, dn = 0, kp = 0, kn = 0;
                for (i64 a = Ct.p[cpos[j]]; a < Ct.p[cpos[j] + 1]; ++a) {
                    const i64 i = Ct.i[a];
                    if (!alive[i]) continue;
                    if (Ct.v[a] > 0.0) { ++up; kp = i; } else if (Ct.v[a] < 0.0) { ++dn; kn = i; }
                }
                down[j] = !(up == 1 && dn == 1 && is_sum[kp] && eid[kn] >= 0 && gam[kn] > 0.0 && nel[kn] == 1);
            }
            /* a slack in several rows stays unless it is in two rows that never act together (each row must hold no other
               candidate, which the test of the rows above enforces) */
            if (slack[j] && nneg[j] >= 2 && !cert[j]) down[j] = 1;
            any |= down[j];
        }
        if (!any) break;
        for (i64 j : cand) if (down[j]) aux[j] = 1;
    }
    for (i64 j = 0; j < n; ++j) elim[j] = (slack[j] || budv[j]) && !aux[j];
}

/* the eliminated column of every row that has one, and the rows that hold nothing but one slack: they bound it from below */
void Structure::lone_rows() {
    row_el.assign(m, -1); row_co.assign(m, 0.0); lone.assign(m, 0); l_eff.assign(l_, l_ + n);
    for (i64 i = 0; i < m; ++i) {
        i64 c = 0, a = 0, at = 0;
        for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) { const i64 j = free_col[C.i[k]]; if (elim[j]) { ++c; at = k; } else a += aux[j] && C.v[k] != 0.0; }
        if (c == 1) { row_el[i] = free_col[C.i[at]]; row_co[i] = C.v[at]; }
        lone[i] = alive[i] && !is_sum[i] && eid[i] < 0 && a == 0 && c == 1;
    }
    for (i64 i = 0; i < m; ++i) if (lone[i]) {
        const i64 j = row_el[i];
        l_eff[j] = std::max(l_eff[j], h_eff[i] / row_co[i]);
        alive[i] = 0;
    }
}

void Structure::add_row(double lo, double hi) {
    par.lo.push_back(lo); par.hi.push_back(hi);
    par.t_up.push_back(INF); par.a_up.push_back(0.0); par.b_up.push_back(0.0);
    par.t_lo.push_back(-INF); par.a_lo.push_back(0.0); par.b_lo.push_back(0.0);
    gd_col.push_back(-1); gd_val.push_back(0.0);
}

/* the structured rows: the bounds of u, then the rows of G */
void Structure::rows() {
    par = Hinges(); gd_col.clear(); gd_val.clear(); Gu = Csr();
    srow.assign(m, -1); side.assign(m, 0.0); plain_reg.assign(m, 0);
    Gu.n = (i64)ucols.size(); Gu.p.push_back(0);
    for (i64 k = 0; k < (i64)ucols.size(); ++k) {
        const double a = l_[ucols[k]], b = u_[ucols[k]];
        if (!finite(a) && !finite(b)) continue;
        add_row(a, b);
        Gu.i.push_back((i32)k); Gu.v.push_back(1.0); Gu.p.push_back((i64)Gu.i.size());
    }
    const i64 nb = (i64)par.lo.size();
    /* An equation (or a range) written as two opposite rows without slack is one structured row with both sides, so that the
       solver sees the equation: first[s][e] is the first such row of expression e with sign s. */
    std::vector<i64> first[2];
    for (auto& f_ : first) f_.assign(rep.size(), -1);
    Mask kept(m, 0);
    for (i64 i = 0; i < m; ++i) {
        plain_reg[i] = alive[i] && !is_sum[i];
        if (!plain_reg[i]) continue;
        const bool own = row_el[i] >= 0 && budv[row_el[i]] && !aux[row_el[i]];       /* the row of a budget variable */
        kept[i] = !own && !in_span[i];
        if (!kept[i] || row_el[i] >= 0 || eid[i] < 0) continue;
        bool more = false;
        for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) more |= C.v[k] != 0.0 && aux[free_col[C.i[k]]];
        i64& f_ = first[gam[i] > 0.0 ? 0 : 1][eid[i]];
        if (!more && f_ < 0) f_ = i;
    }
    Ints into(m, -1);
    i64 merged = 0, equations = 0;
    for (size_t e = 0; e < rep.size(); ++e) {
        const i64 a = first[0][e], b = first[1][e];
        if (a >= 0 && b >= 0 && close(std::fabs(gam[a]), std::fabs(gam[b]))) { into[b] = a; into[a] = b; ++merged; }
    }
    for (i64 i = 0; i < m; ++i) {
        if (!kept[i]) continue;
        const bool up = eid[i] < 0 || gam[i] > 0.0;
        side[i] = up ? 1.0 : -1.0;
        if (into[i] >= 0 && !up) continue;                          /* its opposite row holds it */
        const i64 j = row_el[i], r = (i64)par.lo.size();
        double a = 0.0, b = 0.0, thr = INF, cap = h_eff[i];
        if (j >= 0) {
            const double c = -row_co[i];
            a = (q_[j] + qd[j] * l_eff[j]) / c;
            b = qd[j] / (2.0 * c * c);
            thr = h_eff[i] + c * l_eff[j];                          /* the hinge starts where the slack leaves its bound */
            cap = finite(u_[j]) ? h_eff[i] + c * u_[j] : INF;       /* the hard side */
        }
        if (up) {
            add_row(-INF, cap);
            if (j >= 0) { par.t_up[r] = thr; par.a_up[r] = a; par.b_up[r] = b; }
        } else {
            add_row(-cap, INF);
            if (j >= 0) { par.t_lo[r] = -thr; par.a_lo[r] = a; par.b_lo[r] = b; }
        }
        if (into[i] >= 0) {
            double lo = -h_eff[into[i]];
            if (close(lo, par.hi[r])) lo = par.hi[r];
            require(lo <= par.hi[r], "two opposite rows that contradict each other");
            par.lo[r] = lo;
        }
        equations += par.lo[r] == par.hi[r];
        srow[i] = r;
        if (eid[i] >= 0) { gd_col[r] = eid[i]; gd_val[r] = std::fabs(gam[i]); }
        /* the entries on the kept candidates.  A row  gam e'u + a's <= h  with gam < 0 is stored as  |gam| e'u - a's >= -h  (side -1),
           so that the factor of the expression is positive in every row */
        for (i64 k = C.p[i]; k < C.p[i + 1]; ++k) if (aux[free_col[C.i[k]]]) { Gu.i.push_back(pos_u[free_col[C.i[k]]]); Gu.v.push_back(C.v[k] * side[i]); }
        Gu.p.push_back((i64)Gu.i.size());
    }
    for (i64 i = 0; i < m; ++i) if (into[i] >= 0 && side[i] < 0.0) srow[i] = srow[into[i]];
    sizes = {nb, (i64)par.lo.size() - nb, equations, merged};
}

void Structure::budgets() {
    sum_rows = where(is_sum);
    g_ptr.assign(1, 0); g_off.clear(); g_row.clear(); g_cols.clear(); g_t.clear(); g_cap.clear(); g_L.clear(); g_coef.clear(); g_vol.clear();
    Ints owner;
    if (!sum_rows.empty()) {
        owner.assign(n, -1);
        for (i64 i = 0; i < m; ++i) if (plain_reg[i] && row_el[i] >= 0 && budv[row_el[i]] && !aux[row_el[i]]) owner[row_el[i]] = i;
    }
    for (i64 k : sum_rows) {
        double t0 = 0.0, cap0 = 0.0, used = 0.0;
        bool same_t = true, same_cap = true, any_cap = false;
        g_off.push_back((i64)par.lo.size());
        for (i64 a = C.p[k]; a < C.p[k + 1]; ++a) {
            const i64 j = free_col[C.i[a]];
            if (!elim[j]) continue;
            const i64 i = owner[j], r = (i64)par.lo.size();
            require(i >= 0, "a budget variable without a row of its own");
            const double c = -row_co[i], t = h_eff[i] + c * l_eff[j], cap = finite(u_[j]) ? h_eff[i] + c * u_[j] : INF;
            if (r == g_off.back()) { t0 = t; cap0 = cap; }
            same_t &= close(t, t0); same_cap &= close(cap, cap0); any_cap |= finite(cap);
            add_row(-INF, INF);
            Gu.p.push_back((i64)Gu.i.size());
            gd_col[r] = eid[i]; gd_val[r] = std::fabs(gam[i]);
            srow[i] = r; side[i] = 1.0;
            g_cols.push_back(j); g_coef.push_back(C.v[a]); g_vol.push_back(C.v[a] / c);
            used += C.v[a] * l_eff[j];
        }
        require(same_t && (same_cap || !any_cap), "a budget group without a common threshold");
        g_ptr.push_back((i64)g_cols.size()); g_row.push_back(k); g_t.push_back(t0); g_cap.push_back(cap0); g_L.push_back(h_eff[k] - used);
    }
    Gu.m = (i64)par.lo.size();
}

/* the structured rows of the spans, free ones: the members  sp_s (r - sp_b)  of a group, then its limit (h - g'x) / c */
void Structure::spans() {
    lv_ptr.assign(1, 0); lv_up.clear(); lv_dn.clear(); lv_co.clear(); lv_hi.clear(); lv_lo.clear(); lv_row.clear(); lv_c.clear();
    sp_ptr.assign(1, 0); sp_first.clear(); sp_s.clear(); sp_b.clear(); sp_c.clear(); sp_least.clear(); sp_most.clear();
    auto add = [&](i64 i, double t, double s) {
        const i64 r = (i64)par.lo.size();
        add_row(-INF, INF);
        Gu.p.push_back((i64)Gu.i.size());
        gd_col[r] = eid[i]; gd_val[r] = std::fabs(gam[i]);
        srow[i] = r; side[i] = gam[i] > 0.0 ? 1.0 : -1.0;
        sp_s.push_back(side[i] * s); sp_b.push_back(side[i] * t);
    };
    for (const Span& g : span) {
        const i64 s = row_el[g.row]; const double c = -row_co[g.row];
        sp_first.push_back((i64)par.lo.size());
        for (size_t k = 0; k < g.up.size(); ++k) {
            const i64 i = g.up[k], j = g.dn[k];
            add(i, h_eff[i], 1.0 / g.co[k]);
            srow[j] = srow[i]; side[j] = -side[i];
            lv_up.push_back(i); lv_dn.push_back(j); lv_co.push_back(g.co[k]);
        }
        add(g.row, h_eff[g.row] + c * l_eff[s], -1.0 / g.c);
        sp_least.push_back(l_[g.hi]); sp_most.push_back(u_[g.lo]);
        sp_c.push_back(q_[s] / c * g.c); sp_ptr.push_back((i64)sp_s.size());
        lv_ptr.push_back((i64)lv_up.size()); lv_hi.push_back(g.hi); lv_lo.push_back(g.lo); lv_row.push_back(g.row); lv_c.push_back(g.c);
    }
    Gu.m = (i64)par.lo.size();
}

/* An expression shared by more than LONG rows is repeated, each copy taking at most LONG of the rows (in row order).  The problem is
   the same (the copies are equal expressions and every row keeps its own function); what changes is that no row of A carries more than
   LONG hinges, which the tables of the prox are sized by: nearly every instance has one single-variable expression shared by thousands
   of rows. */
void Structure::repeat_long() {
    const i64 ne = (i64)rep.size();
    a_row = rep; a_sign = rep_sign;
    Ints count(ne, 0), off(ne), seen(ne, 0);
    for (i64 e : gd_col) if (e >= 0) ++count[e];
    for (i64 e = 0; e < ne; ++e) {
        off[e] = (i64)a_row.size();
        for (i64 k = LONG; k < count[e]; k += LONG) { a_row.push_back(rep[e]); a_sign.push_back(rep_sign[e]); }
    }
    for (i64& e : gd_col) if (e >= 0) { const i64 chunk = seen[e]++ / LONG; if (chunk) e = off[e] + chunk - 1; }
    a_ptr.assign(a_row.size() + 1, 0);
    for (size_t k = 0; k < a_row.size(); ++k) a_ptr[k + 1] = a_ptr[k] + nz[a_row[k]];
}

/* ---- the form the solver iterates on ----
   min 1/2 u'Hu + c'u + sum_i f_i((K u)_i) + groups,  lb <= u <= ub:  one row of K per row of A ("voxel"), holding the sum of the
   functions of its rows, then the other rows, then the bounds of u; the slacks of max-type goals are eliminated into groups */
void Structure::model(const i64* hp) {
    const i64 m0 = (i64)par.lo.size(), q = (i64)ucols.size(), nvox = (i64)a_row.size(), nb = sizes[0];
    c_m = c_u; lb.assign(q, -INF); ub.assign(q, INF);
    for (i64 r = 0; r < nb; ++r) { lb[Gu.i[Gu.p[r]]] = par.lo[r]; ub[Gu.i[Gu.p[r]]] = par.hi[r]; }
    Mask group(m0, 0), used(m0, 0), cleared(q, 0);
    for (i64 r = nb + sizes[1]; r < m0; ++r) group[r] = 1;
    /* a slack s >= 0 with cost c that only appears as s >= s_i (r_i - b_i): f = c max(0, max_i ...) */
    mg_ptr.assign(1, 0); mg_idx.clear(); mg_j.clear(); mg_s.clear(); mg_b.clear(); mg_c.clear();
    Ints js;
    for (i64 j = 0; j < q; ++j) if (c_m[j] > 0.0 && lb[j] == 0.0 && !finite(ub[j]) && hp[j + 1] == hp[j]) js.push_back(j);
    if (!js.empty()) {
        Csr Ut;
        transpose(Gu, Ut);
        for (i64 j : js) {
            bool ok = true;
            i64 cnt = 0;
            for (i64 k = Ut.p[j]; k < Ut.p[j + 1] && ok; ++k) {
                const i64 r = Ut.i[k]; const double g = Ut.v[k];
                if (r < nb) continue;
                ++cnt;
                const bool hinge = (finite(par.t_up[r]) && (par.a_up[r] > 0.0 || par.b_up[r] > 0.0)) || (finite(par.t_lo[r]) && (par.a_lo[r] > 0.0 || par.b_lo[r] > 0.0));
                ok = ((g > 0.0 && finite(par.lo[r]) && !finite(par.hi[r])) || (g < 0.0 && finite(par.hi[r]) && !finite(par.lo[r]))) && !hinge && !group[r] && !used[r];
            }
            if (!ok || !cnt) continue;
            for (i64 k = Ut.p[j]; k < Ut.p[j + 1]; ++k) {
                const i64 r = Ut.i[k]; const double g = Ut.v[k];
                if (r < nb) continue;
                used[r] = 1;
                mg_idx.push_back(r); mg_s.push_back(-1.0 / g); mg_b.push_back(g > 0.0 ? par.lo[r] : par.hi[r]);
            }
            mg_ptr.push_back((i64)mg_idx.size()); mg_c.push_back(c_m[j]); mg_j.push_back(j);
            cleared[j] = 1; c_m[j] = 0.0; lb[j] = ub[j] = 0.0;
        }
    }
    Gum = Csr(); Gum.m = m0; Gum.n = q; Gum.p.assign(1, 0);
    for (i64 r = 0; r < m0; ++r) {
        group[r] = group[r] || used[r];
        for (i64 k = Gu.p[r]; k < Gu.p[r + 1]; ++k) if (!cleared[Gu.i[k]] && Gu.v[k] != 0.0) { Gum.i.push_back(Gu.i[k]); Gum.v.push_back(Gu.v[k]); }
        Gum.p.push_back((i64)Gum.i.size());
    }
    /* the rows that are a function of one row of A alone go to that row; rows without an entry are constants */
    Ints new_of(m0, -1), vpos(nvox, -1);
    Mask single(m0, 0), has(nvox, 0);
    other.clear(); vsel.clear(); bcol.clear();
    double constant = 0.0;
    for (i64 r = nb; r < m0; ++r) {
        const i64 v = gd_col[r];
        const bool on_a = v >= 0 && a_ptr[v + 1] > a_ptr[v], on_u = Gum.p[r + 1] > Gum.p[r], empty = !on_a && !on_u;
        const double lo = used[r] ? -INF : par.lo[r], hi = used[r] ? INF : par.hi[r];
        if (empty) require(lo <= 1e-12 && hi >= -1e-12, "a row without entries is violated");
        if (on_a && !on_u && !group[r]) { single[r] = 1; has[v] = 1; require(gd_val[r] > 0.0, "a factor of an expression is not positive"); }
        else if (!empty || group[r]) { new_of[r] = (i64)other.size(); other.push_back(r); }
        else {
            const double e1 = finite(par.t_up[r]) ? std::max(-par.t_up[r], 0.0) : 0.0, e2 = finite(par.t_lo[r]) ? std::max(par.t_lo[r], 0.0) : 0.0;
            constant += par.a_up[r] * e1 + par.b_up[r] * e1 * e1 + par.a_lo[r] * e2 + par.b_lo[r] * e2 * e2;
        }
    }
    for (i64 v = 0; v < nvox; ++v) if (has[v]) { vpos[v] = (i64)vsel.size(); vsel.push_back(v); }
    const i64 nv = (i64)vsel.size(), no = (i64)other.size();
    /* the rows of every voxel, in their order */
    voxel_ptr.assign(nv + 1, 0);
    for (i64 r = nb; r < m0; ++r) if (single[r]) ++voxel_ptr[vpos[gd_col[r]] + 1];
    for (i64 v = 0; v < nv; ++v) voxel_ptr[v + 1] += voxel_ptr[v];
    voxel_rows.resize(voxel_ptr[nv]);
    Ints at(voxel_ptr.begin(), voxel_ptr.end() - 1);
    for (i64 r = nb; r < m0; ++r) if (single[r]) voxel_rows[at[vpos[gd_col[r]]]++] = r;
    for (i64& r : mg_idx) r = new_of[r] + nv;
    grp_start.clear(); grp_stop.clear();
    for (size_t g = 0; g < g_off.size(); ++g) { grp_start.push_back(new_of[g_off[g]]); grp_stop.push_back(new_of[g_off[g] + g_ptr[g + 1] - g_ptr[g] - 1] + 1); }
    sp_start.clear();
    for (i64 r : sp_first) sp_start.push_back(new_of[r]);
    for (i64 j = 0; j < q; ++j) if (finite(lb[j]) || finite(ub[j])) bcol.push_back(j);
    /* the functions, with the limits of the rows of max-type groups taken out */
    f = Tables(); f.n = nv + no + (i64)bcol.size(); f.lo.resize(f.n); f.hi.resize(f.n);
    for (i64 v = 0; v < nv; ++v) {
        double lo = -INF, hi = INF;
        for (i64 k = voxel_ptr[v]; k < voxel_ptr[v + 1]; ++k) { const i64 r = voxel_rows[k]; lo = std::max(lo, par.lo[r] / gd_val[r]); hi = std::min(hi, par.hi[r] / gd_val[r]); }
        f.lo[v] = lo; f.hi[v] = hi;
    }
    for (i64 k = 0; k < no; ++k) { const i64 r = other[k]; f.lo[nv + k] = used[r] ? -INF : par.lo[r]; f.hi[nv + k] = used[r] ? INF : par.hi[r]; }
    for (size_t k = 0; k < bcol.size(); ++k) { f.lo[nv + no + k] = lb[bcol[k]]; f.hi[nv + no + k] = ub[bcol[k]]; }
    tables(where(single), vpos);
    operator_rows();

    mnumbers = {constant};
    msizes = {nv, no, (i64)bcol.size(), (i64)vref.size()};
    show("m_c", c_m); show("lb", lb); show("ub", ub); show("vsel", vsel); show("other", other); show("bcol", bcol); show("vref", vref);
    show("voxel_rows", voxel_rows); show("voxel_ptr", voxel_ptr);
    show("mg_ptr", mg_ptr); show("mg_idx", mg_idx); show("mg_j", mg_j); show("mg_s", mg_s); show("mg_b", mg_b); show("mg_c", mg_c);
    show("grp_start", grp_start); show("grp_stop", grp_stop); show("sp_start", sp_start); show("m_numbers", mnumbers); show("m_sizes", msizes);
    show("f_ptr", f.ptr); show("f_t", f.t); show("f_G", f.G); show("f_S", f.S); show("f_lo", f.lo); show("f_hi", f.hi);
    show("f_hrow", f.hrow); show("f_hs", f.hs); show("f_ht", f.ht); show("f_ha", f.ha); show("f_hb", f.hb);
    show("T_p", T.p); show("T_i", T.i); show("T_v", T.v);
}

/* the hinges of the functions (in terms of the voxel's row for the rows that belong to a voxel) and the tables made of them */
void Structure::tables(const Ints& voxel, const Ints& vpos) {
    const i64 nv = (i64)vsel.size();
    auto add = [&](i64 row, double s, double t, double a, double b) {
        if (finite(t) && (a > 0.0 || b > 0.0)) { f.hrow.push_back(row); f.hs.push_back(s); f.ht.push_back(t); f.ha.push_back(a); f.hb.push_back(b); }
    };
    for (i64 r : voxel) { const double g = gd_val[r]; add(vpos[gd_col[r]], 1.0, par.t_up[r] / g, par.a_up[r] * g, par.b_up[r] * g * g); }
    for (i64 r : voxel) { const double g = gd_val[r]; add(vpos[gd_col[r]], -1.0, par.t_lo[r] / g, par.a_lo[r] * g, par.b_lo[r] * g * g); }
    for (size_t k = 0; k < other.size(); ++k) { const i64 r = other[k]; add(nv + k, 1.0, par.t_up[r], par.a_up[r], par.b_up[r]); }
    for (size_t k = 0; k < other.size(); ++k) { const i64 r = other[k]; add(nv + k, -1.0, par.t_lo[r], par.a_lo[r], par.b_lo[r]); }
    const i64 nh = (i64)f.hrow.size();
    Vec g0(f.n, 0.0), s0(f.n, 0.0);
    f.ptr.assign(f.n + 1, 0);
    for (i64 k = 0; k < nh; ++k) {
        ++f.ptr[f.hrow[k] + 1];
        if (f.hs[k] < 0.0) { g0[f.hrow[k]] += f.ha[k] + 2 * f.hb[k] * f.ht[k]; s0[f.hrow[k]] += 2 * f.hb[k]; }
    }
    for (i64 i = 0; i < f.n; ++i) f.ptr[i + 1] += f.ptr[i];
    Ints at(f.ptr.begin(), f.ptr.end() - 1), order(nh);
    for (i64 k = 0; k < nh; ++k) order[at[f.hrow[k]]++] = k;
    f.t.resize(nh); f.G.resize(nh + f.n); f.S.resize(nh + f.n);
#pragma omp parallel for schedule(static) if (f.n > LARGE)
    for (i64 i = 0; i < f.n; ++i) {
        const i64 a = f.ptr[i], e = f.ptr[i + 1];
        std::stable_sort(order.begin() + a, order.begin() + e, [&](i64 x, i64 y) { return f.ht[x] < f.ht[y]; });
        double g = 0.0, s = 0.0;
        f.G[a + i] = -g0[i]; f.S[a + i] = std::max(s0[i], 0.0);
        for (i64 k = a; k < e; ++k) {
            const i64 o = order[k]; const double x = 2 * f.hb[o] * f.ht[o];
            f.t[k] = f.ht[o];
            g += f.hs[o] < 0.0 ? f.ha[o] + x : f.ha[o] - x;
            s += f.hs[o] < 0.0 ? -2 * f.hb[o] : 2 * f.hb[o];
            f.G[k + i + 1] = -g0[i] + g; f.S[k + i + 1] = std::max(s0[i] + s, 0.0);
        }
    }
}

/* T with K = [A[vsel]; (Gd A + Gu)[other]; unit rows bcol] = T [A[vref]; I], vref the rows of A in use */
void Structure::operator_rows() {
    const i64 nvox = (i64)a_row.size();
    Mask in(nvox, 0);
    for (i64 v : vsel) in[v] = 1;
    for (i64 r : other) if (gd_col[r] >= 0 && a_ptr[gd_col[r] + 1] > a_ptr[gd_col[r]]) in[gd_col[r]] = 1;
    vref = where(in);
    const i64 nr = (i64)vref.size();
    Ints pos(nvox, -1);
    for (i64 k = 0; k < nr; ++k) pos[vref[k]] = k;
    T = Csr(); T.n = nr + (i64)ucols.size(); T.p.assign(1, 0);
    auto put = [&](i64 j, double v) { T.i.push_back((i32)j); T.v.push_back(v); };
    auto end = [&] { T.p.push_back((i64)T.i.size()); };
    for (i64 v : vsel) { put(pos[v], 1.0); end(); }
    for (i64 r : other) {
        if (gd_col[r] >= 0 && pos[gd_col[r]] >= 0) put(pos[gd_col[r]], gd_val[r]);
        for (i64 k = Gum.p[r]; k < Gum.p[r + 1]; ++k) put(nr + Gum.i[k], Gum.v[k]);
        end();
    }
    for (i64 j : bcol) { put(nr + j, 1.0); end(); }
    T.m = (i64)T.p.size() - 1;
}
}  // namespace radopt

/* ---- called from Python ---- */
using radopt::i64;
using radopt::Matrices;
using radopt::Structure;
extern "C" {
void* ra_structure_new(void* matrices) { return new Structure((Matrices*)matrices); }
void ra_structure_free(void* s) { delete (Structure*)s; }
/* both return NULL or, if the problem is not consistent, why */
const char* ra_structure_recover(void* s, const double* q, const double* h, const double* l, const double* u, double c) {
    static thread_local std::string why;
    try { ((Structure*)s)->recover(q, h, l, u, c); } catch (const std::exception& e) { why = e.what(); return why.c_str(); }
    return nullptr;
}
const char* ra_structure_model(void* s, const i64* hp) {
    static thread_local std::string why;
    try { ((Structure*)s)->model(hp); } catch (const std::exception& e) { why = e.what(); return why.c_str(); }
    return nullptr;
}
int ra_structure_array(void* s, const char* name, const void** address, i64* length) { return ((Structure*)s)->array(name, address, length); }
}
