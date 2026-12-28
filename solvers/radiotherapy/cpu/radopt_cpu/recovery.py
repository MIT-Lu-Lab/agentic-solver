# Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Automatic recovery of the structured form from a general-form QP (no names, no model data)

    minimize 1/2 x'Qx + q'x + c0   subject to   G x <= h,   l <= x <= u.

The result is the slack-free form the structured solvers work on,

    minimize_{lb <= u <= ub}  1/2 u'Hu + c'u + sum_i f_i(r_i) + groups,      r = Gd (A u) + Gu u,

with the transformations recorded for the primal-dual postsolve (verify.py).  Every step is exact; a variable that fits no rule stays a
variable of u.

1. Dominated columns.  A column without quadratic term whose cost is >= 0 and whose entries in G are all >= 0 is fixed at
   its lower bound (cost <= 0 and entries <= 0: at its upper bound); rows left without a free column are dropped.
   Repeated until nothing changes.
2. Penalty slacks.  A column j with no off-diagonal entry in Q, cost q_j >= 0 and Q_jj >= 0 (not both zero), a finite
   lower bound and only negative entries in G is a slack: each of its rows reads  g_i'x - c_i s_j <= h_i, so
   s_j = max(l_j, max_i (g_i'x - h_i) / c_i)  and its cost  q_j s + Q_jj s^2 / 2  becomes a function of the rows:
     one row                      a hinge  a (r - t)_+ + b (r - t)_+^2   (and r <= h + c u_j when u_j is finite)
     two rows                     two hinges, one per row, when the bounds of the variables prove that the two rows
                                  cannot both exceed their thresholds:  sup_box (g_1/c_1 + g_2/c_2)'x <= h_1/c_1 +
                                  h_2/c_2 + 2 l_j  (an absolute value: g_2 = -g_1; a speed limit: the sum is -2 v t)
     otherwise                    the slack stays in u (model.assemble turns it into a max-type group when it can)
3. Budget variables.  A column without cost or quadratic term in exactly two rows,  e_i'x - c_i b_j <= h_i  and a row
   sum_j v_j b_j <= L  that holds only such columns, is eliminated into the group  sum_j (v_j / c_j)(r_j - t)_+ <= L',
   r_j <= cap  (t and cap common to the group).
4. Rows that share one affine expression of the remaining variables (up to a factor) share one row of A; the solvers
   then hold one function per expression.  The dense block of Q on the remaining variables is H as it is: the dose
   matrix and its weights are not separated out of it.
"""
import time

import numpy as np
import scipy.sparse as sp

from .memo import Memo
from .sparse import Matrices, Rows

RTOL = 1e-9
INF = np.inf


def _close(a, b, rtol=RTOL):
    return np.abs(a - b) <= rtol * (1.0 + np.maximum(np.abs(a), np.abs(b)))


def _scale_rows(M, d):
    """diag(d) M for a CSR matrix M, on a copy of its arrays"""
    M = sp.csr_matrix(M, copy=True)
    M.data *= np.repeat(d, np.diff(M.indptr))
    return M


def expressions(Gp, rtol=RTOL):
    """Rows of Gp that are multiples of one another: (id of the expression of every row or -1 for an empty row,
    factor gamma with row = gamma * E[id], E as a CSR matrix; gamma = +-1 for the first row of an expression)."""
    m, nc = Gp.shape
    nz = Gp.nz
    rs = np.random.RandomState(11)
    w1, w2 = rs.rand(nc) + 0.5, rs.rand(nc) - 0.5
    mx = Gp.maxabs()
    p1, p2 = Gp.matvec(w1), Gp.matvec(w2)
    ok = nz > 0
    gam = np.where(ok, np.where(p1 >= 0, 1.0, -1.0) * np.where(mx > 0, mx, 1.0), 1.0)
    n1, n2 = p1 / gam, p2 / gam
    idx = np.where(ok)[0]
    o = idx[np.lexsort((n1[idx], nz[idx]))]
    eid = -np.ones(m, np.int64)
    if len(o) == 0:
        return eid, gam, sp.csr_matrix((0, nc))
    new = np.ones(len(o), bool)
    new[1:] = (nz[o[1:]] != nz[o[:-1]]) | ~_close(n1[o[1:]], n1[o[:-1]], rtol) | ~_close(n2[o[1:]], n2[o[:-1]], rtol)
    eid[o] = np.cumsum(new) - 1
    rep = o[new]
    # the expression keeps the scale of the first row that holds it (the units the model wrote it in), not a norm:
    # the factors of the other rows are relative to it
    g0 = np.abs(gam[rep])
    gam[o] = gam[o] / g0[eid[o]]
    return eid, gam, _scale_rows(Gp.rows(rep), 1.0 / gam[rep])


def _by_column(D, cols):
    M = D.select(cols=cols).tocsc(); M.sort_indices()
    return M


def _single_entries(D, cols):
    """for every row of G with one entry in the columns `cols` (a mask): its column (else -1) and the entry"""
    M = D.select(cols=np.where(cols)[0]).tocsr()
    col, val = -np.ones(D.m, np.int64), np.zeros(D.m)
    nr = np.diff(M.indptr)
    one = nr == 1
    last = np.cumsum(nr)[one] - 1
    col[one] = np.where(cols)[0][M.indices[last]]
    val[one] = M.data[last]
    return col, val


def _pairs(D, Gc, pos, never, alive):
    """for slacks in two rows k1, k2 (columns pos of Gc) with coefficients -c1, -c2: positive and negative part of
    g_1/c_1 + g_2/c_2 on the primary columns"""
    M = Gc[:, pos].tocsc(copy=True)
    M.data[~alive[M.indices]] = 0.0
    M.eliminate_zeros(); M.sort_indices()
    a, b = M.indptr[:-1], M.indptr[:-1] + 1
    k1, k2, c1, c2 = M.indices[a], M.indices[b], -M.data[a], -M.data[b]
    Gp = D.cols_keep(never, alive)[0]
    W = (_scale_rows(Gp.rows(k1), 1.0 / c1) + _scale_rows(Gp.rows(k2), 1.0 / c2)).tocsr()
    W.data[np.abs(W.data) < 1e-12] = 0.0
    W.eliminate_zeros()
    return k1, k2, c1, c2, W.maximum(0), W.minimum(0)


def _on_core(E, pmap, q):
    """the expressions E, given on the primary columns, as a matrix on u (column j of E is variable pmap[j])"""
    n_e = E.shape[0]
    if E.has_canonical_format and (len(pmap) < 2 or (np.diff(pmap) > 0).all()) and (len(pmap) == 0 or pmap[0] >= 0):
        # the columns renamed by an increasing map: each row of E stays sorted and without repeats, so the matrix
        # scipy builds from the coordinates (rows sorted by column, nothing to sum) is E with its columns renamed
        it = np.int32 if max(E.nnz, n_e, q) < np.iinfo(np.int32).max else np.int64
        return sp.csr_matrix((E.data, pmap[E.indices].astype(it), E.indptr.astype(it)), shape=(n_e, q))
    Ecoo = E.tocoo()
    return sp.csr_matrix((Ecoo.data, (Ecoo.row, pmap[Ecoo.col])), shape=(n_e, q))


def _matrices(p, m, n):
    """the matrices with sorted rows and the number of off-diagonal entries of Q in the row and column of every variable"""
    D = Matrices(p)
    return D, D.q_offdiagonal(), D.column_signs()


def recover_structure(p, verbose=False, memo=None):
    """the structured form of the problem p (attributes Q, q, G, h, l, u, c); returns (s, rec).  memo: a Memo kept between
    calls with the same matrices and other vectors: every rule is applied again, the expensive intermediate results are
    reused where their inputs are the same"""
    t0 = time.time()
    memo = memo or Memo()
    m, n = p.G.shape
    D, qoff, counts0 = memo('matrices', (p.G, p.Q), lambda: _matrices(p, m, n))
    G, Q = D.G, D.Q
    q_, h, l, u = (np.asarray(v, float) for v in (p.q, p.h, p.l, p.u))
    qd = D.q_diagonal()
    fl, fu = np.isfinite(l), np.isfinite(u)

    # ---- 1. dominated columns ----
    alive = np.ones(m, bool)
    fixed = np.zeros(n, bool); xfix = np.zeros(n)
    counts = counts0.fresh()
    rounds = 0
    while True:
        npos, nneg = counts(alive)
        free = ~fixed & (qoff == 0) & (qd == 0)
        lo_fix = free & (q_ >= 0) & (nneg == 0) & fl
        up_fix = free & ~lo_fix & (q_ <= 0) & (npos == 0) & fu
        new = lo_fix | up_fix
        if not new.any():
            break
        xfix[lo_fix] = l[lo_fix]; xfix[up_fix] = u[up_fix]
        fixed |= new
        nfree = D.count(~fixed)
        alive &= nfree > 0
        rounds += 1
        if rounds > 20:
            break
    h_eff = h - D.matvec(xfix)
    dropped = ~alive
    infeasible = int((h_eff[dropped] < -1e-9 * (1.0 + np.abs(h[dropped]))).sum())
    assert infeasible == 0, 'a row without free columns is violated'

    # ---- 2./3. candidates ----
    npos, nneg = counts(alive)
    # the cost of a slack must be nondecreasing from its lower bound on (q_j + Q_jj l_j >= 0): only then is the
    # smallest feasible value optimal
    slack = ~fixed & (qoff == 0) & (q_ >= 0) & (qd >= 0) & ((q_ > 0) | (qd > 0)) & (npos == 0) & (nneg >= 1) & fl
    slack &= (q_ + qd * np.where(fl, l, 0.0)) >= 0
    budv = ~fixed & (qoff == 0) & (qd == 0) & (q_ == 0) & (npos == 1) & (nneg == 1) & fl
    never = ~(slack | budv | fixed)          # the primary variables: they define the expressions
    eid, gam, E = memo('expressions', (D, never, alive), lambda: expressions(D.cols_keep(never, alive)[1]))
    # the columns of the candidates by column (they hold few entries; the primary columns are never needed by column)
    candc = np.where(slack | budv)[0]
    posc = -np.ones(n, np.int64); posc[candc] = np.arange(len(candc))
    Gc = memo('candidates', (D, candc), lambda: _by_column(D, candc))
    aux = np.zeros(n, bool)                  # candidates that stay variables
    # slacks in two rows: the certificate that the two hinges never act together
    j2 = np.where(slack & (nneg == 2))[0]
    cert = np.zeros(n, bool)
    if len(j2):
        k1, k2, c1, c2, Wp, Wn = memo('pairs', (Gc, j2, never, alive), lambda: _pairs(D, Gc, posc[j2], never, alive))
        nv_ = np.where(never)[0]
        lbn, ubn = l[nv_], u[nv_]
        # a bound that is missing where it is needed makes the supremum infinite
        need_u = np.asarray((Wp @ (~np.isfinite(ubn)).astype(float))).ravel() > 0
        need_l = np.asarray((-Wn @ (~np.isfinite(lbn)).astype(float))).ravel() > 0
        sup = Wp @ np.where(np.isfinite(ubn), ubn, 0.0) + Wn @ np.where(np.isfinite(lbn), lbn, 0.0)
        rhs = h_eff[k1] / c1 + h_eff[k2] / c2 + 2.0 * l[j2]
        cert[j2] = ~need_u & ~need_l & (sup <= rhs + 1e-9 * (1.0 + np.abs(rhs)))
    is_sum = np.zeros(m, bool)
    for _ in range(50):
        elim = (slack | budv) & ~aux
        nel = np.where(alive, D.count(elim), 0)
        nax = np.where(alive, D.count(aux), 0)
        nbud = np.where(alive, D.count(budv & ~aux), 0)
        # a sum row: only budget variables (and fixed columns), all with positive entries, no expression
        is_sum = alive & (eid < 0) & (nax == 0) & (nbud >= 1) & (nbud == nel)
        bad_row = alive & ~is_sum & ((nel >= 2) | ((nel == 1) & (nax >= 1)))
        demote = np.zeros(n, bool)
        if bad_row.any():
            demote |= (D.count_t(bad_row) > 0) & elim
        # a budget variable needs its sum row and an own row with a positive expression
        jb = np.where(budv & ~aux)[0]
        if len(jb):
            M = Gc[:, posc[jb]]
            col = np.repeat(np.arange(len(jb)), np.diff(M.indptr))
            up, dn = (alive[M.indices] & s_ for s_ in (M.data > 0, M.data < 0))
            ok = (np.bincount(col[up], minlength=len(jb)) == 1) & (np.bincount(col[dn], minlength=len(jb)) == 1)
            kp, kn = np.zeros(len(jb), np.int64), np.zeros(len(jb), np.int64)
            kp[col[up]] = M.indices[up]; kn[col[dn]] = M.indices[dn]
            demote[jb] = ~(ok & is_sum[kp] & (eid[kn] >= 0) & (gam[kn] > 0) & (nel[kn] == 1))
        # a slack in several rows stays unless it is in two rows that never act together (each row must hold no
        # other candidate, which the test of the rows above enforces)
        demote |= slack & ~aux & (nneg >= 2) & ~cert
        if not demote.any():
            break
        aux |= demote
    # a sum row that lost a variable is an ordinary row over variables of u: its budget variables stay too
    elim = (slack | budv) & ~aux
    core = never | aux
    ucols = np.where(core)[0]
    q = len(ucols)
    pos_u = -np.ones(n, np.int64); pos_u[ucols] = np.arange(q)

    # a row that holds nothing but one slack bounds that slack from below
    l_eff = l.copy()
    row_el, row_co = memo('slack of a row', (D, elim), lambda: _single_entries(D, elim))
    nax = D.count(aux)
    lone = alive & ~is_sum & (eid < 0) & (nax == 0) & (row_el >= 0)
    if lone.any():
        k = np.where(lone)[0]
        np.maximum.at(l_eff, row_el[k], h_eff[k] / row_co[k])
        alive[k] = False

    # ---- structured rows ----
    par = {k_: [] for k_ in ('lo', 'hi', 't_up', 'a_up', 'b_up', 't_lo', 'a_lo', 'b_lo')}
    dflt = dict(lo=-INF, hi=INF, t_up=INF, a_up=0.0, b_up=0.0, t_lo=-INF, a_lo=0.0, b_lo=0.0)
    gd_r, gd_c, gd_v = [], [], []
    gu_rows = []                             # (structured row, official row): the entries on the variables of u that are aux
    srow = -np.ones(m, np.int64); side = np.zeros(m)
    kinds = []
    nrow = 0

    def add(cnt, **kw):
        for k_, d_ in dflt.items():
            par[k_].append(np.broadcast_to(np.asarray(kw.get(k_, d_), float), (cnt,)).copy())

    # bounds of u
    lbu, ubu = l[ucols].copy(), u[ucols].copy()
    jb_ = np.where(np.isfinite(lbu) | np.isfinite(ubu))[0]
    nb = len(jb_)
    add(nb, lo=lbu[jb_], hi=ubu[jb_])
    kinds.append(('bound', 0, nb)); nrow = nb
    bound_rows = (np.arange(nb), jb_)

    reg = alive & ~is_sum
    is_bud_row = np.zeros(m, bool)
    if (budv & ~aux).any():
        is_bud_row[reg] = budv[np.maximum(row_el[reg], 0)] & ~aux[np.maximum(row_el[reg], 0)] & (row_el[reg] >= 0)
    cj = -row_co                             # c_k > 0 for a row with an eliminated column
    j_of = np.maximum(row_el, 0)
    hs = reg & (row_el >= 0) & ~is_bud_row   # rows with a penalty slack
    plain = np.where(reg & ~is_bud_row)[0]                       # one structured row each
    cnt = len(plain)
    sg = np.where(eid[plain] >= 0, np.where(gam[plain] > 0, 1.0, -1.0), 1.0)
    has = hs[plain]
    j = j_of[plain]
    c_ = np.where(has, cj[plain], 1.0)
    he = h_eff[plain]
    a_ = np.where(has, (q_[j] + qd[j] * l_eff[j]) / c_, 0.0)
    b_ = np.where(has, qd[j] / (2.0 * c_ * c_), 0.0)
    thr = np.where(has, he + c_ * l_eff[j], INF)                  # the hinge starts where the slack leaves its bound
    cap = np.where(has, np.where(np.isfinite(u[j]), he + c_ * u[j], INF), he)     # the hard side
    up = sg > 0
    P_ = dict(hi=np.where(up, cap, INF), lo=np.where(up, -INF, -cap),
              t_up=np.where(up & has, thr, INF), a_up=np.where(up, a_, 0.0), b_up=np.where(up, b_, 0.0),
              t_lo=np.where(~up & has, -thr, -INF), a_lo=np.where(~up, a_, 0.0), b_lo=np.where(~up, b_, 0.0))
    # an equation (or a range) written as two opposite rows without slack: one structured row with both sides, so
    # that a solver sees the equation (two inequalities that are both tight are degenerate for an interior method)
    merged_into = -np.ones(cnt, np.int64)
    cand = np.where(~has & (nax[plain] == 0) & (eid[plain] >= 0))[0]
    if len(cand):
        e_c, s_c, g_c = eid[plain][cand], sg[cand], np.abs(gam[plain][cand])
        o = np.lexsort((-s_c, e_c))          # by expression, the rows with a positive factor first
        e_o = e_c[o]
        first = np.ones(len(o), bool); first[1:] = e_o[1:] != e_o[:-1]
        start = np.where(first)[0]; end = np.append(start[1:], len(o))
        npos_g = np.add.reduceat((s_c[o] > 0).astype(np.int64), start)
        ip, im = o[start], o[np.minimum(start + npos_g, len(o) - 1)]
        ok = (npos_g > 0) & (npos_g < end - start) & _close(g_c[ip], g_c[im])
        ia, ib = cand[ip[ok]], cand[im[ok]]
        P_['lo'][ia] = P_['lo'][ib]
        eqm = _close(P_['lo'][ia], P_['hi'][ia])
        P_['lo'][ia[eqm]] = P_['hi'][ia[eqm]]
        assert (P_['lo'][ia] <= P_['hi'][ia]).all(), 'two opposite rows that contradict each other'
        merged_into[ib] = ia
    keepm = merged_into < 0
    pos = np.cumsum(keepm) - 1
    n_eq = int((P_['lo'][keepm] == P_['hi'][keepm]).sum())
    add(int(keepm.sum()), **{k_: v_[keepm] for k_, v_ in P_.items()})
    srow[plain[keepm]] = nrow + pos[keepm]; srow[plain[~keepm]] = nrow + pos[merged_into[~keepm]]; side[plain] = sg
    ex = keepm & (eid[plain] >= 0)
    gd_r.append(nrow + pos[ex]); gd_c.append(eid[plain][ex]); gd_v.append(np.abs(gam[plain][ex]))
    gu_rows.append((nrow + pos[keepm], plain[keepm], sg[keepm]))
    cnt = int(keepm.sum())
    kinds.append(('row', nrow, cnt)); nrow += cnt

    # budget groups
    groups, sum_rows, bad_groups = [], np.where(is_sum)[0], 0
    for k in sum_rows:
        cols = G.indices[G.indptr[k]:G.indptr[k + 1]]; vals = G.data[G.indptr[k]:G.indptr[k + 1]]
        mk = elim[cols]
        cols, vals = cols[mk], vals[mk]
        own = np.where(reg & is_bud_row)[0]
        own = own[np.isin(row_el[own], cols)]
        o_ = np.argsort(row_el[own]); own = own[o_]
        oc = np.argsort(cols); cols, vals = cols[oc], vals[oc]
        assert np.array_equal(row_el[own], cols)
        c_ = cj[own]
        t_j = h_eff[own] + c_ * l_eff[cols]; cap_j = np.where(np.isfinite(u[cols]), h_eff[own] + c_ * u[cols], INF)
        if not (_close(t_j, t_j[0]).all() and (_close(cap_j, cap_j[0]).all() or not np.isfinite(cap_j).any())):
            bad_groups += 1
        cnt = len(own)
        add(cnt)
        gd_r.append(nrow + np.arange(cnt)); gd_c.append(eid[own]); gd_v.append(np.abs(gam[own]))
        srow[own] = nrow + np.arange(cnt); side[own] = 1.0
        groups.append(dict(rows=slice(nrow, nrow + cnt), vol=vals / c_, t=float(t_j[0]), cap=float(cap_j[0]),
                           L=float(h_eff[k] - vals @ l_eff[cols]), name='g%d' % len(groups), row=int(k), cols=cols, coef=vals))
        kinds.append(('budget', nrow, cnt)); nrow += cnt
    assert bad_groups == 0, 'a budget group without a common threshold'
    m0 = nrow
    par = {k_: np.concatenate(v_) for k_, v_ in par.items()}
    n_e = E.shape[0]
    gd = tuple(np.concatenate(v) for v in (gd_v, gd_r, gd_c))
    Gd = memo('Gd', (gd, m0, n_e), lambda: sp.csr_matrix((gd[0], gd[1:]), shape=(m0, n_e)))
    A = memo('A', (E, never, core), lambda: _on_core(E, pos_u[np.where(never)[0]], q))
    # Gu: the bounds, and the entries of the rows on the kept columns.  A row  gamma e'u + a's <= h  with gamma < 0 is
    # stored as  |gamma| e'u - a's >= -h  (side -1), so that the factor of the expression is positive in every row
    r_, c__, v_ = [bound_rows[0]], [bound_rows[1]], [np.ones(nb)]
    auxc = np.where(aux)[0]
    if len(auxc):
        Ga = memo('kept columns', (D, auxc), lambda: D.select(cols=auxc).tocsr())
        for sr, kk, sg_ in gu_rows:
            sub = _scale_rows(Ga[kk], sg_).tocoo()
            r_.append(sr[sub.row]); c__.append(pos_u[auxc[sub.col]]); v_.append(sub.data)
    gu = tuple(np.concatenate(v) for v in (v_, r_, c__))
    Gu = memo('Gu', (gu, m0, q), lambda: sp.csr_matrix((gu[0], gu[1:]), shape=(m0, q)))
    H = memo('H', (D, D.q_version(ucols), ucols), lambda: D.select_q(ucols))
    const = float(getattr(p, 'c', 0.0)) + float(q_[fixed] @ xfix[fixed]) + float((q_[elim] * l_eff[elim] + 0.5 * qd[elim] * l_eff[elim] ** 2).sum())
    s = dict(A=A, Gd=Gd, Gu=Gu, H=H, c=q_[ucols].copy(), par=par, groups=groups, kinds=kinds,
             n_vox=n_e, q=q, const=const)
    stats = dict(n=n, m=m, nnzQ=int(Q.nnz), nnzG=int(G.nnz), fixed=int(fixed.sum()), rows_dropped=int((~alive & ~lone).sum()),
                 slack_rows_bound=int(lone.sum()), slacks=int((slack & elim).sum()), slacks_two_rows=int((slack & elim & (nneg == 2)).sum()),
                 budget_vars=int((budv & elim).sum()), budget_groups=len(groups), equations=n_eq, rows_merged=int((~keepm).sum()), aux=int(aux.sum()), primary=int(never.sum()), q=q,
                 expressions=n_e, rows=m0 - nb, bounds=nb, nnzA=int(A.nnz), nnzH=int(H.nnz),
                 dense_gb=8.0 * q * q / 1e9, t_structure=time.time() - t0)
    rec = dict(ucols=ucols, fixed=np.where(fixed)[0], xfix=xfix[fixed], h_eff=h_eff, l_eff=l_eff, elim=np.where(elim)[0],
               srow=srow, side=side, row_el=np.where((reg | lone) & (row_el >= 0), row_el, -1), row_co=row_co,
               sum_rows=sum_rows, stats=stats, kind=np.where(fixed, 3, np.where(elim & slack, 1, np.where(elim, 2, 0))).astype(np.int8))
    if verbose:
        print('auto: n %d m %d -> u %d (primary %d + kept %d), fixed %d, slacks %d (%d in two rows), budget variables %d in %d groups; rows dropped %d; '
              'expressions %d for %d rows; nnz(G) %d -> nnz(A) %d, nnz(H) %d; dense %.2f GB; %.1f s' % (
                  n, m, q, never.sum(), aux.sum(), fixed.sum(), stats['slacks'], stats['slacks_two_rows'], stats['budget_vars'], len(groups), stats['rows_dropped'],
                  n_e, m0 - nb, G.nnz, A.nnz, H.nnz, stats['dense_gb'], stats['t_structure']), flush=True)
    return split_long(s, memo=memo), rec


def split_long(s, long=32, memo=None):
    """An expression shared by more than `long` rows is repeated, each copy taking at most `long` of the rows (in row
    order).  The problem is the same (the copies are equal expressions and every row keeps its own function); what
    changes is that no voxel row carries more than `long` hinges, which the tables of the prox are sized by: nearly every
    instance has one single-variable expression shared by thousands of rows."""
    Gd = s['Gd'].tocsr(); n_e = Gd.shape[1]
    if memo is not None:                     # it depends on A and Gd alone
        part = memo('split', (s['A'], s['Gd'], long), lambda: {k: v for k, v in split_long(s, long).items() if k in ('A', 'Gd', 'n_vox')})
        return dict(s, **part)
    nd = np.diff(Gd.indptr)
    cnt = np.bincount(Gd.indices, minlength=n_e)
    if nd.max(initial=0) > 1 or cnt.max(initial=0) <= long:
        return s
    e = Gd.indices.astype(np.int64)
    order = np.argsort(e, kind='stable')                      # rows of an expression in row order
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rank = np.empty(len(e), np.int64); rank[order] = np.arange(len(e)) - start[e[order]]
    chunk = rank // long
    extra = np.maximum((cnt - 1) // long, 0)                  # copies an expression needs beyond itself
    off = n_e + np.concatenate([[0], np.cumsum(extra)[:-1]])
    src = np.repeat(np.arange(n_e), extra)
    A = s['A'].tocsr()
    out = dict(s)
    if len(src):
        # A and the repeated rows below it
        out['A'] = Rows.of(A).select(rows=np.concatenate([np.arange(A.shape[0]), src])).scipy()
    out['Gd'] = sp.csr_matrix((Gd.data.copy(), np.where(chunk > 0, off[e] + chunk - 1, e), Gd.indptr.copy()), shape=(Gd.shape[0], n_e + len(src)))
    out['n_vox'] = n_e + len(src)
    return out


def set_separable(p, cols, values, memo):
    """writes diagonal entries of p.Q in columns without other entries"""
    kept = memo.kept.get('matrices')
    if kept is not None and kept[0][1] is p.Q:
        D, qoff, _ = kept[1]
    else:
        D, qoff, _ = _matrices(p, *p.G.shape)
    if (qoff[cols] != 0).any():
        raise ValueError('some of these variables have other entries in Q')
    D.set_separable(cols, values)
