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

"""Assembly of the split form the solver iterates on, and its diagonal scaling.

The operator is kept as a product K = T [A; I]: a row of K is a multiple of a row of the dose matrix A plus a few entries on
u, and several rows share one row of A.  K itself would have up to four times the entries of A."""
import numpy as np
import scipy.sparse as sp

from .native import lib
from .native import ptr as address
from .sparse import Rows


def assemble(s, memo=lambda name, inputs, make: make()):
    """the split form  min 1/2 u'Hu + c'u + sum_i f_i((K u)_i) + groups,  lb <= u <= ub,  of the structured form s
    (recovery.recover_structure): one row of K per voxel, holding the sum of the voxel's row functions, then the other
    rows, then the bounds of u; the slacks of max-type goals are eliminated into groups"""
    A, H, c, par, groups = (s[k] for k in ('A', 'H', 'c', 'par', 'groups'))
    A = A.tocsr(); n_vox, q = s['n_vox'], s['q']
    Gd, Gu = s['Gd'].tocsr(), s['Gu'].tocsr()
    m0 = Gd.shape[0]
    lb, ub = np.full(q, -np.inf), np.full(q, np.inf)
    keep = np.ones(m0, bool)
    for kind, off, cnt in s['kinds']:
        if kind == 'bound':
            rr = np.arange(off, off + cnt)
            assert Gd[rr].nnz == 0 and (np.diff(Gu[rr].indptr) == 1).all() and (Gu[rr].data == 1).all()
            j = Gu[rr].indices
            lb[j] = np.maximum(lb[j], par['lo'][rr]); ub[j] = np.minimum(ub[j], par['hi'][rr])
            keep[rr] = False
    ingroup = np.zeros(m0, bool)
    for g in groups:
        ingroup[g['rows']] = True
    par = {k_: v_.copy() for k_, v_ in par.items()}
    c = c.copy()
    maxg, zeroed = [], []
    # a slack s >= 0 with cost c that only appears as s >= s_i (r_i - b_i): f = c max(0, max_i ...)
    Guc = s['Gu'].tocsc()
    nohinge = ~((np.isfinite(par['t_up']) & ((par['a_up'] > 0) | (par['b_up'] > 0))) | (np.isfinite(par['t_lo']) & ((par['a_lo'] > 0) | (par['b_lo'] > 0))))
    used = np.zeros(m0, bool)
    for j in np.where((c > 0) & (lb == 0) & ~np.isfinite(ub) & (np.diff(H.tocsr().indptr) == 0))[0]:
        rr = Guc.indices[Guc.indptr[j]:Guc.indptr[j + 1]]; gg = Guc.data[Guc.indptr[j]:Guc.indptr[j + 1]]
        ok_ = keep[rr]
        rr, gg = rr[ok_], gg[ok_]
        ge = (gg > 0) & np.isfinite(par['lo'][rr]) & ~np.isfinite(par['hi'][rr])
        le = (gg < 0) & np.isfinite(par['hi'][rr]) & ~np.isfinite(par['lo'][rr])
        if len(rr) == 0 or not (ge | le).all() or not nohinge[rr].all() or ingroup[rr].any() or used[rr].any():
            continue
        used[rr] = True
        maxg.append(dict(rows=rr, s=-1.0 / gg, b=np.where(ge, par['lo'][rr], par['hi'][rr]), c=float(c[j]), j=int(j)))
        par['lo'][rr] = -np.inf; par['hi'][rr] = np.inf
        zeroed.append(int(j))
        c[j] = 0.0; lb[j] = ub[j] = 0.0
    ingroup |= used
    Gu = memo('Gu without max slacks', (Gu, zeroed), lambda: _without_columns(Gu, zeroed))
    nd, nu = np.diff(Gd.indptr), np.diff(Gu.indptr)
    arow = np.diff(A.indptr) > 0
    pure = keep & (nd == 1) & (nu == 0) & ~ingroup
    pv = np.zeros(m0, np.int64); pv[nd == 1] = Gd.indices[np.repeat(nd == 1, nd)]       # voxel of a single-voxel row
    pg = np.ones(m0); pg[nd == 1] = Gd.data[np.repeat(nd == 1, nd)]
    assert (pg[pure] > 0).all()
    # rows of Gd A + Gu without an entry
    hit = np.bincount(np.repeat(np.arange(m0), nd), weights=arow[Gd.indices], minlength=m0) > 0
    empty = ~hit & (nu == 0)
    assert (par['lo'][empty & keep] <= 1e-12).all() and (par['hi'][empty & keep] >= -1e-12).all()
    hinge = lambda rows: (np.concatenate([np.ones(len(rows)), -np.ones(len(rows))]), np.concatenate([par['t_up'][rows], par['t_lo'][rows]]),
                          np.concatenate([par['a_up'][rows], par['a_lo'][rows]]), np.concatenate([par['b_up'][rows], par['b_lo'][rows]]))
    to_vox = pure & arow[pv]
    vsel = np.where(arow & (np.bincount(pv[to_vox], minlength=n_vox) > 0))[0]
    vpos = -np.ones(n_vox, np.int64); vpos[vsel] = np.arange(len(vsel))
    nv = len(vsel)
    rows_v = np.where(to_vox)[0]
    g_ = pg[rows_v]
    sg, t, a, b = hinge(rows_v)
    g2 = np.concatenate([g_, g_])
    lo_v, hi_v = np.full(nv, -np.inf), np.full(nv, np.inf)
    np.maximum.at(lo_v, vpos[pv[rows_v]], par['lo'][rows_v] / g_); np.minimum.at(hi_v, vpos[pv[rows_v]], par['hi'][rows_v] / g_)
    fv = tables(nv, np.concatenate([vpos[pv[rows_v]]] * 2), sg, t / g2, a * g2, b * g2 * g2, lo_v, hi_v)
    other = np.where(keep & ~to_vox & (~empty | ingroup))[0]
    no = len(other)
    sg, t, a, b = hinge(other)
    fo = tables(no, np.concatenate([np.arange(no)] * 2), sg, t, a, b, par['lo'][other], par['hi'][other])
    new_of = -np.ones(m0, np.int64); new_of[other] = np.arange(no)
    assert all((new_of[g['rows']] >= 0).all() for g in groups)
    for g in maxg:
        g['idx'] = new_of[g['rows']] + nv
        assert (new_of[g['rows']] >= 0).all()
    grp = [dict(g, rows=slice(int(new_of[g['rows'].start]), int(new_of[g['rows'].stop - 1]) + 1)) for g in groups]

    # the constant of the rows dropped because their K row is empty, and the original structure for the final check
    rows = np.where(keep & empty & ~ingroup)[0]
    eu = np.where(np.isfinite(par['t_up'][rows]), np.maximum(-par['t_up'][rows], 0.0), 0.0)
    el = np.where(np.isfinite(par['t_lo'][rows]), np.maximum(par['t_lo'][rows], 0.0), 0.0)
    const = float((par['a_up'][rows] * eu + par['b_up'][rows] * eu * eu + par['a_lo'][rows] * el + par['b_lo'][rows] * el * el).sum())
    # the bounds of u as unit rows at the end
    none = np.zeros(0)
    bcol = np.flatnonzero(np.isfinite(lb) | np.isfinite(ub))
    f = stack([fv, fo, tables(len(bcol), np.zeros(0, np.int64), none, none, none, none, lb[bcol], ub[bcol])])
    A_r, T = memo('operator', (A, Gd, Gu, vsel, other, bcol), lambda: operator(A, Gd, Gu, vsel, other, bcol))
    return dict(A=A_r, T=T, H=H.tocsr(), c=c, lb=lb, ub=ub, f=f, nv=nv, no=no, nb=len(bcol), bcol=bcol, groups=grp, q=q, const=const, maxg=maxg,
                vsel=vsel, other=other, Gd=Gd, Gu=Gu)


def _without_columns(M, cols):
    M = M.copy(); M.sort_indices()
    if cols:
        M.data[np.isin(M.indices, cols)] = 0.0
    M.eliminate_zeros()
    return M


def tables(n, row, sgn, t, a, b, lo, hi):
    """n functions phi_i(r) = I_[lo, hi] + sum of hinges a (s (r - t))_+ + b (s (r - t))_+^2, s = +1 or -1, given by rows; the
    derivative is piecewise linear: G + S r on the segments between the sorted breakpoints.  Returns ptr (breakpoints of a
    row), t, G, S (one entry more per row than breakpoints), lo, hi and the hinges"""
    ok = np.isfinite(t) & ((a > 0) | (b > 0))
    row, sgn, t, a, b = row[ok], sgn[ok], t[ok], a[ok], b[ok]
    hinges = (row, sgn, t, a, b)
    low = sgn < 0
    G0 = -np.bincount(row[low], weights=(a + 2 * b * t)[low], minlength=n)
    S0 = np.bincount(row[low], weights=2 * b[low], minlength=n)
    dG, dS = np.where(low, a + 2 * b * t, a - 2 * b * t), np.where(low, -2 * b, 2 * b)
    o = np.lexsort((t, row))
    row, t, dG, dS = row[o], t[o], dG[o], dS[o]
    ptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=n))]).astype(np.int64)
    G, S = np.empty(len(row) + n), np.empty(len(row) + n)
    for x0, dx, out in ((G0, dG, G), (S0, dS, S)):
        lib().ra_running(n, *(address(np.ascontiguousarray(v)) for v in (ptr, x0, dx, out)))
    return dict(n=n, ptr=ptr, t=t, G=G, S=np.maximum(S, 0.0), lo=np.asarray(lo, float), hi=np.asarray(hi, float), hinges=hinges)


def stack(fs):
    """the tables of several blocks of rows as one"""
    off = np.cumsum([0] + [f['n'] for f in fs]); k = np.cumsum([0] + [len(f['t']) for f in fs])
    cat = lambda key: np.concatenate([f[key] for f in fs])
    return dict(n=int(off[-1]), ptr=np.concatenate([f['ptr'][:-1] + d for f, d in zip(fs, k)] + [k[-1:]]).astype(np.int64), t=cat('t'), G=cat('G'), S=cat('S'),
                lo=cat('lo'), hi=cat('hi'), hinges=tuple(np.concatenate([f['hinges'][e] + (d if e == 0 else 0) for f, d in zip(fs, off)]) for e in range(5)))


def operator(A, Gd, Gu, vsel, other, bcol):
    """(A, T) with K = [A[vsel]; (Gd A + Gu)[other]; unit rows bcol] = T [A; I]: A on the voxels in use, T by rows"""
    n_vox, q = A.shape
    nv, no = len(vsel), len(other)
    D, U = Gd[other].tocsr(), Gu[other].tocsr()
    used = np.zeros(n_vox, bool)
    used[vsel] = True; used[D.indices] = True
    used &= np.diff(A.indptr) > 0
    vref = np.flatnonzero(used); nr = len(vref)
    pos = np.full(n_vox, -1, np.int64); pos[vref] = np.arange(nr)
    dc = D.tocoo(); hit = pos[dc.col] >= 0
    uc = U.tocoo()
    rows = np.concatenate([np.arange(nv), nv + dc.row[hit], nv + uc.row, nv + no + np.arange(len(bcol))])
    cols = np.concatenate([pos[vsel], pos[dc.col[hit]], nr + uc.col, nr + bcol])
    vals = np.concatenate([np.ones(nv), dc.data[hit], uc.data, np.ones(len(bcol))])
    T = sp.csr_matrix((vals, (rows, cols)), shape=(nv + no + len(bcol), nr + q))
    T.sort_indices()
    return Rows.of(A).select(rows=vref), T


def scaling(A, T, groups, nv):
    """Dr, Dc of the scaled operator Dr K Dc: square roots of the row and column sums of |K|, Dr uniform within every budget
    group"""
    nr, q = A.shape
    absA, absT = Rows(A.p, A.i, np.abs(A.v), A.shape), Rows.of(abs(T))
    r = np.sqrt(absT @ np.concatenate([absA @ np.ones(q), np.ones(q)]))
    t = absT.tdot(np.ones(T.shape[0]))
    c = np.sqrt(absA.tdot(t[:nr]) + t[nr:])
    Dr, Dc = 1.0 / np.where(r > 0, r, 1.0), 1.0 / np.where(c > 0, c, 1.0)
    for g in groups:
        rows = slice(g['rows'].start + nv, g['rows'].stop + nv)
        Dr[rows] = np.exp(np.log(Dr[rows]).mean())
    return Dr, Dc
