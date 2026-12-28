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

"""Assembly of the split form the first-order method iterates on, and its diagonal scaling."""
import cupy as cp
import numpy as np
import scipy.sparse as sp

from . import device
from .prox import PWQ


def assemble(s, memo=lambda name, inputs, make: make()):
    """the split form  min 1/2 u'Hu + c'u + sum_i f_i((K u)_i) + groups,  lb <= u <= ub,  of the structured form s
    (recovery.recover_structure): one row of K per voxel, holding the sum of the voxel's row functions, then the other
    rows; the slacks of max-type goals are eliminated into MaxGroup data"""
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
    # Gd A + Gu, on the device where possible; its row pointer now and some of its rows below
    rows_of_K = {}

    def full():
        if not rows_of_K:
            fast = device.product_sum(Gd, A, Gu)
            if fast is not None:
                rows_of_K.update(device=(fast[2], fast[1], fast[0], (m0, A.shape[1])), ptr=cp.asnumpy(fast[2]))
                del fast
                device.trim()
            else:
                K = (Gd @ A + Gu).tocsr()
                rows_of_K.update(host=K, ptr=K.indptr)
        return rows_of_K
    kptr = memo('row pointer of K', (A, Gd, Gu), lambda: full()['ptr'])
    empty = np.diff(kptr) == 0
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
    fv = PWQ(nv, np.concatenate([vpos[pv[rows_v]]] * 2), sg, t / g2, a * g2, b * g2 * g2, lo_v, hi_v)
    other = np.where(keep & ~to_vox & (~empty | ingroup))[0]
    no = len(other)
    sg, t, a, b = hinge(other)
    fo = PWQ(no, np.concatenate([np.arange(no)] * 2), sg, t, a, b, par['lo'][other], par['hi'][other])
    new_of = -np.ones(m0, np.int64); new_of[other] = np.arange(no)
    assert all((new_of[g['rows']] >= 0).all() for g in groups)
    for g in maxg:
        g['idx'] = new_of[g['rows']] + nv
        assert (new_of[g['rows']] >= 0).all()
    grp = [dict(g, rows=slice(int(new_of[g['rows'].start]), int(new_of[g['rows'].stop - 1]) + 1)) for g in groups]

    def stacked():
        k = full()
        if 'device' not in k:
            return sp.vstack([A[vsel], k['host'][other]]).tocsr()
        return device.vstack_rows([(device.arrays(A) + (A.shape,), vsel), (k['device'], other)], A.shape[1], lazy=True)
    K = memo('K', (A, Gd, Gu, vsel, other), stacked)
    rows_of_K.clear()
    # the constant of the rows dropped because their K row is empty, and the original structure for the final check
    rows = np.where(keep & empty & ~ingroup)[0]
    eu = np.where(np.isfinite(par['t_up'][rows]), np.maximum(-par['t_up'][rows], 0.0), 0.0)
    el = np.where(np.isfinite(par['t_lo'][rows]), np.maximum(par['t_lo'][rows], 0.0), 0.0)
    const = float((par['a_up'][rows] * eu + par['b_up'][rows] * eu * eu + par['a_lo'][rows] * el + par['b_lo'][rows] * el * el).sum())
    if device.shared(A) is None:
        device.share(A, device.to_device(A))  # the device copy of A, for the factored products (factored.scaled_on_device)
    return dict(K=K, H=H.tocsr(), c=c, lb=lb, ub=ub, fv=fv, fo=fo, nv=nv, no=no, groups=grp, q=q, const=const, maxg=maxg,
                factors=dict(A=A, vsel=vsel, other=other, Gd=Gd, Gu=Gu))       # K = [A[vsel]; (Gd A + Gu)[other]]


def _without_columns(M, cols):
    M = M.copy(); M.sort_indices()
    if cols:
        M.data[np.isin(M.indices, cols)] = 0.0
    M.eliminate_zeros()
    return M


def scaling(K, groups, nv):
    """Dr, Dc of the scaled operator Dr K Dc: square roots of the row and column sums of |K|, Dr uniform within every
    budget group"""
    sums = device.abs_sums(K)
    if sums is None:
        Ka = abs(K).tocsr()
        sums = np.asarray(Ka.sum(axis=1)).ravel(), np.asarray(Ka.sum(axis=0)).ravel()
    r, c = np.sqrt(sums[0]), np.sqrt(sums[1])
    Dr, Dc = 1.0 / np.where(r > 0, r, 1.0), 1.0 / np.where(c > 0, c, 1.0)
    for g in groups:
        rows = slice(g['rows'].start + nv, g['rows'].stop + nv)
        Dr[rows] = np.exp(np.log(Dr[rows]).mean())
    return Dr, Dc
