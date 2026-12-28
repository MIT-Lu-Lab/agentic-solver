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

"""The matrix K of the structured problem as a product, K = T [A_r; I].

A row of K is either a voxel row of the dose matrix A or a multiple of one plus a few entries on u (a constraint on the
dose of that voxel, possibly with an auxiliary variable); a voxel that carries several terms has its row of A in K
several times.  A_r holds every voxel row once (n_r x q) and T (m x (n_r + q)) has, per row of K, the multiple of the
voxel row (a column below n_r) and the entries on u (a column n_r + j).  K u = T [A_r u; u] reads the entries of A once,
K'y = A_r'(T'y)[:n_r] + (T'y)[n_r:] as well; the rows of K that are sums over several voxels (a handful) stay assembled
in the u part of T.
"""
import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import scipy.sparse as sp

from . import device


class Rows:
    """A_r of split(..., form=False) unformed: its shape, its number of entries and the rows of A it selects"""
    def __init__(self, shape, nnz, vref):
        self.shape, self.nnz, self.vref = shape, nnz, vref


def split(P, B=None, form=True):
    """A_r and T of the K of model.assemble (P['factors']); B: columns of unit rows appended to K (the bounds of u as rows).
    form=False: A_r as a Rows (for scaled_on_device, which selects the rows on the device)"""
    f = P['factors']
    A, vsel, other, Gd, Gu = f['A'].tocsr(), f['vsel'], f['other'], f['Gd'], f['Gu']
    n_vox, q = A.shape
    nv, no = len(vsel), len(other)
    Gdo, Guo = Gd[other].tocsr(), Gu[other].tocsr()
    nd = np.diff(Gdo.indptr)
    one = nd == 1
    pv, pg = Gdo.indices[np.repeat(one, nd)], Gdo.data[np.repeat(one, nd)]
    hit = np.diff(A.indptr)[pv] > 0
    used = np.zeros(n_vox, bool)
    used[vsel] = True; used[pv[hit]] = True
    vref = np.where(used)[0]
    nr = len(vref)
    pos = np.full(n_vox, -1, np.int64); pos[vref] = np.arange(nr)
    A_r = A[vref].tocsr() if form else Rows((nr, q), int(np.diff(A.indptr)[vref].sum()), vref)
    rows = np.concatenate([np.arange(nv), nv + np.where(one)[0][hit]])
    cols = np.concatenate([pos[vsel], pos[pv[hit]]])
    vals = np.concatenate([np.ones(nv), pg[hit]])
    D = Guo
    many = np.where(nd > 1)[0]
    if len(many):                            # a row over several voxels: assembled
        D = (D + sp.csr_matrix((np.ones(len(many)), (many, many)), shape=(no, no)) @ device.times_rows(Gdo, A)).tocsr()
    blocks = [sp.csr_matrix((nv, q)), D]
    if B is not None and len(B):
        blocks.append(sp.csr_matrix((np.ones(len(B)), (np.arange(len(B)), B)), shape=(len(B), q)))
    D = sp.vstack(blocks).tocsr()
    T = sp.hstack([sp.csr_matrix((vals, (rows, cols)), shape=(D.shape[0], nr)), D]).tocsr()
    T.sum_duplicates(); T.sort_indices()
    return A_r, T


def scaled(A_r, T, Dr, Dc):
    """the pieces of Dr K Dc: A_r Dc and Dr T diag(1, Dc)"""
    nr = A_r.shape[0]
    Ac = A_r.copy(); Ac.data *= Dc[Ac.indices]
    Ts = T.copy(); Ts.data *= np.concatenate([np.ones(nr), Dc])[Ts.indices] * np.repeat(Dr, np.diff(Ts.indptr))
    return Ac, Ts


def scaled_on_device(P, R, T, Dr, Dc):
    """csp.csr_matrix of each of scaled(split(P, B)...): the device matrices (A_r Dc, Dr T diag(1, Dc)) with the very
    arrays, the rows of A selected and both scaled on the device (each product one rounding, as numpy's); R and T as
    split(P, B, form=False) gives them.  None if the device copy of P['factors']['A'] is not at hand (device.shared)."""
    f = P['factors']
    A = f['A']
    Ad = device.shared(A)
    if Ad is None or not (device.is_lazy(A) or sp.isspmatrix_csr(A) and Ad.indices.dtype == A.indices.dtype):
        return None
    vref = R.vref
    nr = len(vref)
    data, idx, ptr, shape = device.select(Ad.indptr, Ad.indices, Ad.data, A.shape, rows=vref, cols=None, host=False)
    Dcg = cp.asarray(Dc)
    Acg = csp.csr_matrix((data * Dcg[idx], idx, ptr.astype(Ad.indptr.dtype)), shape=shape)
    tp, ti, td = device.arrays(T)
    device.forget(T)
    w = cp.concatenate([cp.ones(nr), Dcg])[ti] * cp.repeat(cp.asarray(Dr), cp.diff(tp))
    Tg = csp.csr_matrix((td * w, ti, tp), shape=T.shape)
    return Acg, Tg


def pieces(P, bounds, Dr, Dc, nnz):
    """A_r, A_r', T, T' of the scaled K on the device, or None where that reads no clearly fewer than the nnz entries of K;
    bounds: columns of the unit rows appended to K, or None"""
    R, T = split(P, bounds, form=False)
    if R.nnz + T.nnz >= 0.9 * nnz:
        return None
    r = scaled_on_device(P, R, T, Dr, Dc)
    Ac, Ts = r if r is not None else (csp.csr_matrix(M) for M in scaled(split(P, bounds)[0], T, Dr, Dc))
    out = Ac, Ac.T.tocsr(), Ts, Ts.T.tocsr()
    for M in out:
        M.sum_duplicates()
    return out
