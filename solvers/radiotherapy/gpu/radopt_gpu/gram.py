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

"""Weighted Gram matrices S = A' diag(w) A of a sparse A as dense matrices on the GPU: clusters of similar rows compressed to
the union of their column supports, and row outer products (one thread per stored entry) for the other rows.

The rows are put in an order in which rows with similar column supports are neighbors (ordering.py), so a cluster of n_c
consecutive rows has a union support U of only a fraction of the q columns.
The cluster is stored as a dense n_c x |U| block; its part of S is a dense rank-k update of size |U| (SYRK on the
rows scaled by sqrt|w|, negative weights of an incremental update with alpha = -1) followed by one scatter of the
|U| x |U| triangle into S (the targets of one cluster are distinct, so no atomics).  The work is n_c |U|^2 / 2
multiply-adds per cluster against n_c q^2 / 2 for one dense block of all rows, and they run two to three orders of
magnitude faster than the scattered atomic additions of the outer-product kernel, which keeps the rows
below min_density.  Only the upper triangle is written unless mirror=True.
Clusters are used only where a cost model finds them faster; the updates run in native/gram.cu.
In an incremental update a cluster with only a few rows of nonzero weight costs more than their outer products (its
scatter does not shrink with the number of rows), so such rows go to the outer-product kernel: per cluster the
cheaper of the two by a cost model with the rates measured on the benchmark GPU (RATE_*).
"""
import cupy as cp
import numpy as np

from . import device
from .native import address, lib, ptr
from .ordering import similar_rows


class _Rows:
    """a sorted CSR matrix on the device with the row of every entry, for the outer products of native/gram.cu"""

    def __init__(self, ptr, idx, data, m):
        self.nnz = int(data.size)
        self.rowptr, self.col, self.val = ptr.astype(cp.int64), idx.astype(cp.int32), data.astype(cp.float64)
        self.rowidx = cp.repeat(cp.arange(m, dtype=cp.int32), cp.diff(self.rowptr))


def mirror_lower(S):
    lib().gr_mirror(S.shape[0], ptr(S))
    return S


# the cost model, with rates measured on an H100
RATE_SYRK = 4.5e13        # floating-point operations per second of the dense rank-k update
RATE_SCATTER = 8e10       # entries per second of the scatter of a cluster's triangle
T_LAUNCH = 2.5e-5         # seconds of overhead per cluster


def rate_atomic(q):
    """scattered atomic additions per second of the outer-product kernel: fewer when S is much larger than the cache"""
    return min(max(8e10 * 3000.0 / q, 3e10), 7e10)


def _whole(n, nu, q):
    """whether a cluster is better stored with all q columns: more to multiply, and nothing to scatter"""
    return n * (float(q) ** 2 - float(nu) ** 2) / RATE_SYRK < 0.5 * float(nu) ** 2 / RATE_SCATTER


class ClusterGram:
    def __init__(self, A, min_density=0.005, gain=5e-4, sizes=(512, 1024, 2048)):
        """A: CSR matrix on the device (device.py).  Rows below min_density always go to the outer-product kernel; the others too,
        unless the cost model finds clusters faster.  The rows are clustered in the given order or with similar rows together
        (ordering.py; a cluster then has a small union support), in clusters of one of the given sizes, whichever the cost model
        prefers.  gain: the seconds that clusters must save per full Gram matrix (they take some 10 to 100 ms to form)"""
        m, q = A.shape
        dp, di, dd = A.indptr.astype(cp.int64), A.indices, A.data
        nr_d = cp.diff(dp)
        nr = cp.asnumpy(nr_d)
        work = (nr.astype(float) ** 2) / 2
        sel = np.where(nr >= max(min_density * q, 1.0))[0]
        by_rows = work[sel].sum() / rate_atomic(q)
        if by_rows < gain:
            sel = np.zeros(0, np.int64)
        if len(sel):
            B = device.select(A, sel)
            col_d, row_d = B.indices, cp.repeat(cp.arange(len(sel), dtype=cp.int32), cp.diff(B.indptr))
            sel_r = sel[cp.asnumpy(similar_rows(B.indptr, B.indices, q, sizes))]
            del B
            where = np.full(m, -1, np.int64); where[sel] = np.arange(len(sel))

            def model_cost(s_, n_):
                pos = cp.asarray(where[s_])
                rank = cp.empty(len(s_), cp.int64); rank[pos] = cp.arange(len(s_))
                cid = rank[row_d] // n_; ncl = -(-len(s_) // n_)
                bm = cp.zeros(ncl * q, cp.int8); bm[cid * q + col_d] = 1
                u = bm.reshape(ncl, q).sum(axis=1, dtype=cp.float64)
                nn = cp.minimum(n_, len(s_) - cp.arange(ncl) * n_).astype(cp.float64)
                fl, sc = float((nn * u * u).sum()), float((0.5 * u * u).sum())
                return fl / RATE_SYRK + sc / RATE_SCATTER + ncl * T_LAUNCH
            cands = [(s_, n_) for s_ in (sel, sel_r) for n_ in sizes]
            costs = [model_cost(s_, n_) for s_, n_ in cands]
            sel, nc = cands[int(np.argmin(costs))]
            if min(costs) > by_rows - gain:
                sel = np.zeros(0, np.int64)
            del col_d, row_d
        self.q, self.nsel, self.clusters = q, len(sel), []
        if self.nsel:
            keep = np.ones(m, bool)
            keep[sel] = False
            keep_d = cp.asarray(keep)
            rows_all = cp.repeat(cp.arange(m, dtype=cp.int64), nr_d)
            ek = keep_d[rows_all]
            del rows_all
            rp = cp.zeros(m + 1, cp.int64); rp[1:] = cp.cumsum(nr_d * keep_d)
            self.sparse = _Rows(rp, di[ek], dd[ek], m)
            del ek
            B = device.select(A, sel)
            self.rowk = _Rows(B.indptr, B.indices, B.data, len(sel))
            del B
            ptr = np.concatenate([[0], np.cumsum(nr[sel])])
            col, val, rowidx = self.rowk.col, self.rowk.val, self.rowk.rowidx
            for i in range(0, self.nsel, nc):
                n = min(nc, self.nsel - i)
                p0, p1 = int(ptr[i]), int(ptr[i + n])
                mask = cp.zeros(q, cp.int32)
                mask[col[p0:p1]] = 1
                U = cp.flatnonzero(mask).astype(cp.int32)
                pos = cp.cumsum(mask) - 1
                nu = int(U.size)
                if _whole(n, nu, q):
                    U, pos, nu = None, cp.arange(q), q
                D = cp.zeros((n, nu))
                D[rowidx[p0:p1] - i, pos[col[p0:p1]]] = val[p0:p1]
                self.clusters.append((i, n, U, D))
            self.sel = cp.asarray(sel.astype(np.int32))
            self.work = work[sel]
        else:
            self.sparse = _Rows(dp, di, dd, m)
        self.nnz = A.nnz
        self._native()

    def _native(self):
        """the object of native/gram.cu; it refers to the arrays kept here"""
        host = lambda v, t: np.ascontiguousarray(np.asarray(v, t))
        G = (self.sparse, self.rowk if self.nsel else self.sparse)
        a = [host([n for _, n, _, _ in self.clusters], np.int32), host([D.shape[1] for *_, D in self.clusters], np.int32),
             host([address(U) for _, _, U, _ in self.clusters], np.uint64), host([address(D) for *_, D in self.clusters], np.uint64),
             host([g.nnz for g in G], np.int64), host([address(x) for g in G for x in (g.rowidx, g.rowptr, g.col, g.val)], np.uint64),
             host([rate_atomic(self.q), RATE_SYRK, RATE_SCATTER, T_LAUNCH], np.float64)]
        sel, work = (self.sel, host(self.work, np.float64)) if self.nsel else (None, np.zeros(1))
        self.h = lib().gr_new(self.q, self.nsel, ptr(sel), work.ctypes.data, len(self.clusters), *(x.ctypes.data for x in a))
        self.block = max([int(D.size) for *_, D in self.clusters], default=0)
        self.triangle = max([int(U.size) ** 2 for _, _, U, _ in self.clusters if U is not None], default=0)

    def __del__(self):
        if getattr(self, 'h', None):
            lib().gr_free(self.h); self.h = None

    def __call__(self, w, out=None, zero=True, mirror=True):
        """S (+)= A' diag(w) A.  zero=False adds into `out`; mirror=False leaves one triangle stale."""
        q = self.q
        S = cp.zeros((q, q)) if out is None else out
        if out is not None and zero:
            S.fill(0.0)
        w = cp.ascontiguousarray(cp.asarray(w, dtype=cp.float64))
        R, T = cp.empty(self.block), cp.empty(self.triangle)
        lib().gr_add(self.h, ptr(w), ptr(S), ptr(R), ptr(T))
        if mirror:
            mirror_lower(S)
        return S


class FoldedGram:
    """The same for the operator K = T [A; I] of the solver.  Rows of K that are multiples of one row of A, without entries on u, have one
    outer product up to a factor: they share a row here, with their weights summed.  That is up to 60 % less work."""

    def __init__(self, K, T, nr, **options):
        """K, T: on the device; the columns of T below nr are the rows of A"""
        p, i, v = (cp.asnumpy(a) for a in (T.indptr, T.indices, T.data))
        m = len(p) - 1
        one = np.flatnonzero(np.diff(p) == 1)
        one = one[i[p[one]] < nr]
        _, first, which = np.unique(i[p[one]], return_index=True, return_inverse=True)
        like = one[first][which]                                    # the first row with the same row of A
        keep = np.ones(m, bool); keep[one] = False; keep[like] = True
        self.n = int(keep.sum())
        self.to = None
        if self.n < m:
            to, f = np.cumsum(keep) - 1, np.ones(m)
            to[one], f[one] = to[like], (v[p[one]] / v[p[like]]) ** 2
            self.to, self.factor = cp.asarray(to), cp.asarray(f)
            K = device.select(K, np.flatnonzero(keep))
        self.gram = ClusterGram(K, **options)

    def weights(self, w):
        """the weights of the rows here from those of the rows of K"""
        return w if self.to is None else cp.bincount(self.to, weights=self.factor * w, minlength=self.n)

    def add(self, w, out, zero):
        """out (+)= K' diag K for folded weights, one triangle"""
        self.gram(w, out=out, zero=zero, mirror=False)

    def __call__(self, w):
        return self.gram(self.weights(w))
