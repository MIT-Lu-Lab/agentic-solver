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

"""Sparse matrices by rows with the parallel products and selections of the native library."""
import numpy as np
import scipy.sparse as sp

from .native import lib, ptr

IP, II = np.int64, np.int32


class Rows:
    """a CSR matrix held as (ptr int64, idx int32, val float64)"""

    def __init__(self, p, i, v, shape):
        self.p, self.i, self.v = np.ascontiguousarray(p, IP), np.ascontiguousarray(i, II), np.ascontiguousarray(v, np.float64)
        self.shape = (int(shape[0]), int(shape[1]))
        self.nnz = len(self.v)
        self._t = None

    @classmethod
    def of(cls, M):
        M = M if sp.issparse(M) and M.format == 'csr' else sp.csr_matrix(M)
        return cls(M.indptr, M.indices, M.data, M.shape)

    def scipy(self):
        return sp.csr_matrix((self.v, self.i, self.p.astype(II) if self.nnz < 2 ** 31 - 1 else self.p), shape=self.shape)

    def args(self):
        return ptr(self.p), ptr(self.i), ptr(self.v)

    def __matmul__(self, x):
        x = np.ascontiguousarray(x, np.float64); y = np.empty(self.shape[0])
        lib().ra_mv(self.shape[0], self.shape[1], *self.args(), ptr(x), ptr(y))
        return y

    def tdot(self, x):
        """the transpose times x"""
        x = np.ascontiguousarray(x, np.float64); y = np.empty(self.shape[1])
        lib().ra_mtv(self.shape[0], self.shape[1], *self.args(), ptr(x), ptr(y))
        return y

    def transpose(self):
        """(transpose as Rows, positions of its entries in this matrix), formed once"""
        if self._t is None:
            m, n = self.shape
            p, i, k, v = np.empty(n + 1, IP), np.empty(self.nnz, II), np.empty(self.nnz, IP), np.empty(self.nnz)
            lib().ra_transpose(m, n, ptr(self.p), ptr(self.i), ptr(p), ptr(i), ptr(k))
            lib().ra_take(self.nnz, ptr(self.v), ptr(k), ptr(v))
            self._t = Rows(p, i, v, (n, m)), k
        return self._t

    def scaled(self, dl=None, dr=None):
        """diag(dl) M diag(dr)"""
        v = np.empty(self.nnz)
        lib().ra_scale(self.shape[0], *self.args(), ptr(dl), ptr(dr), ptr(v))
        return Rows(self.p, self.i, v, self.shape)

    def select(self, rows=None, cols=None, keep=None, drop=False):
        """the rows `rows` (all) and the columns `cols` (increasing; all), renumbered; the rows outside the mask keep are
        emptied, and with drop explicit zeros are removed"""
        nr = self.shape[0] if rows is None else len(rows)
        rows = None if rows is None else np.ascontiguousarray(rows, IP)
        cmap = None
        if cols is not None:
            cmap = np.full(self.shape[1], -1, II); cmap[cols] = np.arange(len(cols), dtype=II)
        keep = None if keep is None else np.ascontiguousarray(keep, np.int8)
        a = (nr, ptr(rows), *self.args(), ptr(cmap), ptr(keep), int(drop))
        p = np.empty(nr + 1, IP)
        lib().ra_select(*a, ptr(p), None, None)
        i, v = np.empty(int(p[-1]), II), np.empty(int(p[-1]))
        lib().ra_select(*a, ptr(p), ptr(i), ptr(v))
        return Rows(p, i, v, (nr, self.shape[1] if cols is None else len(cols)))

    # ---- what the grouping of rows into expressions needs ----
    @property
    def nz(self):
        return np.diff(self.p)

    def matvec(self, x):
        """the product with every row summed from left to right (the same numbers on every machine)"""
        x = np.ascontiguousarray(x, np.float64); y = np.empty(self.shape[0])
        lib().ra_row_sum(self.shape[0], *self.args(), ptr(x), ptr(y))
        return y

    def maxabs(self):
        y = np.empty(self.shape[0])
        lib().ra_row_maxabs(self.shape[0], ptr(self.p), ptr(self.v), ptr(y))
        return y

    def rows(self, r):
        return self.select(rows=r).scipy()


class ColumnSigns:
    """entries > 0 and < 0 of every column over the rows that are alive: counted once over all rows, the rows that have
    died since the last call are taken out again"""

    def __init__(self, D, npos, nneg):
        self.D, self.npos, self.nneg, self.counted = D, npos, nneg, np.ones(D.m, bool)

    def fresh(self):
        return ColumnSigns(self.D, self.npos.copy(), self.nneg.copy())

    def __call__(self, alive):
        dead = self.counted & ~alive
        if dead.any():
            a, b = self.D.signs(dead)
            self.npos -= a; self.nneg -= b
            self.counted &= alive
        return self.npos.copy(), self.nneg.copy()


class Matrices:
    """G and Q of a problem with the operations of the structure recovery"""

    def __init__(self, p):
        self.G, self.Q = sp.csr_matrix(p.G), sp.csr_matrix(p.Q)
        self.m, self.n = self.G.shape
        self.rG = Rows.of(self.G)
        if not lib().ra_sorted(self.m, ptr(self.rG.p), ptr(self.rG.i)):
            self.G = self.G.copy(); self.G.sort_indices(); self.rG = Rows.of(self.G)
        self.G.has_sorted_indices = True
        self.rQ = Rows.of(self.Q)
        row = np.repeat(np.arange(self.n, dtype=II), np.diff(self.rQ.p))
        self.q_on = np.flatnonzero(row == self.rQ.i)             # the diagonal entries
        self.changed, self.version, self.core_version = None, 0, 0

    def count(self, x):
        """per row the entries != 0 in the columns of the mask x"""
        x = np.ascontiguousarray(x, np.int8); y = np.empty(self.m, IP)
        lib().ra_row_count(self.m, *self.rG.args(), ptr(x), ptr(y))
        return y

    def signs(self, rows):
        rows = np.ascontiguousarray(rows, np.int8)
        a, b = np.empty(self.n, IP), np.empty(self.n, IP)
        lib().ra_col_signs(self.m, self.n, *self.rG.args(), ptr(rows), ptr(a), ptr(b))
        return a, b

    def count_t(self, rows):
        """per column the entries != 0 in the rows of the mask"""
        a, b = self.signs(rows)
        return a + b

    def column_signs(self):
        return ColumnSigns(self, *self.signs(np.ones(self.m, bool)))

    def matvec(self, x):
        return self.rG.matvec(x)

    def select(self, cols):
        return self.rG.select(cols=cols).scipy()

    def cols_keep(self, cols, alive):
        """G on the columns of the mask, and the same with the rows that are not alive emptied and zeros removed"""
        c = np.flatnonzero(cols)
        return self.rG.select(cols=c), self.rG.select(cols=c, keep=alive, drop=True)

    # ---- Q ----
    def q_offdiagonal(self):
        """entries of Q off the diagonal in the row and the column of every variable"""
        every = np.ones(self.n, np.int8); a, b = np.empty(self.n, IP), np.empty(self.n, IP)
        lib().ra_col_signs(self.n, self.n, *self.rQ.args(), ptr(every), ptr(a), ptr(b))
        r = np.empty(self.n, IP)
        lib().ra_row_count(self.n, *self.rQ.args(), ptr(every), ptr(r))
        return a + b + r - 2 * (self.q_diagonal() != 0)

    def q_diagonal(self):
        d = np.zeros(self.n)
        d[self.rQ.i[self.q_on]] = self.rQ.v[self.q_on]
        return d

    def set_separable(self, cols, values):
        """new diagonal entries of Q in columns without other entries (positions of the entries are fixed)"""
        pos = np.full(self.n, -1, IP)
        pos[self.rQ.i[self.q_on]] = self.q_on
        if (pos[cols] < 0).any():
            raise ValueError('Q has no stored diagonal entry in some of these columns')
        self.rQ.v[pos[cols]] = values
        self.Q.data[pos[cols]] = values
        self.changed = cols if self.changed is None else np.union1d(self.changed, cols)
        self.version += 1

    def q_version(self, cols):
        """a number that changes when an entry of Q[cols][:, cols] may have changed"""
        if self.changed is not None and np.isin(cols, self.changed).any():
            self.core_version = self.version
        return self.core_version

    def select_q(self, cols):
        return self.rQ.select(rows=cols, cols=cols).scipy()
