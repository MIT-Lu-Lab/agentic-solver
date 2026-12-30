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
        if isinstance(M, cls):
            return M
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

    def tdot(self, x, squares=False):
        """the transpose times x; with squares that of the squared entries"""
        x = np.ascontiguousarray(x, np.float64); y = np.empty(self.shape[1])
        (lib().ra_mtv_squares if squares else lib().ra_mtv)(self.shape[0], self.shape[1], *self.args(), ptr(x), ptr(y))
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
