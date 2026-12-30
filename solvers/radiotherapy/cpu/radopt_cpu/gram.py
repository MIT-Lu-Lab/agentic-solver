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

"""The Gram matrix K' diag(w) K of the operator K = T [A; I] as a dense matrix, and Cholesky factors.

A row of K with one row a_v of A and a few entries b on u contributes  w (g a_v + b)(g a_v + b)' = w g^2 a_v a_v' + w g (a_v b' +
b a_v') + w b b'.  The first part is a Gram matrix of A with the weights summed by voxel; it is the expensive one, formed by
clusters of rows (native/core.c) and kept, so that a change of the weights only updates the voxels it touches.  The other two
are formed anew every time.  The few rows over several voxels (mean doses) are dense rows."""
import numpy as np
import scipy.sparse as sp

from . import native
from .native import lib, ptr
from .sparse import Rows

MIN_DENSITY = 0.005              # rows of A below this density are not clustered
CLUSTER = 512                    # rows per cluster
BLOCKS = 48                      # column blocks of the order in which rows are clustered


def similar_rows(A):
    """the denser rows of A in an order in which neighbors have similar columns"""
    m, q = A.shape
    order = np.empty(m, np.int64)
    n = lib().ra_similar_rows(m, q, ptr(A.p), ptr(A.i), max(MIN_DENSITY * q, 1.0), max(1, -(-q // BLOCKS)), ptr(order))
    return order[:n]


class VoxelGram:
    """S += A' diag(w) A, lower triangle by columns"""

    def __init__(self, A):
        self.A, (self.At, self.pos) = A, A.transpose()
        order = similar_rows(A)
        self.h = lib().ra_gram_new(*A.shape, *A.args(), ptr(self.At.p), ptr(self.At.i), ptr(self.pos), len(order), ptr(order), CLUSTER)

    def add(self, w, S):
        lib().ra_gram_add(self.h, ptr(np.ascontiguousarray(w)), ptr(S))

    def __del__(self):
        if getattr(self, 'h', None):
            lib().ra_gram_free(self.h); self.h = None


class Remainder:
    """the parts of K' diag(w) K other than the Gram matrix of A; K = T [A; I]"""

    def __init__(self, A, T):
        nr, q = A.shape
        self.A, self.q = A, q
        V, U = T[:, :nr].tocsr(), T[:, nr:].tocsr()
        self.single = np.flatnonzero(np.diff(V.indptr))       # a row has at most one entry on the voxels
        self.vox, self.g = V[self.single].indices.astype(np.int64), V[self.single].data
        self.nr = nr
        self.to_voxel = Rows.of(sp.csr_matrix((self.g ** 2, (self.vox, self.single)), shape=(nr, T.shape[0])))
        # b b': every pair of entries of a row, summed by position
        nu = np.diff(U.indptr)
        r1 = np.repeat(np.arange(len(nu)), nu * nu)
        base = np.repeat(U.indptr[:-1], nu * nu); size = np.repeat(nu, nu * nu)
        inner = np.arange(len(r1)) - np.repeat(np.concatenate([[0], np.cumsum(nu * nu)[:-1]]), nu * nu)
        k1, k2 = base + inner // np.maximum(size, 1), base + inner % np.maximum(size, 1)
        i, j = U.indices[k1].astype(np.int64), U.indices[k2].astype(np.int64)
        low = i >= j
        at, inv = np.unique(j[low] * q + i[low], return_inverse=True)
        self.pair_at = at
        self.pairs = Rows.of(sp.csr_matrix((U.data[k1[low]] * U.data[k2[low]], (inv, r1[low])), shape=(len(at), len(nu))))
        # a b' of the rows with one voxel and entries on u
        B = U[self.single].tocoo()
        self.cols, slot = np.unique(B.col, return_inverse=True)
        self.cross = None
        if len(self.cols):
            # column k of Y: per voxel the sum of w g b over the rows; Y' stored by (column, voxel)
            self.cross = Rows.of(sp.csr_matrix((self.g[B.row] * B.data, (slot * nr + self.vox[B.row], self.single[B.row])), shape=(len(self.cols) * nr, T.shape[0])))

    def by_voxel(self, w):
        """the weights of the rows summed by voxel, for VoxelGram"""
        return self.to_voxel @ w

    def add(self, w, S):
        """adds the other parts to the lower triangle of S (by columns)"""
        q, F = self.q, S.reshape(-1)
        F[self.pair_at] += self.pairs @ w
        if self.cross is not None:
            Y = (self.cross @ w).reshape(len(self.cols), self.nr)
            At = self.A.transpose()[0]
            for c, y in zip(self.cols, Y):
                x = At @ y
                F[c * q + c:(c + 1) * q] += x[c:]                # column c
                F[np.arange(c + 1) * q + c] += x[:c + 1]         # row c


class Cholesky:
    """S = L L' in place, in the precision of S; solves by block substitution in the precision of the factor"""

    def __init__(self, q):
        self.q, self.h = q, lib().ra_chol_new(q)

    def factor(self, S):
        native.BLAS.threads(native.BLAS.all)
        try:
            info = lib().ra_chols(self.h, ptr(S)) if S.dtype == np.float32 else lib().ra_chol(self.h, ptr(S))
        finally:
            native.BLAS.threads(1)
        self.S = S
        return info

    def __call__(self, b):
        b = np.ascontiguousarray(b, np.float64); x = np.empty(self.q)
        lib().ra_solve(self.h, ptr(b), ptr(x))
        return x

    def __del__(self):
        if getattr(self, 'h', None):
            lib().ra_chol_free(self.h); self.h = None
