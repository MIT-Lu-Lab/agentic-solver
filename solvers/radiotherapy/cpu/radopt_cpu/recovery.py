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

"""The structured form of a problem (structure.py, native/structure.cpp) and the model of the solver, with the large matrices."""
import numpy as np
import scipy.sparse as sp

from .memo import Memo
from .native import lib, ptr
from .sparse import II, IP, Rows
from .structure import Structure


class Matrices:
    """G and Q of a problem, their native object and the recovery of the structure on them"""

    def __init__(self, p):
        self.G, self.Q = sp.csr_matrix(p.G), sp.csr_matrix(p.Q)
        self.m, self.n = self.G.shape
        self.rG = Rows.of(self.G)
        if not lib().ra_sorted(self.m, ptr(self.rG.p), ptr(self.rG.i)):
            self.G = self.G.copy(); self.G.sort_indices(); self.rG = Rows.of(self.G)
        self.rQ = Rows.of(self.Q)
        self.changed, self.version, self.core_version = None, 0, 0
        self.h = lib().ra_matrices_new(self.m, self.n, *self.rG.args(), *self.rQ.args())
        self.structure = Structure(self.h)

    def __del__(self):
        if getattr(self, 'h', None):
            self.structure = None
            lib().ra_matrices_free(self.h); self.h = None

    def dose_matrix(self, at, row, sign, column, q):
        """A: the rows sign[k] G[row[k]] on the primary columns, column[j] >= 0"""
        i, v = np.empty(int(at[-1]), II), np.empty(int(at[-1]))
        lib().ra_dose_rows(len(row), ptr(row), ptr(sign), ptr(column), *self.rG.args(), ptr(at), ptr(i), ptr(v))
        return Rows(at, i, v, (len(row), q))

    def core_hessian(self, cols):
        return self.rQ.select(rows=cols, cols=cols)

    def set_separable(self, cols, values):
        """new diagonal entries of Q in columns without other entries (positions of the entries are fixed)"""
        row, col = np.repeat(np.arange(self.n, dtype=II), np.diff(self.rQ.p)), self.rQ.i
        on, off = np.flatnonzero(row == col), (row != col) & (self.rQ.v != 0)
        if np.isin(cols, row[off]).any() or np.isin(cols, col[off]).any():
            raise ValueError('some of these variables have other entries in Q')
        pos = np.full(self.n, -1, IP)
        pos[col[on]] = on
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


def recover_structure(p, verbose=False, memo=None):
    """the structured form of the problem p (attributes Q, q, G, h, l, u, c); returns (s, rec).  memo: a Memo kept between calls with the
    same matrices and other vectors: every rule is applied again, the matrices are kept where they are the same"""
    memo = memo or Memo()
    D = memo('matrices', (p.G, p.Q), lambda: Matrices(p))
    s, rec = D.structure.recover(p, verbose)
    s['A'] = memo('A', (D, s['a'], s['q']), lambda: D.dose_matrix(*s['a'], s['q']))
    s['H'] = memo('H', (D, D.q_version(rec['ucols']), rec['ucols']), lambda: D.core_hessian(rec['ucols']))
    rec['matrices'] = D
    rec['stats'].update(nnzG=D.rG.nnz, nnzQ=D.rQ.nnz, nnzH=s['H'].nnz)
    return s, rec


def assemble(s, rec, memo):
    """the split form the solver iterates on (Structure.model) with its operator K = T [A; I] and H"""
    P = rec['matrices'].structure.model(s, s['H'].p)
    A = s['A']
    if len(P['vref']) < A.shape[0]:
        A = memo('A in use', (A, P['vref']), lambda: s['A'].select(rows=P['vref']))
    P['A'], P['H'] = A, s['H']
    P['T'] = memo('T', (A, P['T']), lambda: Rows(*P['T'], (len(P['T'][0]) - 1, A.shape[0] + s['q'])))
    return P


def set_separable(p, cols, values, memo):
    """writes diagonal entries of p.Q in columns without other entries"""
    memo('matrices', (p.G, p.Q), lambda: Matrices(p)).set_separable(cols, values)
