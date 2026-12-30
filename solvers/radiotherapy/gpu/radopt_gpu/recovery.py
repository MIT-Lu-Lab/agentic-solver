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

"""The structured form of a problem (structure.py, native/structure.cpp) and the model of the solver, with the large matrices on the device."""
import cupy as cp
import numpy as np
import scipy.sparse as sp

from . import device
from .memo import Memo
from .native import lib, ptr
from .structure import Structure


class Matrices:
    """G and Q of a problem on the device, their native object and the recovery of the structure on them"""

    def __init__(self, p):
        if getattr(p, 'on_device', None) is not None:
            G, Q = p.on_device['G'], p.on_device['Q']
        else:
            G, Q = sp.csr_matrix(p.G), sp.csr_matrix(p.Q)
        self.G, self.Q = device.to_device(G), device.to_device(Q)
        self.m, self.n = self.G.shape
        self.changed, self.version, self.core_version = None, 0, 0
        self.h = lib().ra_matrices_new(self.m, self.n, *(ptr(a) for M in (self.G, self.Q) for a in (M.indptr, M.indices, M.data)))
        self.structure = Structure(self.h)

    def __del__(self):
        if getattr(self, 'h', None):
            self.structure = None
            lib().ra_matrices_free(self.h); self.h = None

    def dose_matrix(self, at, row, sign, column, q):
        """A: the rows sign[k] G[row[k]] on the primary columns, column[j] >= 0"""
        G, p = self.G, cp.asarray(at.astype(np.int32))
        i, v = cp.empty(int(at[-1]), cp.int32), cp.empty(int(at[-1]))
        lib().ra_dose_rows(len(row), *(ptr(a) for a in (cp.asarray(row), cp.asarray(sign), cp.asarray(column), G.indptr, G.indices, G.data, p, i, v)))
        return device.csr(v, i, p, (len(row), q))

    def core_hessian(self, cols):
        return device.select(self.Q, cols, cols)

    def set_separable(self, cols, values):
        """new diagonal entries of Q in columns without other entries (positions of the entries are fixed)"""
        Q, at = self.Q, cp.asarray(cols)
        row = cp.repeat(cp.arange(self.n, dtype=cp.int32), cp.diff(Q.indptr))
        on, off = cp.flatnonzero(row == Q.indices), (row != Q.indices) & (Q.data != 0)
        other = cp.zeros(self.n, bool); other[row[off]] = True; other[Q.indices[off]] = True
        if bool(other[at].any()):
            raise ValueError('some of these variables have other entries in Q')
        pos = cp.full(self.n, -1, cp.int64); pos[row[on]] = on
        if bool((pos[at] < 0).any()):
            raise ValueError('Q has no stored diagonal entry in some of these columns')
        Q.data[pos[at]] = cp.asarray(values)
        self.changed = cols if self.changed is None else np.union1d(self.changed, cols)
        self.version += 1

    def q_version(self, cols):
        """a number that changes when an entry of Q[cols][:, cols] may have changed"""
        if self.changed is not None and np.isin(cols, self.changed).any():
            self.core_version = self.version
        return self.core_version


def _identity(p):
    """the matrices of p as objects that memo compares"""
    d = getattr(p, 'on_device', None)
    return (d['G'], d['Q']) if d is not None else (p.G, p.Q)


def recover_structure(p, verbose=False, memo=None):
    """the structured form of the problem p (attributes Q, q, G, h, l, u, c); returns (s, rec).  memo: a Memo kept between calls with the
    same matrices and other vectors: every rule is applied again, the matrices are kept where they are the same"""
    memo = memo or Memo()
    D = memo('matrices', _identity(p), lambda: Matrices(p))
    s, rec = D.structure.recover(p, verbose)
    s['A'] = memo('A', (D, s['a'], s['q']), lambda: D.dose_matrix(*s['a'], s['q']))
    s['H'] = memo('H', (D, D.q_version(rec['ucols']), rec['ucols']), lambda: D.core_hessian(rec['ucols']))
    rec['matrices'] = D
    rec['stats'].update(nnzG=D.G.nnz, nnzQ=D.Q.nnz, nnzH=s['H'].nnz)
    return s, rec


def assemble(s, rec, memo):
    """the split form the solver iterates on (Structure.model) with H and the factors A and T of its operator K = T [A; I]"""
    P = rec['matrices'].structure.model(s, cp.asnumpy(s['H'].indptr))
    A = s['A']
    if len(P['vref']) < A.shape[0]:
        A = memo('A in use', (A, P['vref']), lambda: device.select(s['A'], P['vref']))
    P['A'], P['H'], rows = A, s['H'], P['T']
    P['T'] = memo('T', (A, rows), lambda: _operator_rows(*rows, A.shape[0] + s['q']))
    return P


def _operator_rows(p, i, v, n):
    return device.csr(cp.asarray(v), cp.asarray(i), cp.asarray(p.astype(np.int32)), (len(p) - 1, n))


def operator_product(T, A):
    """K = T [A; I]"""
    m, (nr, q) = T.shape[0], A.shape
    args = m, ptr(T.indptr), ptr(T.indices), ptr(T.data), nr, ptr(A.indptr), ptr(A.indices), ptr(A.data)
    count = cp.empty(m, cp.int32)
    lib().ra_operator_rows(*args, ptr(count), None, None, None)
    p = device.pointer(count)
    n = int(p[-1])
    i, v = cp.empty(n, cp.int32), cp.empty(n)
    lib().ra_operator_rows(*args, None, ptr(p), ptr(i), ptr(v))
    return device.csr(v, i, p, (m, q))


def set_separable(p, cols, values, memo):
    """writes diagonal entries of p.Q in columns without other entries, on the device and on the host"""
    memo('matrices', _identity(p), lambda: Matrices(p)).set_separable(cols, values)
    if getattr(p, 'on_device', None) is not None:
        p.on_host.pop('Q', None)                             # fetched again when it is needed
    else:
        p.Q[cols, cols] = values
