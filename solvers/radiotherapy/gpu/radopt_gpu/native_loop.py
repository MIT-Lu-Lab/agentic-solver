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

"""The iteration as native code (native/loop.cu) on device arrays, with the Cholesky factorization and the solves."""
import ctypes

import cupy as cp
import numpy as np

from .native import lib, ptr

BE = 256                         # rows per block of the group kernels, as in dual_step.inc


def block_table(ptr):
    """blocks of BE consecutive rows of one group: first and last position, group, and the range of blocks of each group"""
    p = cp.asnumpy(ptr).astype(np.int64)
    k0, k1, bg, gp = [], [], [], [0]
    for g in range(len(p) - 1):
        a = np.arange(p[g], p[g + 1], BE, dtype=np.int64)
        k0.append(a); k1.append(np.minimum(a + BE, p[g + 1])); bg.append(np.full(a.size, g, np.int32)); gp.append(gp[-1] + a.size)
    k0, k1, bg = np.concatenate(k0), np.concatenate(k1), np.concatenate(bg)
    return int(k0.size), cp.asarray(k0), cp.asarray(k1), cp.asarray(bg), cp.asarray(np.array(gp, np.int64)), cp.zeros(2 * max(1, k0.size))


class Budget:
    """The groups {r <= cap, sum vol (r - t)_+ <= L} of rows of K: g as the model gives them (Structure.model), the rows shifted by offset"""

    def __init__(self, g, offset):
        size = np.diff(g['ptr'])
        self.ng = len(size)
        gid = np.repeat(np.arange(self.ng), size)
        idx = np.arange(len(gid)) + (g['start'] + offset - g['ptr'][:-1])[gid]
        self.ptr, self.gid, self.idx = (cp.asarray(a) for a in (g['ptr'], gid, idx))
        self.vol, self.t, self.cap, self.L = (cp.asarray(a) for a in (g['vol'], g['t'][gid], g['cap'][gid], g['L']))
        self.lam = cp.zeros(max(self.ng, 1))        # the multipliers of the last prox


class MaxGroup:
    """The groups with the function c max(0, max_i s_i (r_i - b_i))"""

    def __init__(self, g):
        self.ng, self.var = len(g['c']), cp.asarray(g['var'])
        self.ptr, self.idx, self.s, self.b, self.c = (cp.asarray(g[k]) for k in ('ptr', 'idx', 's', 'b', 'c'))
        self.gid = cp.asarray(np.repeat(np.arange(self.ng), np.diff(g['ptr'])))
        self.th = cp.zeros(max(self.ng, 1))

    def excess(self, r):
        """the slack value max(0, max_i s_i (r_i - b_i)) of every group"""
        e = cp.zeros(self.ng)
        lib().ra_scatter_max(self.gid.size, ptr(self.gid), ptr(cp.ascontiguousarray(self.s * (r - self.b))), ptr(e))
        return e


class Span:
    """The groups with the function c max(0, max(least, max_i e_i) - min(most, min_i e_i) - l), e = s (r - b), l the last e of the group"""

    def __init__(self, g, offset):
        size, end = np.diff(g['ptr']), g['ptr'][1:] - 1
        self.ng = len(size)
        gid = np.repeat(np.arange(self.ng), size)
        idx = np.arange(len(gid)) + (g['start'] + offset - g['ptr'][:-1])[gid]
        self.ptr, self.gid, self.idx, self.last = (cp.asarray(a) for a in (g['ptr'], gid, idx, end))
        self.s, self.b, self.c, self.least, self.most = (cp.asarray(g[k]) for k in ('s', 'b', 'c', 'least', 'most'))
        self.th = cp.zeros(max(self.ng, 1))

    def levels(self, r):
        """(the largest e, the smallest, the limit l) of every group"""
        e = self.s * (r - self.b)
        l, hi, lo = e[self.last], self.least.copy(), -self.most
        e[self.last] = e[self.ptr[:-1]]
        lib().ra_scatter_max(e.size, ptr(self.gid), ptr(e), ptr(hi))
        lib().ra_scatter_max(e.size, ptr(self.gid), ptr(-e), ptr(lo))
        return hi, -lo, l


class Loop:
    """K, Kt, H: the scaled matrices, H0: H itself; c, c0: the scaled and the given linear term; f: the row functions of the model;
    memory, rho: Anderson acceleration and over-relaxation; tuned: a dict of the caller that keeps the measured choice of kernels"""

    def __init__(self, K, Kt, H, H0, c, c0, Dr, Dc, f, bud, mxg, spn, memory, rho, tuned):
        L = lib()
        self.tuned = tuned
        m, q = K.shape
        self.m, self.q, self.Dr, self.Dr2, self.bud, self.mxg, self.spn = m, q, Dr, Dr * Dr, bud, mxg, spn
        self.h = L.ml_create(q, m, memory, rho, 1.0)
        for which, M in enumerate((K, Kt, H)):
            L.ml_matrix(self.h, which, *M.shape, M.nnz, ptr(M.indptr), ptr(M.indices), ptr(M.data))
        self.tables = [cp.asarray(f[k]) for k in ('ptr', 't', 'G', 'S', 'lo', 'hi')]
        L.ml_functions(self.h, ptr(c), *(ptr(a) for a in self.tables))
        self.ut, self.yt, self.vt, self.w, self.z = cp.zeros(q), cp.zeros(m), cp.zeros(m), cp.zeros(m), cp.zeros(m)      # the last step
        L.ml_out(self.h, *(ptr(a) for a in (self.ut, self.yt, self.vt, self.w, self.z)))
        self.keep = [K, Kt, H, H0, c, c0, Dc]
        for g, data, setup in ((bud, 'idx vol t cap L', L.ml_budget), (mxg, 'idx s b c', L.ml_maxg)):
            if g.ng:
                blocks = block_table(g.ptr)
                a = [g.ptr, *(getattr(g, k) for k in data.split()), cp.zeros(g.ng), cp.zeros(g.ng, cp.int32)]      # with the multipliers of the steps
                setup(self.h, g.ng, *(ptr(x) for x in a), blocks[0], *(ptr(x) for x in blocks[1:]))
                self.keep += a + list(blocks[1:])
        if spn.ng:
            self.span_th = cp.zeros(spn.ng)                  # the multipliers of the steps
            L.ml_span(self.h, spn.ng, *(ptr(a) for a in (spn.ptr, spn.idx, spn.s, spn.b, spn.c, spn.least, spn.most, self.span_th)))
        L.ml_finish(self.h)
        for which, M in enumerate((K, Kt, H)):          # after the work buffer of the library products exists
            self.choose(which, M.nnz)
        self.nnz = K.nnz
        hinges = [cp.asarray(a) for a in f['hinges']]
        lam, th, count = bud.lam, mxg.th, cp.zeros(max(bud.ng, mxg.ng, 1), cp.int32)
        self.keep += [hinges, count]
        L.ml_kkt_setup(self.h, H0.nnz, *(ptr(a) for a in (H0.indptr, H0.indices, H0.data, Dc, Dr, c0)), hinges[0].size, *(ptr(a) for a in hinges),
                       ptr(lam), ptr(th), ptr(spn.th), ptr(count))
        self.out = (ctypes.c_double * 9)()

    def __del__(self):
        if getattr(self, 'h', None):
            lib().ml_destroy(self.h); self.h = None

    def choose(self, which, nnz):
        """the product of a matrix: the fastest of the library routine and two kernels, as measured here"""
        if which in self.tuned:
            lib().ml_spmv_mode(self.h, which, self.tuned[which])
        else:
            self.tuned[which] = lib().ml_spmv_tune(self.h, which, 8 if nnz < 2e7 else 4)

    def factored(self, A, At, T, Tt):
        """products with K and K' through K = T [A; I] from here on, where that is faster"""
        L, nr = lib(), A.shape[0]
        long = [cp.flatnonzero(cp.diff(M.indptr) > 32).astype(cp.int32) for M in (T, Tt)]     # TLONG of the kernels
        self.keep += [A, At, T, Tt, *long]
        L.ml_factored(self.h, nr, A.nnz, *(ptr(a) for M in (A, At, T, Tt) for a in (M.indptr, M.indices, M.data)), long[0].size, ptr(long[0]), long[1].size, ptr(long[1]))
        for which, M in ((3, A), (4, At)):
            self.choose(which, M.nnz)
        if 'factored' in self.tuned:
            L.ml_fact_use(self.h, self.tuned['factored'])
            return
        self.tuned['factored'] = L.ml_fact_tune(self.h, 8 if self.nnz < 2e7 else 4)
        err = (ctypes.c_double * 6)()
        L.ml_fact_bench(self.h, 1, err)
        assert max(err[4], err[5]) < 1e-10, 'the factored products disagree with K'

    def kkt(self):
        """max |g|, max |K'yh|, max |H u|, max |r - z|, max |r|, u'H u, c'u, yh'z, f(z) at the last step"""
        lib().ml_kkt(self.h, self.out)
        return tuple(self.out)

    def prox(self, w, curvature=False):
        """argmin f(r) + 1/2 |r - w|^2 in the original row units, and the curvature of f there (-1 at a kink)"""
        z, cv = cp.empty(self.m), cp.empty(self.m) if curvature else None
        lib().ml_prox(self.h, ptr(w), ptr(z), ptr(cv))
        return (z, cv) if curvature else z

    def product(self, which, x):
        """K x (0), K' x (1), H x (2) with the scaled matrices"""
        y = cp.empty(self.m if which == 0 else self.q)
        lib().ml_product(self.h, which, ptr(cp.ascontiguousarray(x)), ptr(y))
        return y

    def factor(self, s, S, om, blk=2048, single=4096):
        """the weights s and the metric S (C order, its upper triangle is read); S is overwritten by the factor and kept by this
        object.  The shifts of the budget rows are relative to the scale om of the weights"""
        L = lib()
        self.weights = s, s * self.Dr, s * self.Dr2, cp.sqrt(s), S
        if self.bud.ng:
            self.shift = self.bud.vol * (om / s[self.bud.idx])
            L.ml_budget_shift(self.h, ptr(self.shift))
        L.ml_weights(self.h, *(ptr(a) for a in self.weights[:4]))
        info = L.ml_factor(self.h, ptr(S), blk, single)
        if info:
            raise np.linalg.LinAlgError('the matrix of the metric is not positive definite (info %d)' % info)
        L.ml_round32(self.h)                 # the solves use the factor rounded to single precision

    def point(self, u, y, v):
        lib().ml_point(self.h, ptr(u), ptr(y), ptr(v))

    def step(self):
        lib().ml_step(self.h)

    def anderson(self):
        lib().ml_anderson(self.h)
