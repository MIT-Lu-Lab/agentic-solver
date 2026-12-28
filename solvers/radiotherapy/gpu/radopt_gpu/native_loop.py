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

"""The iteration as native code (native/loop.cu), called through ctypes, with the Cholesky factorization and the solves.

The library works on device arrays owned by CuPy; it is built with nvcc on first use, for the GPU at hand, into the
directory RADOPT_GPU_BUILD (default: ~/.cache/radopt_gpu).
"""
import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import cupy as cp
import numpy as np

_SRC = Path(__file__).resolve().parent / 'native'
_LIB = None


def _build():
    """path of the shared library, compiled if the one for these sources and this GPU does not exist yet"""
    files = [_SRC / 'loop.cu', _SRC / 'gram.cu', _SRC / 'dual_step.inc']
    arch = cp.cuda.Device().compute_capability
    tag = hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()[:12]
    out = Path(os.environ.get('RADOPT_GPU_BUILD') or Path.home() / '.cache' / 'radopt_gpu')
    lib = out / ('libloop_sm%s_%s.so' % (arch, tag))
    if not lib.exists():
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / ('%s.%d.tmp' % (lib.name, os.getpid()))
        cmd = [os.environ.get('NVCC', 'nvcc'), '-O3', '-arch=sm_%s' % arch, '-shared', '-Xcompiler', '-fPIC', '-o', str(tmp), *(str(f) for f in files[:2]),
               '-lcublas', '-lcusparse', '-lcusolver']
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError('nvcc was not found: put the CUDA toolkit on PATH or set NVCC') from None
        if r.returncode:
            raise RuntimeError('the native library did not compile:\n' + ' '.join(cmd) + '\n' + r.stderr[-4000:])
        os.replace(tmp, lib)
    return lib


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    L = ctypes.CDLL(str(_build()))
    P, I, D, LL = ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_longlong
    sig = dict(
        ml_create=(P, [I, I, I, D, D]),
        ml_matrix=(None, [P, I, I, I, LL, P, P, P]),
        ml_vectors=(None, [P, P, P, P]),
        ml_out=(None, [P, P, P, P, P, P]),
        ml_set=(None, [P, I, I, LL, P, P, P, P, P]),
        ml_budget=(None, [P, I, P, P, P, P, P, P, P, P, I, P, P, P, P, P]),
        ml_maxg=(None, [P, I, P, P, P, P, P, P, P, I, P, P, P, P, P]),
        ml_finish=(None, [P]),
        ml_weights=(None, [P, P, P, P, P]),
        ml_budget_shift=(None, [P, P]),
        ml_point=(None, [P, P, P, P]),
        ml_step=(None, [P]),
        ml_anderson=(None, [P]),
        ml_kkt_setup=(None, [P, LL, P, P, P, P, P, P, P, P, P, LL, P, P, P, P, P, P, P, P]),
        ml_kkt=(None, [P, ctypes.POINTER(D)]),
        ml_spmv_mode=(None, [P, I, I]),
        ml_factor=(I, [P, P, I, I]),
        ml_round32=(None, [P]),
        ml_factored=(None, [P, I, LL, P, P, P, P, P, P, P, P, P, P, P, P, I, P, I, P]),
        ml_spmv_tune=(I, [P, I, I]),
        ml_fact_tune=(I, [P, I]),
        ml_fact_use=(None, [P, I]),
        ml_fact_bench=(None, [P, I, ctypes.POINTER(D)]),
        gr_new=(P, [I, I, P, P, I, P, P, P, P, P, P, P]),
        gr_free=(None, [P]),
        gr_add=(None, [P, P, P, P, P]),
        ml_solve=(None, [P, P, P]),
        ml_counts=(None, [P, ctypes.POINTER(LL), ctypes.POINTER(LL)]),
        ml_destroy=(None, [P]),
    )
    for name, (res, args) in sig.items():
        f = getattr(L, name); f.restype, f.argtypes = res, args
    _LIB = L
    return L


def _p(a):
    return None if a is None else a.data.ptr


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


class DualStep:
    """the data of the dual half of a step: the row functions sets = [(offset, PWQ)] covering all rows, and the groups
    (their rows are written last); the multipliers of the groups stay on the device as starting points"""

    def __init__(self, sets, bud, mxg, Drg, Dr2):
        self.sets = [(o, f) for o, f in sets if f.n]
        self.Drg, self.Dr2 = Drg, Dr2
        self.bud = self.mxg = None
        f64, i64 = cp.float64, cp.int64
        if bud.ng:
            self.bud = (bud.ng, bud.ptr.astype(i64), bud.idx.astype(i64), bud.vol.astype(f64), bud.t.astype(f64), bud.cap.astype(f64), bud.L.astype(f64),
                        cp.zeros(bud.ng), cp.zeros(bud.ng, cp.int32))
            self.bud_blk = block_table(self.bud[1])
        if mxg.ng:
            self.mxg = (mxg.ng, mxg.ptr.astype(i64), mxg.idx.astype(i64), mxg.s.astype(f64), mxg.b.astype(f64), mxg.c.astype(f64),
                        cp.zeros(mxg.ng), cp.zeros(mxg.ng, cp.int32))
            self.mxg_blk = block_table(self.mxg[1])


class Loop:
    def __init__(self, Kg, Ktg, Hg, cg, dual, aa, rho, aa_safe, tuned=None):
        """Kg, Ktg, Hg: CSR on the device; dual: the DualStep of the problem (its group multipliers are shared)"""
        L = self.L = _lib()
        self.tuned = {} if tuned is None else tuned        # which kernel each product uses, kept by the caller for later loops
        m, q = Kg.shape
        self.m, self.q = m, q
        self.keep = [Kg, Ktg, Hg, cg, dual]
        self.h = L.ml_create(q, m, aa, rho, aa_safe)
        for which, M in enumerate((Kg, Ktg, Hg)):
            assert M.format == 'csr' and M.dtype == np.float64 and M.indices.dtype == np.int32 and M.indptr.dtype == np.int32 and M.has_canonical_format
            L.ml_matrix(self.h, which, M.shape[0], M.shape[1], M.nnz, _p(M.indptr), _p(M.indices), _p(M.data))
        L.ml_vectors(self.h, _p(cg), None, None)
        self.ut, self.yt, self.vt, self.w, self.z = cp.zeros(q), cp.zeros(m), cp.zeros(m), cp.zeros(m), cp.zeros(m)
        L.ml_out(self.h, _p(self.ut), _p(self.yt), _p(self.vt), _p(self.w), _p(self.z))
        for o, f in dual.sets:
            arrs = [cp.ascontiguousarray(a, dtype=cp.float64) for a in (f.B, f.G, f.S, f.lo, f.hi)]
            assert all(a is b for a, b in zip(arrs, (f.B, f.G, f.S, f.lo, f.hi)))
            L.ml_set(self.h, f.n, f.K, o, *[_p(a) for a in arrs])
        if dual.bud is not None:
            ng, ptr, idx, vol, t, cap, Lb, lam, nit = dual.bud
            L.ml_budget(self.h, ng, *[_p(a) for a in (ptr, idx, vol, t, cap, Lb, lam, nit)], dual.bud_blk[0], *[_p(a) for a in dual.bud_blk[1:]])
        if dual.mxg is not None:
            ng, ptr, idx, sg, b, c, th, nit = dual.mxg
            L.ml_maxg(self.h, ng, *[_p(a) for a in (ptr, idx, sg, b, c, th, nit)], dual.mxg_blk[0], *[_p(a) for a in dual.mxg_blk[1:]])
        L.ml_finish(self.h)
        for which, M in enumerate((Kg, Ktg, Hg)):       # after the work buffer of the library products exists
            self.spmv_choose(which, M.nnz)
        self.Drg, self.Dr2 = dual.Drg, dual.Dr2

    def kkt_setup(self, H0g, Dcg, Drg, c0, sets, bud, mxg):
        """the data of the check; sets: [(offset, PWQ, counts in the objective)] covering all rows"""
        m = self.m
        assert H0g.format == 'csr' and H0g.indices.dtype == np.int32 and H0g.has_canonical_format
        quad = cp.zeros(m); rows, sgn, t, a, b = [], [], [], [], []
        for o, f, counts in sets:
            if not (f.n and counts):
                continue
            row_, sgn_, t_, a_, b_ = f.hinges
            rows.append(row_.astype(cp.int64) + o); sgn.append(sgn_.astype(cp.float64)); t.append(t_.astype(cp.float64))
            a.append(a_.astype(cp.float64)); b.append(b_.astype(cp.float64))
        cat = lambda xs, dt: cp.ascontiguousarray(cp.concatenate(xs)) if xs else cp.zeros(0, dt)
        hinge = (cat(rows, cp.int64), cat(sgn, cp.float64), cat(t, cp.float64), cat(a, cp.float64), cat(b, cp.float64))
        ng = max(bud.ng if bud.ng else 0, mxg.ng if mxg.ng else 0, 1)
        self.kk = (H0g, Dcg, Drg, c0, quad, cp.zeros(m), cp.ones(m), hinge, cp.zeros(ng), cp.zeros(ng), cp.zeros(ng, cp.int32))
        self.L.ml_kkt_setup(self.h, H0g.nnz, _p(H0g.indptr), _p(H0g.indices), _p(H0g.data), _p(Dcg), _p(Drg), _p(c0), _p(quad), _p(self.kk[5]),
                            _p(self.kk[6]), int(hinge[0].size), *[_p(x) for x in hinge], _p(self.kk[8]), _p(self.kk[9]), _p(self.kk[10]))
        self.kout = (ctypes.c_double * 9)()

    def kkt(self):
        """max |g|, max |K'yh|, max |H u|, max |r - z|, max |r|, u'H u, c'u, yh'z, f(z) at the last step"""
        self.L.ml_kkt(self.h, self.kout)
        return tuple(self.kout)

    bud_w = None                             # (rows, volumes) of the budget groups when their rows carry their own weights
    bud_ref = 1.0                            # the weight the shifts are relative to (the scale omega)

    def _bud_shift(self, s):
        if self.bud_w is not None:
            idx, vol = self.bud_w
            self.budget_shift(vol * (self.bud_ref / s[idx]))

    def budget_shift(self, vsh):
        """the shifts of the budget rows, vol / relative weight of the row (None: the volumes, the Euclidean projection)"""
        self.vsh = None if vsh is None else cp.ascontiguousarray(vsh, dtype=cp.float64)
        self.L.ml_budget_shift(self.h, None if self.vsh is None else _p(self.vsh))

    def spmv_choose(self, which, nnz):
        """the product of a matrix: the fastest of the library routine and two kernels, as measured here"""
        if which in self.tuned:
            self.L.ml_spmv_mode(self.h, which, self.tuned[which])
        else:
            self.tuned[which] = self.L.ml_spmv_tune(self.h, which, 8 if nnz < 2e7 else 4)

    def factored(self, Acg, Actg, Tg, Ttg):
        """the products with K and K' through K = T [A_r; I] from here on (factored.py; CSR matrices on the device)"""
        nr = Acg.shape[0]
        for M in (Acg, Actg, Tg, Ttg):
            assert M.format == 'csr' and M.dtype == np.float64 and M.indices.dtype == np.int32 and M.indptr.dtype == np.int32 and M.has_canonical_format
        assert Acg.shape == (nr, self.q) and Actg.shape == (self.q, nr) and Tg.shape == (self.m, nr + self.q) and Ttg.shape == (nr + self.q, self.m)
        longs = [cp.ascontiguousarray(cp.where(cp.diff(M.indptr) > 32)[0].astype(cp.int32)) for M in (Tg, Ttg)]     # TLONG of the kernels
        self.keep += [Acg, Actg, Tg, Ttg] + longs
        self.L.ml_factored(self.h, nr, Acg.nnz, _p(Acg.indptr), _p(Acg.indices), _p(Acg.data), _p(Actg.indptr), _p(Actg.indices), _p(Actg.data),
                           _p(Tg.indptr), _p(Tg.indices), _p(Tg.data), _p(Ttg.indptr), _p(Ttg.indices), _p(Ttg.data),
                           longs[0].size, _p(longs[0]), longs[1].size, _p(longs[1]))
        for which, M in ((3, Acg), (4, Actg)):
            self.spmv_choose(which, M.nnz)
        # K and K' each through the factored form only where that is faster
        if 'factored' in self.tuned:
            self.L.ml_fact_use(self.h, self.tuned['factored'])
            return
        self.tuned['factored'] = self.L.ml_fact_tune(self.h, 8 if self.keep[0].nnz < 2e7 else 4)
        err = (ctypes.c_double * 6)()
        self.L.ml_fact_bench(self.h, 1, err)
        assert max(err[4], err[5]) < 1e-10, 'the factored products disagree with K'

    def factor(self, s, G, blk=2048, single=4096):
        """the weights s and S = G (C order, its upper triangle is read); G is overwritten by the factor and the inverses
        of its diagonal blocks and kept by this object"""
        assert G.flags.c_contiguous and G.dtype == np.float64 and G.shape == (self.q, self.q)
        self.wk = (s, s * self.Drg, s * self.Dr2, cp.sqrt(s), G)
        self._bud_shift(s)
        self.L.ml_weights(self.h, *[_p(a) for a in self.wk[:4]])
        info = self.L.ml_factor(self.h, _p(G), blk, single)
        if info:
            raise np.linalg.LinAlgError('the matrix of the metric is not positive definite (info %d)' % info)
        self.L.ml_round32(self.h)            # the solves use the factor rounded to single precision

    def point(self, u, y, v):
        self.L.ml_point(self.h, _p(u), _p(y), _p(v))

    def step(self):
        self.L.ml_step(self.h)

    def anderson(self):
        self.L.ml_anderson(self.h)

    def counts(self):
        a, r = ctypes.c_longlong(), ctypes.c_longlong()
        self.L.ml_counts(self.h, ctypes.byref(a), ctypes.byref(r))
        return a.value, r.value

    def __del__(self):
        try:
            self.L.ml_destroy(self.h)
        except Exception:
            pass
