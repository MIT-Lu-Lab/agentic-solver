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

"""The compiled kernels (native/*.c), called through ctypes: built with gcc or clang on first use, for the CPU at hand.

BLAS and LAPACK: Intel MKL if the package `mkl` is installed, else the OpenBLAS that comes with SciPy (RADOPT_CPU_BLAS=scipy
forces the latter).  Environment: OMP_NUM_THREADS, CC, RADOPT_CPU_BUILD (directory of the compiled library)."""
import ctypes
import glob
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent / 'native'
_LIB = None
BLAS = None                      # name of the BLAS in use
P, I, L, D, B = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_double, ctypes.c_char_p


def physical_cores():
    """physical cores this process may run on, on one socket (memory of a second socket is far away)"""
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else list(range(os.cpu_count() or 1))
    seen, per = set(), {}
    for c in allowed:
        t = Path('/sys/devices/system/cpu/cpu%d/topology' % c)
        try:
            pkg, core = (t / 'physical_package_id').read_text().strip(), (t / 'core_id').read_text().strip()
        except OSError:
            return max(1, len(allowed) // 2)
        if (pkg, core) not in seen:
            seen.add((pkg, core)); per.setdefault(pkg, []).append(c)
    return max(len(v) for v in per.values())


def _build():
    flags = ['-O3', '-march=native', '-fopenmp', '-std=c11', '-shared', '-fPIC']
    cc = os.environ.get('CC', 'gcc')
    cpu = ''
    try:
        cpu = next(l for l in open('/proc/cpuinfo') if l.startswith('model name'))
    except (OSError, StopIteration):
        pass
    tag = hashlib.sha256(b''.join(f.read_bytes() for f in sorted(_SRC.iterdir())) + ' '.join([cc] + flags + [cpu]).encode()).hexdigest()[:12]
    out = Path(os.environ.get('RADOPT_CPU_BUILD') or Path.home() / '.cache' / 'radopt_cpu')
    lib = out / ('libcore_%s.so' % tag)
    if not lib.exists():
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / ('%s.%d.tmp' % (lib.name, os.getpid()))
        cmd = [cc] + flags + ['-o', str(tmp), *(str(f) for f in sorted(_SRC.glob('*.c'))), '-lm']
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError('no C compiler: install gcc or set CC') from None
        if r.returncode:
            raise RuntimeError('the native library did not compile:\n' + ' '.join(cmd) + '\n' + r.stderr[-4000:])
        os.replace(tmp, lib)
    return lib


class _Mkl:
    name = 'mkl'

    def __init__(self):
        os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')      # the OpenMP runtime of the kernels: one pool of threads
        os.environ.setdefault('MKL_INTERFACE_LAYER', 'LP64')
        found = [f for d in dict.fromkeys((sys.prefix, sys.base_prefix)) for f in sorted(glob.glob(d + '/lib/libmkl_rt.so*'))]
        if not found:
            raise ImportError
        self.lib = ctypes.CDLL(found[0], mode=ctypes.RTLD_GLOBAL)

    def pointer(self, name):
        return ctypes.cast(getattr(self.lib, name + '_'), P)

    def threads(self, n):
        self.lib.MKL_Set_Num_Threads(I(n))


class _Scipy:
    name = 'openblas'

    def __init__(self):
        from scipy.linalg import cython_blas, cython_lapack
        self.mods = (cython_blas, cython_lapack)
        self.set = []
        import scipy
        for f in glob.glob(str(Path(scipy.__file__).resolve().parent.parent / 'scipy.libs' / '*openblas*')):
            lib = ctypes.CDLL(f)
            for s in ('scipy_openblas_set_num_threads', 'openblas_set_num_threads', 'scipy_openblas_set_num_threads64_'):
                if hasattr(lib, s):
                    self.set.append(getattr(lib, s)); break

    def pointer(self, name):
        api = ctypes.pythonapi
        api.PyCapsule_GetName.restype, api.PyCapsule_GetName.argtypes = B, [ctypes.py_object]
        api.PyCapsule_GetPointer.restype, api.PyCapsule_GetPointer.argtypes = P, [ctypes.py_object, B]
        for m in self.mods:
            c = m.__pyx_capi__.get(name)
            if c is not None:
                return P(api.PyCapsule_GetPointer(c, api.PyCapsule_GetName(c)))
        raise AttributeError(name)

    def threads(self, n):
        for f in self.set:
            f(I(n))


def lib():
    """the library, loaded once"""
    global _LIB, BLAS
    if _LIB is not None:
        return _LIB
    if 'OMP_NUM_THREADS' not in os.environ:
        os.environ['OMP_NUM_THREADS'] = str(physical_cores())
    blas = None
    if os.environ.get('RADOPT_CPU_BLAS', '') != 'scipy':
        try:
            blas = _Mkl()
        except Exception:
            blas = None
    BLAS = blas or _Scipy()
    c = ctypes.CDLL(str(_build()))
    sig = dict(ra_blas=(None, [P] * 5), ra_chols=(I, [P, P]), ra_dense_rowss=(None, [L, L, P, P, P]),
               ra_split_weights=(None, [L, P, P, D, D, I, P, P, P]), ra_change=(L, [L, P, P, P]), ra_secant=(None, [L] + [P] * 6 + [D] * 4 + [I] + [P] * 5),
               ra_moves=(None, [L] + [P] * 7), ra_argument=(None, [L] + [P] * 4), ra_split_point=(None, [L] + [P] * 6), ra_hinges=(D, [L] + [P] * 6), ra_threads=(None, [I]), ra_mv=(None, [L, L] + [P] * 5), ra_mtv=(None, [L, L] + [P] * 5), ra_transpose=(None, [L, L] + [P] * 5),
               ra_take=(None, [L, P, P, P]), ra_row_count=(None, [L] + [P] * 5), ra_row_maxabs=(None, [L] + [P] * 3), ra_row_sum=(None, [L] + [P] * 5), ra_col_signs=(None, [L, L] + [P] * 6),
               ra_select=(None, [L] + [P] * 6 + [I] + [P] * 3), ra_sorted=(I, [L, P, P]), ra_scale=(None, [L] + [P] * 6), ra_to_dense=(None, [L] + [P] * 4),
               ra_gram_new=(P, [L, L] + [P] * 6 + [L, P, L]), ra_gram_free=(None, [P]), ra_gram_info=(D, [P, P, P]), ra_gram_add=(None, [P, P, P]),
               ra_zero=(None, [L, P]), ra_dense_rows=(None, [L, L, P, P, P]), ra_assemble=(None, [L, P, P, P, D, P]), ra_chol_new=(P, [L]), ra_chol_free=(None, [P]), ra_chol=(I, [P, P]),
               ra_solve=(None, [P, P, P]), ra_running=(None, [L, P, P, P, P]), ra_prox=(None, [L] + [P] * 10), ra_loop_new=(P, [L, L, L, I, D]), ra_loop_free=(None, [P]),
               ra_loop_matrix=(None, [P, I, L, L, P, P, P]), ra_loop_dense=(None, [P, P]),
               ra_loop_data=(None, [P] * 10 + [L] + [P] * 7 + [L] + [P] * 6), ra_loop_weights=(None, [P, P, P, D]), ra_loop_vector=(P, [P, I]),
               ra_loop_counts=(None, [P, P]), ra_loop_point=(None, [P] * 4), ra_loop_prox=(None, [P] * 6), ra_loop_residual=(D, [P]), ra_loop_run=(None, [P, I, I]),
               ra_K=(None, [P] * 3), ra_Kt=(None, [P] * 3), ra_H=(None, [P] * 3),
               ra_class_weights=(None, [L, P, P, P, D, I, D, D, D, D] + [P] * 6))
    for k, (r, a) in sig.items():
        f = getattr(c, k); f.restype, f.argtypes = r, a
    c.ra_blas(*(BLAS.pointer(k) for k in ('dgemm', 'dpotrf', 'dtrtri', 'spotrf', 'strtri')))
    BLAS.all = int(os.environ['OMP_NUM_THREADS'].split(',')[0])
    BLAS.threads(1)              # inside the parallel loops of the kernels every thread calls BLAS for itself
    _LIB = c
    return c


def threads():
    lib()
    return BLAS.all


def set_threads(n):
    """number of threads of everything from here on (solvers made before keep working only with as many threads or fewer)"""
    lib().ra_threads(int(n))
    BLAS.all = int(n)


def ptr(a):
    """address of a contiguous array, or NULL"""
    if a is None:
        return None
    assert a.flags.c_contiguous or a.flags.f_contiguous
    return a.ctypes.data


def view(address, n):
    """the double array of length n at an address inside the library"""
    return np.ctypeslib.as_array(ctypes.cast(address, ctypes.POINTER(D)), shape=(n,))
