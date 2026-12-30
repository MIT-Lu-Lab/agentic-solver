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

"""The compiled code (native/), called through ctypes: built with nvcc on first use, for the GPU at hand, into the directory RADOPT_GPU_BUILD
(default: ~/.cache/radopt_gpu).  It works on device arrays owned by CuPy."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import cupy as cp
import numpy as np

_SRC = Path(__file__).resolve().parent / 'native'
_LIB = None
P, I, D, L, B = ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_longlong, ctypes.c_char_p


def _build():
    """path of the shared library, compiled if the one for these sources and this GPU does not exist yet"""
    nvcc, arch = os.environ.get('NVCC', 'nvcc'), cp.cuda.Device().compute_capability
    # structure.cpp decides by comparing numbers: without fused operations it does so the same way everywhere
    how = {'.cu': ['-arch=sm_%s' % arch], '.cpp': ['-Xcompiler', '-ffp-contract=off,-fopenmp']}
    tag = hashlib.sha256(b''.join(f.read_bytes() for f in sorted(_SRC.iterdir()))).hexdigest()[:12]
    out = Path(os.environ.get('RADOPT_GPU_BUILD') or Path.home() / '.cache' / 'radopt_gpu')
    lib = out / ('libradopt_sm%s_%s.so' % (arch, tag))
    if lib.exists():
        return lib
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        src = [f for f in sorted(_SRC.iterdir()) if f.suffix in how]
        obj, new = [str(Path(tmp) / (f.name + '.o')) for f in src], str(Path(tmp) / lib.name)
        _run([[nvcc, '-O3', '-std=c++17', '-Xcompiler', '-fPIC', *how[f.suffix], '-c', '-o', o, str(f)] for f, o in zip(src, obj)])
        _run([[nvcc, '-shared', '-o', new, *obj, '-lcublas', '-lcusparse', '-lcusolver', '-lgomp']])
        os.replace(new, lib)
    return lib


def _run(commands):
    """runs compilers side by side"""
    try:
        run = [subprocess.Popen(c, stderr=subprocess.PIPE, text=True) for c in commands]
    except FileNotFoundError:
        raise RuntimeError('nvcc was not found: put the CUDA toolkit on PATH or set NVCC') from None
    for r in run:
        message = r.communicate()[1]
        if r.returncode:
            raise RuntimeError('the native library did not compile:\n' + ' '.join(r.args) + '\n' + message[-4000:])


def lib():
    """the library, loaded once"""
    global _LIB
    if _LIB is not None:
        return _LIB
    c = ctypes.CDLL(str(_build()))
    sig = dict(
        # structure.cpp, matrices.cu
        ra_structure_new=(P, [P]), ra_structure_free=(None, [P]), ra_structure_recover=(B, [P] * 5 + [D]), ra_structure_model=(B, [P, P]),
        ra_structure_array=(I, [P, B, P, P]), ra_matrices_new=(P, [L, L] + [P] * 6), ra_matrices_free=(None, [P]), ra_dose_rows=(None, [I] + [P] * 9),
        ra_operator_rows=(None, [I] + [P] * 3 + [I] + [P] * 7), ra_abs_sums=(None, [I] + [P] * 3), ra_scale=(None, [I] + [P] * 6),
        ra_scatter_max=(None, [I] + [P] * 3), ra_sorted=(I, [I, P, P]),
        # weights.cu
        rw_weights=(None, [I] + [P] * 8 + [I] + [P] * 3 + [I, P, I, I] + [P] * 8 + [I] + [P] * 3), rw_split=(None, [I, P, P, D, D, I] + [P] * 3), rw_change=(None, [I] + [P] * 8),
        rw_moves=(None, [I] + [P] * 8), rw_residual=(D, [I] + [P] * 5), rw_assemble=(None, [I] + [P] * 3 + [D, P]),
        # inflate.cu
        in_unshuffle=(None, [L, I, L, L, P, P]), in_sums=(None, [I, L, L, P, P]),
        # gram.cu
        gr_new=(P, [I, I, P, P, I] + [P] * 7), gr_free=(None, [P]), gr_add=(None, [P] * 5), gr_mirror=(None, [I, P]),
        # loop.cu
        ml_create=(P, [I, I, I, D, D]), ml_matrix=(None, [P, I, I, I, L, P, P, P]), ml_functions=(None, [P] * 8), ml_out=(None, [P] * 6),
        ml_budget=(None, [P, I] + [P] * 8 + [I] + [P] * 5), ml_maxg=(None, [P, I] + [P] * 7 + [I] + [P] * 5), ml_span=(None, [P, I] + [P] * 8), ml_finish=(None, [P]), ml_weights=(None, [P] * 5),
        ml_budget_shift=(None, [P, P]), ml_point=(None, [P] * 4), ml_step=(None, [P]), ml_anderson=(None, [P]), ml_kkt_setup=(None, [P, L] + [P] * 6 + [L] + [P] * 9),
        ml_kkt=(None, [P, P]), ml_prox=(None, [P] * 4), ml_product=(None, [P, I, P, P]), ml_spmv_mode=(None, [P, I, I]), ml_spmv_tune=(I, [P, I, I]),
        ml_factor=(I, [P, P, I, I]), ml_round32=(None, [P]), ml_factored=(None, [P, I, L] + [P] * 12 + [I, P, I, P]), ml_fact_tune=(I, [P, I]), ml_fact_use=(None, [P, I]),
        ml_fact_bench=(None, [P, I, P]), ml_solve=(None, [P] * 3), ml_destroy=(None, [P]))
    for name, (result, args) in sig.items():
        f = getattr(c, name); f.restype, f.argtypes = result, args
    _LIB = c
    return c


class ptr:
    """a contiguous array on the host or the device, or None, as an argument of a function of the library; keeps the array until the
    function has returned"""

    def __init__(self, a):
        self.array, self._as_parameter_ = a, P(address(a))


def address(a):
    """address of a contiguous array, 0 for None"""
    if a is None:
        return 0
    assert a.flags.c_contiguous or a.flags.f_contiguous
    return a.ctypes.data if type(a) is np.ndarray else a.data.ptr


def addresses(arrays):
    """the addresses of arrays that the caller keeps, for a function that takes many"""
    return (P * len(arrays))(*(address(a) for a in arrays))
