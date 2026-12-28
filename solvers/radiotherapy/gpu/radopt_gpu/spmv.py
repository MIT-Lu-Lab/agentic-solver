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

"""y = A x for a fixed CSR matrix on the GPU with the cuSPARSE objects kept between calls.

The array interface (`A @ x`) builds the matrix descriptor, two vector descriptors and the work buffer anew for every
product; here they are made once per matrix and a call only points the vector descriptors at its arrays.  The
product itself is the same library routine on the same data, so the values are the same.
"""
import cupy as cp
import numpy as np
from cupy._core import _dtype
from cupy.cuda import device
from cupy_backends.cuda.libs import cusparse as lib
from cupyx import cusparse as cxs


class SpMV:
    def __init__(self, a):
        assert a.format == 'csr' and a.dtype == np.float64 and a.has_canonical_format
        self.a = a                            # keeps the arrays alive
        self.m, self.n = a.shape
        self.nnz = a.nnz
        if not self.nnz:
            return
        self.dtype = _dtype.to_cuda_dtype(a.dtype)
        self.desc = lib.createCsr(self.m, self.n, a.nnz, a.indptr.data.ptr, a.indices.data.ptr, a.data.data.ptr,
                                  cxs._dtype_to_IndexType(a.indptr.dtype), cxs._dtype_to_IndexType(a.indices.dtype),
                                  lib.CUSPARSE_INDEX_BASE_ZERO, self.dtype)
        self.x0, self.y0 = cp.zeros(self.n), cp.zeros(self.m)
        self.dx = lib.createDnVec(self.n, self.x0.data.ptr, self.dtype)
        self.dy = lib.createDnVec(self.m, self.y0.data.ptr, self.dtype)
        self.one, self.zero = np.array(1.0).ctypes, np.array(0.0).ctypes
        self.op, self.alg = cxs._transpose_flag(False), lib.CUSPARSE_MV_ALG_DEFAULT
        self.handle = device.get_cusparse_handle()
        size = lib.spMV_bufferSize(self.handle, self.op, self.one.data, self.desc, self.dx, self.zero.data, self.dy, self.dtype, self.alg)
        self.buf = cp.empty(max(int(size), 8), cp.int8)

    def __call__(self, x, out=None):
        y = cp.empty(self.m) if out is None else out
        if not self.nnz:
            y.fill(0.0)
            return y
        assert x.dtype == np.float64 and x.size == self.n and x.flags.c_contiguous
        lib.dnVecSetValues(self.dx, x.data.ptr)
        lib.dnVecSetValues(self.dy, y.data.ptr)
        lib.spMV(self.handle, self.op, self.one.data, self.desc, self.dx, self.zero.data, self.dy, self.dtype, self.alg, self.buf.data.ptr)
        return y

    def __del__(self):
        if getattr(self, 'nnz', 0):
            try:
                lib.destroyDnVec(self.dx); lib.destroyDnVec(self.dy); lib.destroySpMat(self.desc)
            except Exception:
                pass
