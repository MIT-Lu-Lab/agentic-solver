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

"""CSR matrices on the device (cupyx, 32-bit indices, increasing columns in every row): uploads and the operations the setup needs."""
import gc

import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np

from .native import lib, ptr


def upload(a):
    """host array -> device array, page-locked in place when it is large: one copy, no staging"""
    a = np.ascontiguousarray(a)
    out = cp.empty(a.shape, a.dtype)
    if a.nbytes < 1 << 24:
        out.set(a)
        return out
    try:
        cp.cuda.runtime.hostRegister(a.ctypes.data, a.nbytes, 0)
    except cp.cuda.runtime.CUDARuntimeError:
        out.set(a)
        return out
    try:
        out.set(a)
        cp.cuda.Stream.null.synchronize()
    finally:
        cp.cuda.runtime.hostUnregister(a.ctypes.data)
    return out


def csr(data, indices, indptr, shape):
    """the matrix with these arrays, known to have increasing columns in every row"""
    M = csp.csr_matrix((data, indices, indptr), shape=shape)
    M.has_canonical_format = True
    return M


def to_device(M):
    """a host or device CSR matrix as a device matrix of the kind described above"""
    if M.nnz >= 1 << 31:
        raise ValueError('a matrix with 2^31 or more entries')
    if isinstance(M, csp.csr_matrix):
        p, i, v = M.indptr, M.indices, M.data
    else:
        p, i, v = upload(M.indptr.astype(np.int32, copy=False)), upload(M.indices.astype(np.int32, copy=False)), upload(M.data.astype(np.float64, copy=False))
    if lib().ra_sorted(M.shape[0], ptr(p), ptr(i)):
        return csr(v, i, p, M.shape)
    M = csp.csr_matrix((v, i, p), shape=M.shape)
    M.sum_duplicates()
    return M


def pointer(count):
    """the row pointer of rows with these numbers of entries"""
    p = cp.zeros(count.size + 1, cp.int64)
    cp.cumsum(count, out=p[1:])
    if int(p[-1]) >= 1 << 31:
        raise ValueError('a matrix with 2^31 or more entries')
    return p.astype(cp.int32)


def select(M, rows, cols=None):
    """M[rows][:, cols]; cols increasing"""
    r = cp.asarray(rows, cp.int64)
    at = M.indptr.astype(cp.int64)[r]
    p = pointer(M.indptr[r + 1] - M.indptr[r])
    row = cp.repeat(cp.arange(r.size), cp.diff(p))
    src = at[row] + cp.arange(row.size) - p[:-1][row]
    i, v, n = M.indices[src], M.data[src], M.shape[1]
    if cols is not None:
        new = cp.full(n, -1, cp.int32); new[cp.asarray(cols)] = cp.arange(len(cols), dtype=cp.int32)
        i = new[i]; on = i >= 0; n = len(cols)
        i, v, p = i[on], v[on], pointer(cp.bincount(row[on], minlength=r.size))
    return csr(v, i, p, (r.size, n))


def scaled(M, dl, dr, in_place=False):
    """diag(dl) M diag(dr); dl None: the identity"""
    v = M.data if in_place else cp.empty(M.nnz)
    lib().ra_scale(M.shape[0], ptr(M.indptr), ptr(M.indices), ptr(M.data), ptr(dl), ptr(dr), ptr(v))
    return csr(v, M.indices, M.indptr, M.shape)


def abs_sums(M):
    """the row sums of |M|"""
    s = cp.empty(M.shape[0])
    lib().ra_abs_sums(M.shape[0], ptr(M.indptr), ptr(M.data), ptr(s))
    return s


def transposed(M):
    M = M.T.tocsr()
    if not lib().ra_sorted(M.shape[0], ptr(M.indptr), ptr(M.indices)):
        M.sort_indices()
    return csr(M.data, M.indices, M.indptr, M.shape)


def trim():
    """gives the memory CuPy's pool caches back to the device, where it is not small against what is free: the native library allocates
    outside the pool"""
    if 4 * cp.get_default_memory_pool().free_bytes() < cp.cuda.runtime.memGetInfo()[0]:
        return
    cp.cuda.Stream.null.synchronize()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
