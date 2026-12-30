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

"""Reads chunked HDF5 datasets straight into device memory: the compressed chunks are copied to the device and inflated and
unshuffled there.

nvCOMP does the inflating (its batched Deflate decoder; package nvidia-libnvcomp-cu13 or -cu12, version 6).  HDF5 stores
a chunk as a zlib stream: two bytes of header, the deflate data, and the Adler-32 checksum of the result, which is
checked here as zlib would.
"""
import ctypes
import importlib.util
import os
from pathlib import Path

import cupy as cp
import numpy as np

from .native import lib, ptr

STAGE = 1 << 27                                   # bytes of a page-locked buffer
_P, _Z = ctypes.c_void_p, ctypes.c_size_t
_LIB, _STAGE = None, []


class _Options(ctypes.Structure):
    _fields_ = [('backend', ctypes.c_int), ('sort', ctypes.c_int), ('reserved', ctypes.c_char * 56)]


def _library():
    """nvCOMP 6, or None"""
    global _LIB
    if _LIB is None:
        _LIB = False
        try:
            spec = importlib.util.find_spec('nvidia.libnvcomp')
        except ImportError:
            spec = None
        found = [str(p) for d in (spec.submodule_search_locations if spec else ()) for p in Path(d).glob('lib*/libnvcomp.so.6')]
        for name in found + ['libnvcomp.so.6']:
            try:
                L = ctypes.CDLL(name)
                L.nvcompBatchedDeflateDecompressGetTempSize.argtypes = [_Z, _Z, _Options, ctypes.POINTER(_Z), _Z, _P]
                L.nvcompBatchedDeflateDecompressAsync.argtypes = [_P, _P, _P, _P, _Z, _P, _Z, _P, _Options, _P, _P]
                _LIB = L
                break
            except (OSError, AttributeError):
                pass
    return _LIB or None


def available():
    return _library() is not None


def unshuffled(raw, n, cs, stride, dt):
    """the n elements of type dt of chunks of cs elements, stride bytes apart, with the shuffle filter undone"""
    out = cp.empty(n, dt)
    lib().in_unshuffle(n, dt.itemsize, cs, stride, ptr(raw), ptr(out))
    return out


def checksums(raw, k, full, stride):
    """the Adler-32 checksums of k chunks of `full` bytes"""
    sums = cp.empty((k, 2), cp.uint64)
    lib().in_sums(k, full, stride, ptr(raw), ptr(sums))
    a, b = cp.asnumpy(sums).T
    return ((full + b) % 65521 << 16 | (1 + a) % 65521).astype(np.uint32)


def read(chunks, n, cs, dt, fd, pool):
    """the dataset of n entries of type dt in chunks of cs (filters shuffle and deflate) on the device; chunks: (first entry,
    filter mask, position in the file, size) of every chunk.  None if it has another layout"""
    L = _library()
    chunks = sorted(chunks)
    isz, k = dt.itemsize, len(chunks)
    if L is None or isz not in (4, 8) or any(c[1] for c in chunks) or [c[0] for c in chunks] != list(range(0, n, cs)):
        return None
    pos, size = np.array([c[2] for c in chunks]), np.array([c[3] for c in chunks])
    start = np.concatenate([[0], np.cumsum((size + 6 + 7) // 8 * 8)])          # a chunk starts 6 bytes in: its deflate data is aligned
    if (size < 7).any() or np.diff(start).max() > STAGE:
        return None
    if not _STAGE:
        for _ in range(2):
            _STAGE.append((np.frombuffer(cp.cuda.alloc_pinned_memory(STAGE), np.uint8, STAGE), cp.cuda.Stream(non_blocking=True)))
    comp = cp.empty(int(start[-1]), cp.uint8)
    cp.cuda.Stream.null.synchronize()
    ends = np.empty((k, 6), np.uint8)             # header and checksum of every chunk

    def fetch(mv, base, lo, hi):
        for c in range(lo, hi):
            p, s = int(start[c]) - base + 6, int(size[c])
            if os.preadv(fd, [mv[p:p + s]], int(pos[c])) != s:
                raise IOError('short read of a chunk')
            ends[c, :2] = mv[p:p + 2]; ends[c, 2:] = mv[p + s - 4:p + s]
    i = turn = 0
    while i < k:
        j = int(np.searchsorted(start, start[i] + STAGE, side='right')) - 1
        buf, stream = _STAGE[turn % 2]
        stream.synchronize()                      # the buffer's last copy has left it
        step = max(1, (j - i) // 32 + 1)
        for f in [pool.submit(fetch, memoryview(buf), int(start[i]), c, min(j, c + step)) for c in range(i, j, step)]:
            f.result()
        comp[int(start[i]):int(start[j])].set(buf[:int(start[j] - start[i])], stream=stream)
        i, turn = j, turn + 1
    for _, stream in _STAGE:
        stream.synchronize()
    head = ends[:, 0].astype(int) * 256 + ends[:, 1]
    if ((ends[:, 0] & 15) != 8).any() or (head % 31).any() or (ends[:, 1] & 32).any():
        raise IOError('a chunk is not a zlib stream')
    full, stride = cs * isz, (cs * isz + 7) // 8 * 8
    raw = cp.empty(k * stride, cp.uint8)
    f64 = lambda a: cp.asarray(np.asarray(a, np.uint64))
    src, slen = f64(start[:-1] + 8 + comp.data.ptr), f64(size - 6)
    dst, dlen, got = f64(np.arange(k) * stride + raw.data.ptr), f64(np.full(k, full)), cp.empty(k, cp.uint64)
    opts, need, state = _Options(), _Z(), cp.empty(k, cp.int32)
    if L.nvcompBatchedDeflateDecompressGetTempSize(k, full, opts, ctypes.byref(need), k * full, None):
        raise RuntimeError('nvCOMP: no size of the work space')
    work = cp.empty(max(need.value, 8), cp.uint8)
    if L.nvcompBatchedDeflateDecompressAsync(src.data.ptr, slen.data.ptr, dlen.data.ptr, got.data.ptr, k, work.data.ptr, need.value, dst.data.ptr, opts,
                                             state.data.ptr, None):
        raise RuntimeError('nvCOMP: the decoder was not started')
    if bool(state.any()) or not bool((got == full).all()):
        raise IOError('a chunk could not be inflated')
    del comp, work
    if not np.array_equal(checksums(raw, k, full, stride), ends[:, 2:].copy().view('>u4').ravel()):
        raise IOError('a chunk has a wrong checksum')
    return unshuffled(raw, n, cs, stride, dt)
