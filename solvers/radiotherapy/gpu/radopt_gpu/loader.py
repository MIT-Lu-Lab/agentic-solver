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

"""Fast reader of RadOptLIB instance files: the same Problem as radoptlib.load, with the chunks inflated in parallel.

The instance files store every array in chunks, each passed through the shuffle filter and then deflate (gzip level 4).
radoptlib.load reads them through h5py, which inflates one chunk after the other on one core (about 170 MB/s of
compressed data: 11-12 s for the 2 GB of rt-qp-0091).  With nvCOMP installed the matrices of the larger files are inflated
on the device and stay there (inflate.py; DeviceProblem).  Otherwise the chunk index of each dataset is read once, the raw chunks
are read with os.pread and inflated and unshuffled in a pool of threads (zlib and the numpy copies release the GIL), and
each chunk is written into its place in the output array.  The arrays are equal to those of radoptlib.load bit for bit
(tests/test_solvers.py); a dataset with any other filter, or not chunked, is read through h5py as before.

load(name) reads data_dir()/<name>.h5 by its path.  Like radoptlib.load given a path, it does not recompute the file's
md5 against the manifest (radoptlib.load(name) does, 2.9 s for 2 GB); radoptlib.download(name) checks it.
"""
import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cupy as cp
import cupyx.scipy.sparse as csp
import h5py
import numpy as np
import scipy.sparse as sp

import radoptlib
from radoptlib import io as rio

from . import device, inflate

_SHUFFLE, _DEFLATE = h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE
NTHREADS = 16
BATCH = 64                      # chunks per task (one read when they lie back to back)
DEVICE_MIN = 200e6              # bytes; the decoder takes 0.15 s to start


def _filters(ds):
    pl = ds.id.get_create_plist()
    return [pl.get_filter(i)[0] for i in range(pl.get_nfilters())]


def _chunks(ds):
    out = []
    ds.id.chunk_iter(lambda c: out.append((c.chunk_offset[0], c.filter_mask, c.byte_offset, c.size)))
    return out


def _read_ds(ds, fd, pool):
    flt = _filters(ds)
    if ds.chunks is None or len(ds.shape) != 1 or flt not in ([_SHUFFLE, _DEFLATE], [_DEFLATE]):
        return ds[()]
    n, cs, dt = ds.shape[0], ds.chunks[0], ds.dtype
    isz = dt.itemsize
    out = np.empty(n, dt)
    ob = out.view(np.uint8)
    shuffle = flt[0] == _SHUFFLE

    def one(c, raw=None):
        off, mask, pos, size = c
        if raw is None:
            raw = os.pread(fd, size, pos)
        if len(raw) != size:
            raise IOError('short read of a chunk')
        # filter_mask bit i set: filter i of the pipeline was skipped for this chunk
        defl_i, shuf_i = (1, 0) if shuffle else (0, None)
        b = raw if mask & (1 << defl_i) else zlib.decompress(raw)
        k = min(cs, n - off)                                  # an edge chunk is stored full size
        if shuffle and not mask & (1 << shuf_i):
            a = np.frombuffer(b, np.uint8, count=cs * isz).reshape(isz, cs)[:, :k].T
            ob[off * isz:(off + k) * isz].reshape(k, isz)[...] = a
        else:
            ob[off * isz:(off + k) * isz] = np.frombuffer(b, np.uint8, count=k * isz)
        return k

    def many(group):
        # the chunks of a group in file order; when they lie back to back, one read for all of them
        lo, hi = group[0][2], group[-1][2] + group[-1][3]
        if all(group[i + 1][2] == group[i][2] + group[i][3] for i in range(len(group) - 1)):
            buf = os.pread(fd, hi - lo, lo)
            if len(buf) != hi - lo:
                raise IOError('short read of a chunk')
            mv = memoryview(buf)
            return sum(one(c, mv[c[2] - lo:c[2] - lo + c[3]]) for c in group)
        return sum(one(c) for c in group)

    cl = sorted(_chunks(ds), key=lambda c: c[2])
    got = sum(pool.map(many, [cl[i:i + BATCH] for i in range(0, len(cl), BATCH)]))
    if got != n:
        raise IOError('chunks cover %d of %d entries' % (got, n))
    return out


def _read_csr(f, fd, pool, key):
    return sp.csr_matrix((_read_ds(f[key + '_data'], fd, pool), _read_ds(f[key + '_indices'], fd, pool), _read_ds(f[key + '_indptr'], fd, pool)),
                         shape=tuple(int(s) for s in f[key + '_shape'][()]))


class DeviceProblem(rio.Problem):
    """a radoptlib.Problem whose matrices Q and G were read into the device; the SciPy matrices are fetched when they are first
    asked for"""

    def __init__(self, Q, G, **fields):
        self.on_device = dict(Q=Q, G=G)
        self.lazy = {k: device.LazyCSR(M) for k, M in self.on_device.items()}
        for k, v in fields.items():
            setattr(self, k, v)

    def _get(self, k):
        return device.host(self.lazy[k]) if self.on_device is not None else self.lazy[k]

    def _set(self, k, M):
        self.to_host()
        self.lazy = dict(self.lazy, **{k: M})

    def to_host(self):
        """an ordinary problem from here on"""
        if self.on_device is not None:
            self.lazy, self.on_device = {k: self._get(k) for k in 'QG'}, None

    Q = property(lambda self: self._get('Q'), lambda self, M: self._set('Q', M))
    G = property(lambda self: self._get('G'), lambda self, M: self._set('G', M))

    def __repr__(self):
        return 'DeviceProblem(%s: %d variables, %d rows)' % (self.name, len(self.q), len(self.h))


def _device_csr(f, fd, pool, key):
    """the matrix `key` of the file on the device, or None"""
    out = []
    for k in ('_data', '_indices', '_indptr'):
        ds = f[key + k]
        if ds.chunks is None or len(ds.shape) != 1 or _filters(ds) != [_SHUFFLE, _DEFLATE] or ds.dtype not in (np.float64, np.int32):
            return None
        a = inflate.read(_chunks(ds), ds.shape[0], ds.chunks[0], ds.dtype, fd, pool)
        if a is None:
            return None
        out.append(a)
    return csp.csr_matrix(tuple(out), shape=tuple(int(s) for s in f[key + '_shape'][()]))


def _matrices_on_device(f, fd, pool):
    try:
        Q = _device_csr(f, fd, pool, 'Q')
        G = _device_csr(f, fd, pool, 'G') if Q is not None else None
        return None if G is None else (Q, G)
    except cp.cuda.memory.OutOfMemoryError:       # the host reader needs less room
        return None
    finally:
        device.trim()


def load(name_or_path, threads=None, on_device=None):
    """the problem of a name or a path.  on_device: whether its matrices are read into the device (by default files of at least
    DEVICE_MIN bytes, if nvCOMP is there)"""
    path = Path(name_or_path)
    if not (path.suffix == '.h5' and path.exists()):
        path = rio.data_dir() / (str(name_or_path) + '.h5')
    if not path.exists():
        return radoptlib.load(name_or_path)                   # not on disk: the library downloads and checks it
    fd = os.open(str(path), os.O_RDONLY)
    try:
        with h5py.File(path, 'r') as f, ThreadPoolExecutor(threads or NTHREADS) as pool:
            meta = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in f.attrs.items()}
            if not meta:
                for line in rio._read_str(f, 'data_note').splitlines():
                    if ':' in line:
                        k, v = line.split(':', 1)
                        meta[k.strip()] = v.strip()
            rd = lambda k: _read_ds(f[k], fd, pool)
            if on_device is None:
                on_device = path.stat().st_size >= DEVICE_MIN
            M = _matrices_on_device(f, fd, pool) if on_device and inflate.available() else None
            make = rio.Problem if M is None else DeviceProblem
            Q, G = M or (_read_csr(f, fd, pool, k) for k in 'QG')
            n = Q.shape[0]
            l = rd('l') if 'l' in f else np.full(n, -np.inf)
            u = rd('u') if 'u' in f else np.full(n, np.inf)
            return make(name=meta.get('name', path.stem), Q=Q, q=rd('q'), c=float(f['c'][()]),
                        G=G, h=rd('h'), l=l, u=u, info=meta,
                        format_note=rio._read_str(f, 'format_note'))
    finally:
        os.close(fd)
