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
compressed data: 11-12 s for the 2 GB of rt-qp-0091).  Here the chunk index of each dataset is read once, the raw chunks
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

import h5py
import numpy as np
import scipy.sparse as sp

import radoptlib
from radoptlib import io as rio

_SHUFFLE, _DEFLATE = h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE
NTHREADS = 16
BATCH = 64                      # chunks per task (one read when they lie back to back)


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


def load(name_or_path, threads=None):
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
            Q = _read_csr(f, fd, pool, 'Q')
            n = Q.shape[0]
            l = rd('l') if 'l' in f else np.full(n, -np.inf)
            u = rd('u') if 'u' in f else np.full(n, np.inf)
            return rio.Problem(name=meta.get('name', path.stem), Q=Q, q=rd('q'), c=float(f['c'][()]),
                               G=_read_csr(f, fd, pool, 'G'), h=rd('h'), l=l, u=u, info=meta,
                               format_note=rio._read_str(f, 'format_note'))
    finally:
        os.close(fd)
