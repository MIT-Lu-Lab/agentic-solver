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

"""Device helpers of the set-up: fast uploads, sparse kernels whose results equal SciPy's entry by entry, and device
copies of host matrices that several stages of a solve share.

  upload(a)            host array -> device array, page-locked in place (or through pinned buffers)
  rowsum, rowcount, rowmaxabs   exact or correctly ordered row reductions of a CSR matrix
  share / shared       a device CSR matrix kept for a later consumer, keyed by the host matrix object
  LazyCSR              host stand-in of a matrix that lives on the device
"""
import gc

import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import scipy.sparse as sp

_K = {}
_SHARED = {}
CHUNK = 1 << 28                                   # bytes


def upload(a):
    a = np.ascontiguousarray(a)
    out = cp.empty(a.shape, a.dtype)
    n = a.size
    if n * a.itemsize < (1 << 24):
        out.set(a)
        return out
    try:                                          # the source pinned where it is (cudaHostRegister): one DMA, no staging
        cp.cuda.runtime.hostRegister(a.ctypes.data, a.nbytes, 0)
    except Exception:
        pass
    else:
        try:
            out.set(a)
            cp.cuda.Stream.null.synchronize()
        finally:
            cp.cuda.runtime.hostUnregister(a.ctypes.data)
        return out
    flat, oflat = a.reshape(-1), out.reshape(-1)
    ch = max(1, CHUNK // a.itemsize)
    if 'mem' not in _K:
        _K['mem'] = [cp.cuda.alloc_pinned_memory(CHUNK) for _ in range(2)]
        _K['st'] = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    st = _K['st']
    for k, i in enumerate(range(0, n, ch)):
        j = min(n, i + ch)
        s = st[k % 2]
        s.synchronize()                           # the buffer's last copy has left it
        b = np.frombuffer(_K['mem'][k % 2], a.dtype, j - i)
        b[...] = flat[i:j]
        oflat[i:j].set(b, stream=s)
    for s in st:
        s.synchronize()
    return out


def _kern(name, src, inp, outp):
    if name not in _K:
        _K[name] = cp.ElementwiseKernel(inp, outp, src, 'radopt_' + name)
    return _K[name]


def rowsum(ptr, idx, data, x):
    """y_i = sum_j data_j x[idx_j] (row i, left to right), as csr_matvec"""
    m = ptr.size - 1
    y = cp.empty(m, cp.float64)
    _kern('rowsum', 'double s_ = 0.0; for (long long j = ptr[i]; j < ptr[i + 1]; ++j) s_ = __dadd_rn(s_, __dmul_rn(d[j], x[c[j]])); y = s_;',
          'raw I ptr, raw J c, raw float64 d, raw float64 x', 'float64 y')(ptr, idx, data, x, y)
    return y


def rowcount(ptr, idx, data, x):
    m = ptr.size - 1
    y = cp.empty(m, cp.int64)
    _kern('rowcount', 'long long s_ = 0; for (long long j = ptr[i]; j < ptr[i + 1]; ++j) s_ += (d[j] != 0.0 && x[c[j]] != 0); y = s_;',
          'raw I ptr, raw J c, raw float64 d, raw T x', 'int64 y')(ptr, idx, data, x, y)
    return y


def rowmaxabs(ptr, data):
    m = ptr.size - 1
    y = cp.empty(m, cp.float64)
    _kern('rowmaxabs', 'double m_ = 0.0; for (long long j = ptr[i]; j < ptr[i + 1]; ++j) { double v = fabs(d[j]); if (v > m_) m_ = v; } y = m_;',
          'raw I ptr, raw float64 d', 'float64 y')(ptr, data, y)
    return y


def is_lazy(M):
    return getattr(type(M), 'is_lazy_csr', False)


def host(M):
    """the SciPy matrix of M (fetched if M is a LazyCSR)"""
    return M._radopt_host() if is_lazy(M) else M


def problem_matrix(p, k):
    """the device copy of the matrix k ('Q' or 'G') of the problem p: the one it was read into (loader.DeviceProblem), or
    the one share() keeps, or None"""
    d = getattr(p, 'on_device', None)
    return d[k] if d is not None else shared(getattr(p, k))


def times_rows(T, A):
    """T @ A for a host CSR matrix T with few rows and a matrix A that may be a LazyCSR: only the rows of A that T refers to
    are fetched"""
    if not is_lazy(A):
        return T @ A
    e = np.unique(T.indices)
    S = sp.csr_matrix((T.data, np.searchsorted(e, T.indices), T.indptr), shape=(T.shape[0], len(e)))
    d = A._d
    r = select(d.indptr, d.indices, d.data, A.shape, rows=e)
    return S @ sp.csr_matrix(r[:3], shape=r[3])


def share(key, M):
    _SHARED[id(key)] = (key, M)


def shared(key):
    if is_lazy(key):
        return key._d
    e = _SHARED.get(id(key))
    return e[1] if e is not None and e[0] is key else None


def trim():
    """gives the memory CuPy's pool caches back to the device: the native library allocates outside the pool"""
    cp.cuda.Stream.null.synchronize()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


def release():
    """drops every kept device copy (of an earlier instance)"""
    _SHARED.clear(); _ARR.clear()


def product_sum(Gd, A, Gu):
    """(Gd @ A + Gu).tocsr() of scipy on the device, entry by entry, for Gd with at most one entry per row: scipy's
    product (csr_matmat) writes a row of Gd A as the products g a_j in the reverse order of the row of A, and the sum of
    two matrices that are not both canonical (csr_binop_csr_general) writes a row in the reverse order of first
    appearance (the entries of the first matrix, then those of the second), dropping zeros; so a row of the result is the
    row of Gu reversed, then g times the row of A in its order, zeros dropped.  That holds when no column appears twice in
    a row, in both parts or twice in the row of Gu (checked; None is returned otherwise, and the caller uses scipy).  Returns (data, indices, indptr) on the device with scipy's index dtype, or None."""
    Gd = sp.csr_matrix(Gd); Gu = sp.csr_matrix(Gu)
    A = A if is_lazy(A) else sp.csr_matrix(A)
    m = Gd.shape[0]
    nd = np.diff(Gd.indptr)
    if nd.max(initial=0) > 1:
        return None
    ap_, ai, ax = arrays(A)
    ap = ap_.astype(cp.int64)
    up_, ui, ux = upload(Gu.indptr.astype(np.int64)), upload(Gu.indices), upload(Gu.data)
    one = nd == 1
    e = np.full(m, -1, np.int64); e[one] = Gd.indices[Gd.indptr[:-1][one]]
    g = np.zeros(m); g[one] = Gd.data[Gd.indptr[:-1][one]]
    e, g = cp.asarray(e), cp.asarray(g)
    na = cp.where(e >= 0, ap[cp.maximum(e, 0) + 1] - ap[cp.maximum(e, 0)], 0)
    nu = up_[1:] - up_[:-1]
    ra = cp.repeat(cp.arange(m), na)
    offa = cp.cumsum(na) - na
    sa = ap[e[ra]] + (cp.arange(int(na.sum())) - offa[ra])
    va = g[ra] * ax[sa]                                   # one product each, as in csr_matmat (0 + g a)
    ca = ai[sa]
    ru = cp.repeat(cp.arange(m), nu)
    offu = up_[:-1]
    k_in = cp.arange(int(nu.sum())) - offu[ru]
    su = offu[ru] + (nu[ru] - 1 - k_in)                   # the row of Gu reversed
    vu, cu = ux[su], ui[su]
    # no column twice in a row (in both parts, or twice in the row of Gu)
    if len(cu):
        nc = Gu.shape[1]
        key = cp.concatenate([ra.astype(cp.int64) * nc + ca, ru.astype(cp.int64) * nc + cu])
        ks = cp.sort(key)
        if bool((ks[1:] == ks[:-1]).any()):
            return None
        del key, ks
    del sa, su, k_in
    trim()
    ka, ku = va != 0, vu != 0
    ca_n = cp.bincount(ra[ka], minlength=m); cu_n = cp.bincount(ru[ku], minlength=m)
    ptr = cp.zeros(m + 1, cp.int64); ptr[1:] = cp.cumsum(ca_n + cu_n)
    nnz = int(ptr[-1])
    data = cp.empty(nnz, cp.float64); idx = cp.empty(nnz, ai.dtype)
    # positions: Gu part first (its nonzero entries in reversed order), then the A part
    # rank of a kept entry within its row = (kept entries before it in the row)
    cku = cp.cumsum(ku.astype(cp.int64)); start_u = cp.zeros(m + 1, cp.int64); start_u[1:] = cp.cumsum(cu_n)
    ranku = cku - 1 - start_u[ru]
    posu = ptr[ru] + ranku
    data[posu[ku]] = vu[ku]; idx[posu[ku]] = cu[ku]
    cka = cp.cumsum(ka.astype(cp.int64)); start_a = cp.zeros(m + 1, cp.int64); start_a[1:] = cp.cumsum(ca_n)
    ranka = cka - 1 - start_a[ra]
    posa = ptr[ra] + cu_n[ra] + ranka
    data[posa[ka]] = va[ka]; idx[posa[ka]] = ca[ka]
    it = np.int32 if max(nnz, Gu.shape[1], m) < np.iinfo(np.int32).max else np.int64   # scipy's choice (checked)
    return data, idx.astype(it), ptr.astype(it)


def scale(K, dl, dr, host=True):
    """(sp.diags(dl) @ K @ sp.diags(dr)).tocsr() of scipy, entry by entry, formed on the device: returns (host CSR or
    None, device CSR), or None when the emulation does not apply (the caller then uses scipy).
    scipy's product (csr_matmat) writes row i of diag(dl) K as dl_i K_ij (0 + the product: exact) in the reverse order
    of the row, dropping zeros, and the product with diag(dr) reverses it again: so the result is K with every entry
    (dl_i K_ij) dr_j, in K's order, zeros dropped.  That holds when no column repeats in a row of K (checked on the
    device), dl and dr are finite and positive (a zero would empty a row or column of the diagonal factor before any
    product) and the entries of K are finite; index arrays int32 as scipy's for K with int32 indices and fewer than 2^31
    entries."""
    lz = is_lazy(K)
    K = K if (sp.isspmatrix_csr(K) or lz) else None
    if K is None:
        return None
    Kd_ = K._d if lz else K                   # dtypes from the device copy of a stand-in (nothing fetched)
    if Kd_.indices.dtype != np.int32 or Kd_.indptr.dtype != np.int32 or K.nnz >= 2 ** 31 - 1:
        return None
    dl = np.asarray(dl, np.float64); dr = np.asarray(dr, np.float64)
    if not (np.isfinite(dl).all() and np.isfinite(dr).all() and (dl > 0).all() and (dr > 0).all()):
        return None
    m, n = K.shape
    ptr, idx, dat = arrays(K)
    if not bool(cp.isfinite(dat).all()):
        return None
    rows = cp.repeat(cp.arange(m, dtype=cp.int64), cp.diff(ptr.astype(cp.int64)))
    key = cp.sort(rows * n + idx)
    if key.size > 1 and bool((key[1:] == key[:-1]).any()):
        return None
    del key
    if 'scale' not in _K:
        _K['scale'] = cp.ElementwiseKernel('float64 a, float64 l, float64 r', 'float64 v', 'v = __dmul_rn(__dmul_rn(l, a), r);', 'radopt_dscale')
    v = _K['scale'](dat, cp.asarray(dl)[rows], cp.asarray(dr)[idx])
    keep = v != 0
    if bool(keep.all()):
        vd, vi, vp = v, idx, ptr
    else:
        vd, vi = v[keep], idx[keep]
        vp = cp.zeros(m + 1, cp.int32); vp[1:] = cp.cumsum(cp.bincount(rows[keep], minlength=m)).astype(cp.int32)
    del rows, keep
    Kd = csp.csr_matrix((vd, vi, vp), shape=(m, n))
    Kh = sp.csr_matrix((cp.asnumpy(vd), cp.asnumpy(vi), cp.asnumpy(vp)), shape=(m, n)) if host else None
    return Kh, Kd


def select(ptr, idx, data, shape, rows=None, cols=None, host=True):
    """scipy's M[rows][:, cols] (rows: None or any integer array, row selection; cols: None or a strictly increasing
    integer array) for a CSR matrix M on the device (ptr, idx, data): the selected rows in the given order, and in each
    the entries whose column is selected, in their order, renumbered by the position of the column in cols (as
    csr_row_index and csr_column_index1/2 do for increasing unique cols).  Returns host (data, indices, indptr, shape),
    indices and indptr with M's index dtype, or None when cols is not strictly increasing."""
    m, n = shape
    ptr64 = ptr.astype(cp.int64)
    if rows is not None:
        r = cp.asarray(np.asarray(rows, np.int64))
        cnt = ptr64[r + 1] - ptr64[r]
        optr = cp.zeros(len(r) + 1, cp.int64); optr[1:] = cp.cumsum(cnt)
        rr = cp.repeat(cp.arange(len(r)), cnt)
        src = ptr64[r][rr] + (cp.arange(int(optr[-1])) - optr[:-1][rr])
        idx, data, ptr64, m = idx[src], data[src], optr, len(r)
        del src, rr
    if cols is not None:
        cols = np.asarray(cols, np.int64)
        if len(cols) > 1 and not (np.diff(cols) > 0).all():
            return None
        cmap = cp.full(n, -1, cp.int64); cmap[cp.asarray(cols)] = cp.arange(len(cols))
        nc = cmap[idx]; sel = nc >= 0
        erow = cp.repeat(cp.arange(m, dtype=cp.int64), cp.diff(ptr64))
        cnt = cp.bincount(erow[sel], minlength=m)
        ptr64 = cp.zeros(m + 1, cp.int64); ptr64[1:] = cp.cumsum(cnt)
        idx, data, n = nc[sel], data[sel], len(cols)
    it = ptr.dtype
    if not host:
        return data, idx.astype(it, copy=False), ptr64.astype(it, copy=False), (m, n)
    # cast on the device (integers, exact) so that the narrower arrays are fetched
    return cp.asnumpy(data), cp.asnumpy(idx.astype(it, copy=False)), cp.asnumpy(ptr64.astype(it, copy=False)), (m, n)


_ARR = {}


def arrays(M):
    """the device copies (indptr, indices, data) of the host CSR matrix M, uploaded once and kept for this very object
    (forget(M) or forget() releases them)"""
    e = _ARR.get(id(M))
    if e is not None and e[0] is M:
        return e[1]
    if is_lazy(M):                                # a stand-in of a device matrix: its own arrays
        return (M._d.indptr, M._d.indices, M._d.data)
    s_ = shared(M)
    if s_ is not None and same_layout(s_, M):       # a device copy made where M was formed (share): no upload
        r = (s_.indptr, s_.indices, s_.data)
        _ARR[id(M)] = (M, r)
        return r
    r = (upload(M.indptr), upload(M.indices), upload(M.data))
    _ARR[id(M)] = (M, r)
    return r


def forget(M=None):
    if M is None:
        _ARR.clear()
    else:
        _ARR.pop(id(M), None)


def vstack_rows(parts, ncols, keep=False, lazy=False):
    """scipy's sp.vstack([M_1[rows_1], M_2[rows_2], ...]).tocsr() for CSR matrices given on the device as
    (indptr, indices, data, shape) with rows (an integer array) each: the selected rows in order (csr_row_index), the
    blocks one after another (_compressed_sparse_stack: data and indices concatenated, indptr offset).  Index arrays
    int32 when every block's are and the result has fewer than 2^31 entries and columns (scipy's choice), else int64.
    Returns the host CSR matrix."""
    sel = [select(p_, i_, d_, sh, rows, None, host=False) for (p_, i_, d_, sh), rows in parts]
    nnz = sum(int(x[0].size) for x in sel)
    i32 = all(x[1].dtype == np.int32 and x[2].dtype == np.int32 for x in sel) and max(nnz, ncols) < np.iinfo(np.int32).max
    it = np.int32 if i32 else np.int64
    data = cp.concatenate([x[0] for x in sel])
    idx = cp.concatenate([x[1].astype(it) for x in sel])
    off, ptrs = 0, [cp.zeros(1, it)]
    for x in sel:
        ptrs.append(x[2][1:].astype(it) + off); off += int(x[0].size)
    ptr = cp.concatenate(ptrs)
    m = sum(x[3][0] for x in sel)
    if lazy:                                  # no host copy: the stand-in of the device matrix (LazyCSR)
        return LazyCSR(csp.csr_matrix((data, idx, ptr), shape=(m, ncols)))
    M = sp.csr_matrix((cp.asnumpy(data), cp.asnumpy(idx), cp.asnumpy(ptr)), shape=(m, ncols))
    if keep:                                  # and its device copy (cupyx), the same arrays
        return M, csp.csr_matrix((data, idx, ptr), shape=(m, ncols))
    return M


def abs_sums(K):
    """for the host CSR matrix K: (the row sums of |K|, the column sums of |K|) as scipy forms them from
    Ka = abs(K) (row sums: Ka @ ones, each row left to right from 0; column sums: ones @ Ka, each column over the rows
    in order from 0), on the device.  An entry |k| * 1.0 is |k| exactly.  None when K repeats a column in a row (then the
    host's later steps would differ) -- checked."""
    ptr, idx, dat = arrays(K)
    m, n = K.shape
    rows = cp.repeat(cp.arange(m, dtype=cp.int64), cp.diff(ptr.astype(cp.int64)))
    key = cp.sort(rows * n + idx)
    if key.size > 1 and bool((key[1:] == key[:-1]).any()):
        return None
    del key, rows
    a = cp.abs(dat)
    if not bool(cp.isfinite(a).all()):
        return None
    # rows: scipy reduces the minor axis by np.add.reduceat over the stored entries of Ks, in which the zeros of
    # |K| were dropped; numpy sums a segment as its first entry + the pairwise sum of the rest
    keep = a != 0
    pk = cp.zeros(m + 1, cp.int64)
    pk[1:] = cp.cumsum(cp.bincount(cp.repeat(cp.arange(m, dtype=cp.int64), cp.diff(ptr.astype(cp.int64)))[keep], minlength=m))
    r = rowsum_np(pk, a[keep])
    T = csp.csr_matrix((a, idx, ptr), shape=(m, n)).T.tocsr()      # entries of a column in row order (one per row)
    c = rowsum(T.indptr.astype(cp.int64), T.indices, T.data, cp.ones(m))
    return cp.asnumpy(r), cp.asnumpy(c)


_PW = r"""
__device__ double radopt_pw(const double* a, long long n) {      // numpy's pairwise sum (loops_utils.h), PW_BLOCKSIZE 128
    if (n < 8) {
        double res = -0.0;
        for (long long i = 0; i < n; ++i) res = __dadd_rn(res, a[i]);
        return res;
    } else if (n <= 128) {
        double r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3], r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        long long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            r0 = __dadd_rn(r0, a[i + 0]); r1 = __dadd_rn(r1, a[i + 1]); r2 = __dadd_rn(r2, a[i + 2]); r3 = __dadd_rn(r3, a[i + 3]);
            r4 = __dadd_rn(r4, a[i + 4]); r5 = __dadd_rn(r5, a[i + 5]); r6 = __dadd_rn(r6, a[i + 6]); r7 = __dadd_rn(r7, a[i + 7]);
        }
        double res = __dadd_rn(__dadd_rn(__dadd_rn(r0, r1), __dadd_rn(r2, r3)), __dadd_rn(__dadd_rn(r4, r5), __dadd_rn(r6, r7)));
        for (; i < n; ++i) res = __dadd_rn(res, a[i]);
        return res;
    } else {
        long long n2 = n / 2;
        n2 -= n2 % 8;
        return __dadd_rn(radopt_pw(a, n2), radopt_pw(a + n2, n - n2));
    }
}
"""


def rowsum_np(ptr, data):
    """np.add.reduceat(data, ptr[:-1]) for the nonempty segments (0 for an empty one), on the device: each segment its
    first entry + numpy's pairwise sum of the rest"""
    m = ptr.size - 1
    y = cp.empty(m, cp.float64)
    if 'rowsum_np' not in _K:
        _K['rowsum_np'] = cp.ElementwiseKernel('raw int64 ptr, raw float64 d', 'float64 y',
            'long long p0 = ptr[i], n = ptr[i + 1] - p0; y = n == 0 ? 0.0 : __dadd_rn(d[p0], radopt_pw(&d[p0 + 1], n - 1));',
            'radopt_rowsum_np', preamble=_PW)
    _K['rowsum_np'](ptr, data, y)
    return y


def to_device(M):
    """cupyx's csr_matrix(M) for a host CSR matrix M with int32 index arrays, its arrays uploaded by upload() (or taken from
    arrays(M), whose entry is then released): the same arrays; the constructor from device arrays and the one from a
    host matrix give the same matrix (index dtype kept: int32)"""
    if is_lazy(M):
        return M._d
    if M.indices.dtype != np.int32 or M.indptr.dtype != np.int32:
        return csp.csr_matrix(M)
    p_, i_, d_ = arrays(M)
    forget(M)
    return csp.csr_matrix((d_, i_, p_), shape=M.shape)


def same_layout(Md, M):
    """the device CSR matrix Md has the dtypes, sizes and shape of the host CSR matrix M (a shared copy is used for M
    only then; its entries are M's by construction where it was shared)"""
    if is_lazy(M):
        return Md is M._d
    return (tuple(Md.shape) == tuple(M.shape) and Md.data.dtype == M.data.dtype and Md.indices.dtype == M.indices.dtype
            and Md.indptr.dtype == M.indptr.dtype and int(Md.data.size) == M.data.size and int(Md.indices.size) == M.indices.size
            and int(Md.indptr.size) == M.indptr.size)


def sorted_rows(ptr, idx):
    """True when the columns of every row are nondecreasing (scipy's has_sorted_indices), on the device"""
    nnz = int(idx.size)
    if nnz < 2:
        return True
    bad = idx[1:] < idx[:-1]
    start = cp.zeros(nnz + 1, bool)
    start[ptr.astype(cp.int64)] = True                    # position k + 1 starts a row: the pair (k, k + 1) spans two rows
    return not bool((bad & ~start[1:nnz]).any())


def _same(x):
    return x


class LazyCSR:
    """host stand-in for a CSR matrix that is held on the device (cupyx csr Md, not changed afterwards): shape, nnz,
    dtype and indptr without fetching the entries; any other use fetches the whole matrix once, the arrays of Md as
    they are (what scale(..., host=True) would have returned), and goes on with it.  Pickled as that scipy
    matrix."""
    is_lazy_csr = True

    def __init__(self, Md):
        self._d, self._h, self._p = Md, None, None
        self.shape = tuple(int(x) for x in Md.shape)
        self.nnz = int(Md.data.size)
        self.dtype = np.dtype(Md.data.dtype)

    @property
    def indptr(self):
        if self._h is not None:
            return self._h.indptr
        if self._p is None:
            self._p = cp.asnumpy(self._d.indptr)
        return self._p

    def _radopt_host(self):
        if self._h is None:
            d = self._d
            self._h = sp.csr_matrix((cp.asnumpy(d.data), cp.asnumpy(d.indices), self.indptr), shape=self.shape)
        return self._h

    def __getattr__(self, k):
        if k.startswith('__') or k in ('_d', '_h', '_p'):
            raise AttributeError(k)
        return getattr(self._radopt_host(), k)

    def tocsr(self, copy=False):
        return self

    def astype(self, dtype, copy=True):
        return self if np.dtype(dtype) == self.dtype else self._radopt_host().astype(dtype)

    def __abs__(self):
        return abs(self._radopt_host())

    def __matmul__(self, x):
        return self._radopt_host() @ x

    def __getitem__(self, k):
        return self._radopt_host()[k]

    def __reduce__(self):
        return (_same, (self._radopt_host(),))
