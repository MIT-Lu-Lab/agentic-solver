"""The setup of the matrices, the row order, the Gram matrices and the triangular solves against plain linear algebra."""
import zlib

import cupy as cp
import numpy as np
import pytest
import scipy.sparse as sp

from radopt_gpu import device
from radopt_gpu.gram import ClusterGram, FoldedGram
from radopt_gpu.inflate import checksums, unshuffled
from radopt_gpu.native import lib, ptr
from radopt_gpu.ordering import similar_rows
from radopt_gpu.recovery import operator_product

M, Q, KINDS = 3000, 700, 12


@pytest.fixture(scope='module')
def similar():
    """a matrix whose rows are of a few kinds in random order: the rows of a kind share most of their columns"""
    g = np.random.default_rng(3)
    base = g.random((KINDS, Q)) < 0.12
    A = base[g.integers(0, KINDS, M)] & (g.random((M, Q)) < 0.85) | (g.random((M, Q)) < 0.004)
    A[7] = True; A[11] = False                          # a full and an empty row
    return sp.csr_matrix(A * (0.5 + g.random((M, Q))))


def _union(A, order, n):
    B = (A[order] != 0).toarray()
    return np.mean([B[i:i + n].any(axis=0).sum() for i in range(0, len(order), n)])


def test_similar_rows(similar):
    G = device.to_device(similar)
    order = cp.asnumpy(similar_rows(G.indptr, G.indices, Q, (32, 256)))
    assert np.array_equal(np.sort(order), np.arange(M))
    for n, most in ((32, 0.7), (256, 0.85)):           # (256 rows: the scattered entries alone reach 64 % of the columns)
        assert _union(similar, order, n) < most * _union(similar, np.arange(M), n)


def test_cluster_gram(similar):
    G, w = ClusterGram(device.to_device(similar), gain=-1.0, sizes=(256, 512)), np.random.default_rng(4).standard_normal(M)
    assert G.clusters and bool((cp.diff(G.sel) < 0).any())            # the rows were reordered
    for v in (w, np.where(np.arange(M) % 40 == 0, w, 0.0)):          # all rows, and a few of them
        ref = (similar.T @ sp.diags(v) @ similar).toarray()
        assert abs(cp.asnumpy(G(cp.asarray(v))) - ref).max() < 1e-12 * abs(ref).max()


def test_operator(similar):
    """K = T [A; I], and its Gram matrix with the rows that repeat a row of A merged"""
    g = np.random.default_rng(5)
    m = 2 * M
    row, scale = g.integers(0, M // 3, m), g.random(m) + 0.5
    T = sp.csr_matrix((scale, (np.arange(m), row)), shape=(m, M + Q)) + sp.csr_matrix((g.random(500), (g.integers(0, m, 500), M + g.integers(0, Q, 500))), shape=(m, M + Q))
    K = (T @ sp.vstack([similar, sp.eye(Q)])).tocsr()
    A, Td = device.to_device(similar), device.to_device(T)
    Kd = operator_product(Td, A)
    assert abs(Kd.get() - K).max() < 1e-13
    gram, w = FoldedGram(Kd, Td, M, gain=-1.0, sizes=(256, 512)), g.standard_normal(m)
    assert gram.n < M // 3 + 501
    ref = (K.T @ sp.diags(w) @ K).toarray()
    assert abs(cp.asnumpy(gram(cp.asarray(w))) - ref).max() < 1e-12 * abs(ref).max()


@pytest.mark.parametrize('dt', (np.float64, np.int32))
def test_chunks(dt):
    """the shuffle filter and the checksum of HDF5 chunks"""
    k, cs, dt = 5, 7001, np.dtype(dt)
    a = (np.random.default_rng(6).standard_normal(k * cs) * 1e6).astype(dt)
    full, stride = cs * dt.itemsize, (cs * dt.itemsize + 7) // 8 * 8
    raw = np.zeros((k, stride), np.uint8)
    raw[:, :full] = a.view(np.uint8).reshape(k, cs, -1).transpose(0, 2, 1).reshape(k, full)
    on = cp.asarray(raw)
    assert checksums(on, k, full, stride).tolist() == [zlib.adler32(r[:full]) for r in raw]
    n = k * cs - 100
    assert np.array_equal(cp.asnumpy(unshuffled(on, n, cs, stride, dt)), a[:n])


@pytest.mark.parametrize('q', (5, 128, 700, 2500, 5000))
def test_factor(q):
    """the solves of an iteration, in single precision: one inverted triangle up to 4096 columns, block substitution above"""
    L = lib()
    X = cp.random.default_rng(q).standard_normal((q, q))
    S = X @ X.T / q + cp.eye(q)
    b, x, G = cp.arange(q, dtype=cp.float64) % 7 - 3.0, cp.empty(q), S.copy()
    h = L.ml_create(q, 0, 0, 0.0, 0.0)
    assert L.ml_factor(h, ptr(G), 2048, 4096) == 0
    L.ml_round32(h)
    L.ml_solve(h, ptr(b), ptr(x))
    L.ml_destroy(h)
    assert float(abs(S @ x - b).max()) < 1e-4
