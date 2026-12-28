"""The row order, the clustered Gram matrix and the triangular solves against plain dense algebra."""
import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np
import pytest
import scipy.sparse as sp

from radopt_gpu.gram import ClusterGram
from radopt_gpu.native_loop import _lib
from radopt_gpu.ordering import similar_rows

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
    G = csp.csr_matrix(similar)
    order = cp.asnumpy(similar_rows(G.indptr, G.indices, Q, (32, 256)))
    assert np.array_equal(np.sort(order), np.arange(M))
    for n, most in ((32, 0.7), (256, 0.85)):           # (256 rows: the scattered entries alone reach 64 % of the columns)
        assert _union(similar, order, n) < most * _union(similar, np.arange(M), n)


def test_cluster_gram(similar):
    G, w = ClusterGram(similar, gain=-1.0, sizes=(256, 512)), np.random.default_rng(4).standard_normal(M)
    assert G.clusters and G.choice == 'ordered'
    for v in (w, np.where(np.arange(M) % 40 == 0, w, 0.0)):          # all rows, and a few of them
        ref = (similar.T @ sp.diags(v) @ similar).toarray()
        assert abs(cp.asnumpy(G(cp.asarray(v))) - ref).max() < 1e-12 * abs(ref).max()


@pytest.mark.parametrize('q', (5, 128, 700, 2500, 5000))
def test_factor(q):
    """the solves of an iteration, in single precision: one inverted triangle up to 4096 columns, block substitution above"""
    L, ptr = _lib(), lambda a: a.data.ptr
    X = cp.random.default_rng(q).standard_normal((q, q))
    S = X @ X.T / q + cp.eye(q)
    b, x, G = cp.arange(q, dtype=cp.float64) % 7 - 3.0, cp.empty(q), S.copy()
    h = L.ml_create(q, 0, 0, 0.0, 0.0)
    assert L.ml_factor(h, ptr(G), 2048, 4096) == 0
    L.ml_round32(h)
    L.ml_solve(h, ptr(b), ptr(x))
    L.ml_destroy(h)
    assert float(abs(S @ x - b).max()) < 1e-4
