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

"""An order of the rows of a sparse matrix in which rows with similar column sets are neighbors.

The pattern of a row (its columns, scaled to length one) is projected on the DIMS leading right singular directions of all
patterns (subspace iteration).  The rows are then halved recursively, every part along the principal direction of its own points,
down to the smallest of the given sizes.  The cuts are at multiples of the largest size as long as a part is larger than that, then of
the next one, so one order serves clusters of all these sizes.  It runs on the device and takes some 10 to 100 ms.
"""
import cupy as cp
import cupyx.scipy.sparse as csp
import numpy as np

DIMS, ROUNDS, POWER = 16, 3, 12


def _embed(ptr, col, n, q):
    """n x DIMS coordinates of the row patterns"""
    ln = cp.diff(ptr)
    v = cp.repeat(1.0 / cp.sqrt(cp.maximum(ln, 1).astype(cp.float32)), ln)
    W = csp.csr_matrix((v, col, ptr), shape=(n, q))
    Wt = W.T.tocsr()
    V = cp.asarray(np.random.default_rng(0).standard_normal((q, min(DIMS, q)), dtype=np.float32))
    for _ in range(ROUNDS):
        V, _r = cp.linalg.qr(Wt @ (W @ V))
    return (W @ V).astype(cp.float64)


def _principal(X, start, size):
    """for every part X[start[i] : start[i] + size[i]] the coordinates of its rows along the principal direction, and the part of every row"""
    n, k = X.shape
    nn = len(size)
    b0, c = cp.asarray(start), cp.asarray(size, cp.float64)[:, None]
    b1 = b0 + cp.asarray(size)
    node = cp.zeros(n, cp.int64); node[b0[1:]] = 1; node = cp.cumsum(node)

    def part_sums(Y):
        s = cp.zeros((n + 1, Y.shape[1])); cp.cumsum(Y, axis=0, out=s[1:])
        return s[b1] - s[b0]
    mean = part_sums(X) / c
    Z = X - mean[node]
    ia, ib = np.triu_indices(k)
    T = part_sums(Z[:, cp.asarray(ia)] * Z[:, cp.asarray(ib)])
    C = cp.empty((nn, k, k)); C[:, ia, ib] = T; C[:, ib, ia] = T
    u = cp.einsum('nii->ni', C) + 1e-3 * cp.einsum('nii->n', C)[:, None] / k + 1e-300
    for _ in range(POWER):
        u = cp.einsum('nab,nb->na', C, u)
        u /= cp.maximum(cp.sqrt((u * u).sum(axis=1, keepdims=True)), 1e-300)
    return (Z * u[node]).sum(axis=1), node


def similar_rows(ptr, col, q, sizes):
    """the order (device array of row numbers) for the CSR pattern (ptr, col; on the device) with q columns"""
    n = len(ptr) - 1
    X = _embed(ptr.astype(cp.int32), col.astype(cp.int32), n, q)
    order, start, size = cp.arange(n), np.array([0]), np.array([n])
    for leaf in sorted(sizes, reverse=True):
        while size.max() > leaf:
            key, node = _principal(X, start, size)
            o = cp.lexsort(cp.stack([key, node.astype(cp.float64)]))
            order, X = order[o], X[o]
            half = np.where(size > leaf, -(-size // (2 * leaf)) * leaf, size)      # a multiple of leaf, about the half
            cut = half < size
            start = np.sort(np.concatenate([start, (start + half)[cut]]))
            size = np.diff(np.append(start, n))
    return order
