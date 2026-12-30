import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def small_problem(seed=0, nu=24, voxels=300):
    """a small QP with the structure of the library's planning problems: nonnegative core variables, a dose matrix,
    over- and under-dose slacks (quadratic and linear), hard dose limits, a dose-volume budget, a max-type goal"""
    from radoptlib.io import Problem
    rs = np.random.RandomState(seed)
    A = sp.random(voxels, nu, density=0.3, random_state=rs, data_rvs=lambda k: 0.1 + rs.rand(k)).tolil()
    for v in range(voxels):                  # no empty voxel
        A[v, rs.randint(nu)] = 0.5
    A = A.tocsr()
    ref = A @ (0.5 + rs.rand(nu))
    tumor, organ = np.arange(voxels // 3), np.arange(voxels // 3, voxels)
    rhs, slack_cost, slack_curv = [], [], []
    blocks_u, blocks_s, ns = [], [], 0

    def penalized(M, h, lin, quad):
        nonlocal ns
        k = M.shape[0]
        blocks_u.append(M); blocks_s.append((ns, k)); rhs.append(h); ns += k
        slack_cost.append(np.full(k, lin)); slack_curv.append(np.full(k, quad))
    rx = 1.1 * np.median(ref[tumor])
    penalized(-A[tumor], np.full(len(tumor), -rx), 0.0, 20.0)                 # under-dose, quadratic
    penalized(A[tumor], np.full(len(tumor), 1.02 * rx), 0.0, 10.0)            # over-dose, quadratic
    penalized(A[organ], 0.3 * ref[organ], 1.0, 0.0)                           # organ dose above a level, linear
    n = nu + ns
    G = [sp.hstack([M, sp.csr_matrix((-np.ones(k), (np.arange(k), o + np.arange(k))), shape=(k, ns))]) for M, (o, k) in zip(blocks_u, blocks_s)]
    # a budget:  sum of the excess over t in a structure at most L, no voxel above the cap
    st = organ[:60]; t, cap = 0.5 * np.median(ref[st]), 1.6 * ref[st].max()
    kb = len(st)
    # a max-type goal: one costly slack above all rows of a structure
    mx = organ[60:120]
    G = [sp.hstack([M, sp.csr_matrix((M.shape[0], kb + 1))]) for M in G]
    G.append(sp.hstack([A[st], sp.csr_matrix((kb, ns)), -sp.eye(kb), sp.csr_matrix((kb, 1))])); rhs.append(np.full(kb, t))
    G.append(sp.hstack([sp.csr_matrix((1, n)), sp.csr_matrix(np.full((1, kb), 1.0 / kb)), sp.csr_matrix((1, 1))])); rhs.append(np.array([0.15 * t]))
    G.append(sp.hstack([A[mx], sp.csr_matrix((len(mx), ns + kb)), -np.ones((len(mx), 1))])); rhs.append(np.full(len(mx), 0.2 * np.median(ref[mx])))
    G.append(sp.hstack([A[tumor], sp.csr_matrix((len(tumor), ns + kb + 1))])); rhs.append(np.full(len(tumor), 1.4 * rx))      # hard limit
    G = sp.csr_matrix(sp.vstack(G)); G.sort_indices()
    N = n + kb + 1
    D = sp.diags([1.0, -1.0], [0, 1], shape=(nu - 1, nu))
    Q = sp.block_diag([D.T @ D + 0.01 * sp.eye(nu), sp.diags(np.concatenate(slack_curv + [np.zeros(kb + 1)]))]).tocsr()
    Q.eliminate_zeros(); Q.sort_indices()
    q = np.concatenate([np.zeros(nu)] + slack_cost + [np.zeros(kb), [50.0]])
    l, u = np.zeros(N), np.full(N, np.inf)
    u[:nu] = 5.0; u[n:n + kb] = cap - t
    return Problem(name='small-%d' % seed, Q=Q, q=q, c=1.5, G=G, h=np.concatenate(rhs), l=l, u=u, info={}, format_note='')


def with_spans(p, seed=0, groups=6, members=5, nu=24):
    """the problem p with a goal on the spread of a few expressions of its first nu variables in every group: the columns t and b, at least
    the largest and at most the smallest of them, and a slack in the row that limits t - b"""
    from radoptlib.io import Problem
    rs = np.random.RandomState(seed)
    n, extra = p.G.shape[1], 3 * groups
    r, c, v, h = [], [], [], []

    def row(entries, rhs):
        for j, x in entries:
            r.append(len(h)); c.append(j); v.append(x)
        h.append(rhs)
    q, l, u = np.zeros(extra), np.full(extra, -np.inf), np.full(extra, np.inf)
    for g in range(groups):
        t, b, s = n + 3 * g, n + 3 * g + 1, n + 3 * g + 2
        for i in range(members):
            j, x, y = rs.randint(groups, nu), rs.uniform(0, 3), rs.uniform(-1, 1)
            row([(g, x), (j, y), (t, -1.0)], 0.1 * i)
            row([(g, -x), (j, -y), (b, 1.0)], -0.1 * i)
        if g % 3 == 0:                       # bounds of t and b: a member that is constant
            l[3 * g], u[3 * g + 1] = 0.0, 0.0
        row([(t, 2.0), (b, -2.0), (g, -0.3 * g - 0.1), (s, -1.0)], 0.05 * g)
        l[3 * g + 2], q[3 * g + 2] = 0.0, [0.5, 30.0, 300.0][g % 3]
    G = sp.csr_matrix(sp.vstack([sp.hstack([p.G, sp.csr_matrix((p.G.shape[0], extra))]), sp.csr_matrix((v, (r, c)), shape=(len(h), n + extra))]))
    G.sort_indices()
    Q = sp.csr_matrix(sp.block_diag([p.Q, sp.csr_matrix((extra, extra))]))
    return Problem(name=p.name + '-spans', Q=Q, q=np.concatenate([p.q, q]), c=p.c, G=G, h=np.concatenate([p.h, h]), l=np.concatenate([p.l, l]),
                   u=np.concatenate([p.u, u]), info={}, format_note='')


@pytest.fixture(params=[0, 1, 2])
def small(request):
    return small_problem(request.param)


@pytest.fixture(params=[0, 1, 2])
def spans(request):
    return with_spans(small_problem(request.param), request.param)
