"""The solver against RadOptLIB's own evaluation, on a synthetic problem and on the smallest instances of the library."""
import numpy as np
import pytest
import radoptlib

from radopt_gpu import Instance, solve


def accepted(p, r, tol):
    return radoptlib.evaluate_solution(p, r.x, r.y, r.z_l, r.z_u, tol)


def test_structure_of_small_problem(small):
    s = Instance(small).stats
    assert s['q'] == 25                          # 24 core variables and the slack of the max-type goal
    assert s['budget_groups'] == 1 and s['budget_vars'] == 60
    assert s['slacks'] == 100 + 100 + 200


def test_small_problem(small):
    r = solve(small, tol=1e-7)
    ev = accepted(small, r, 1e-7)
    assert r.status == 'OPTIMAL' and ev['ok']
    for k in ('primal_res', 'dual_res', 'gap'):      # the residuals formed on the device are the library's
        assert abs(ev[k] - r.residuals[k]) <= 1e-12 + 1e-3 * abs(ev[k])


def test_spans(spans):
    """goals on a largest minus a smallest value: their two columns leave the problem, and the polish finds the exact solution"""
    from radopt_gpu.gram_pdhg import GramPDHG
    inst = Instance(spans)
    assert inst.stats['spans'] == 6 and inst.stats['q'] == 25
    r = solve(inst, tol=1e-8)
    assert r.status == 'OPTIMAL' and accepted(spans, r, 1e-8)['ok']
    g = GramPDHG(inst, 1e-6)
    s = g.solve()
    g.tol = 1e-12
    ok, point = g.polish_rounds((s.state['u'], s.state['y'], g.K(s.state['u'])))
    assert ok and abs(g.official(*point)['objective'] - r.objective) <= 1e-7 * (1.0 + abs(r.objective))


@pytest.mark.parametrize('reuse', [True, False])
def test_update_of_spans(spans, reuse):
    """other weights and limits of the goals on a largest minus a smallest value"""
    inst = Instance(spans, reuse=reuse)
    r = solve(inst, tol=1e-8)
    n, m = len(spans.q), len(spans.h)
    q, h = spans.q.copy(), spans.h.copy()
    q[n - 18 + 2::3] *= [3.0, 0.1, 0.02, 0.2, 2.0, 0.01]         # the slack of every group is the last of its three columns
    h[m - 66 + 10::11] += 0.2                                    # the limit is the last of its eleven rows
    inst.update(q=q, h=h)
    r = solve(inst, tol=1e-8, warm_start=r)
    s = solve(Instance(inst.problem), tol=1e-8)                  # from scratch
    assert inst.stats['spans'] == 6
    assert accepted(inst.problem, r, 1e-8)['ok'] and accepted(inst.problem, s, 1e-8)['ok']
    assert abs(r.objective - s.objective) <= 1e-7 * (1.0 + abs(s.objective))


def test_spans_that_do_not_match(spans):
    """a member that bounds only one of the two columns: they stay variables, the solution is the same problem's"""
    h = spans.h.copy()
    first = len(h) - 11 * 6                                          # the first member of the first group
    h[first] += 0.5
    spans.h = h
    inst = Instance(spans)
    assert inst.stats['spans'] == 5 and inst.stats['q'] == 27
    r = solve(inst, tol=1e-8)
    assert r.status == 'OPTIMAL' and accepted(spans, r, 1e-8)['ok']


@pytest.mark.library
@pytest.mark.parametrize('name', ['rt-qp-0062', 'rt-qp-0064'])
def test_library_instance(name):
    inst = Instance(name)
    r = solve(inst, tol=1e-8)
    assert r.status == 'OPTIMAL' and accepted(inst.problem, r, 1e-8)['ok']


@pytest.mark.library
@pytest.mark.parametrize('on_device', [False, True])
def test_loader_equals_library(on_device):
    from radopt_gpu import inflate, loader
    if on_device and not inflate.available():
        pytest.skip('nvCOMP is not installed')
    a, b = loader.load('rt-qp-0062', on_device=on_device), radoptlib.load('rt-qp-0062')
    assert isinstance(a, loader.DeviceProblem) == on_device
    for M, N in ((a.Q, b.Q), (a.G, b.G)):
        assert np.array_equal(M.indptr, N.indptr) and np.array_equal(M.indices, N.indices) and np.array_equal(M.data, N.data)
    for k in ('q', 'h', 'l', 'u'):
        assert np.array_equal(getattr(a, k), getattr(b, k))


def changed(p, record, seed):
    """other penalty weights and thresholds: (q, h, (columns, diagonal entries of Q))"""
    rs = np.random.RandomState(seed)
    q, h, d, slack = p.q.copy(), p.h.copy(), p.Q.diagonal(), record['row_el']
    cols = np.unique(slack[slack >= 0])
    lin, quad = cols[p.q[cols] > 0], cols[d[cols] > 0]
    q[lin] *= rs.uniform(0.8, 1.2, len(lin))
    rows = np.where((slack >= 0) & (record['side'] != 0))[0]
    rows = rows[(p.q[slack[rows]] > 0) | (d[slack[rows]] > 0)]
    h[rows] *= rs.uniform(0.99, 1.01, len(rows))
    return q, h, (quad, d[quad] * rs.uniform(0.8, 1.2, len(quad)))


def equal(a, b):
    if hasattr(a, 'indptr'):
        return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ('indptr', 'indices', 'data'))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return np.array_equal(a, b)


@pytest.mark.parametrize('reuse', [True, False])
def test_update(small, reuse):
    inst = Instance(small, reuse=reuse)
    r = solve(inst, tol=1e-8)
    for seed in (1, 2):
        q, h, separable = changed(inst.problem, inst.record, seed)
        inst.update(q=q, h=h, separable=separable)
        r = solve(inst, tol=1e-8, warm_start=r)
        s = solve(Instance(inst.problem), tol=1e-8)          # from scratch
        assert accepted(inst.problem, r, 1e-8)['ok'] and accepted(inst.problem, s, 1e-8)['ok']
        assert abs(r.objective - s.objective) <= 1e-7 * (1.0 + abs(s.objective))
        form, fresh = inst.form, Instance(inst.problem)      # the structure is that of a recovery from scratch
        assert equal(form, fresh.form)


def test_update_changes_structure(small):
    """an update that makes a slack free of cost: the rules are applied again, nothing stale is used"""
    inst = Instance(small, reuse=True)
    solve(inst)
    q = small.q.copy()
    slack = inst.record['row_el']
    lin = np.unique(slack[slack >= 0])
    lin = lin[small.q[lin] > 0][:50]
    q[lin] = 0.0
    inst.update(q=q)
    form = inst.form
    assert equal(form, Instance(inst.problem).form)
    r = solve(inst, tol=1e-8)
    assert accepted(inst.problem, r, 1e-8)['ok']
