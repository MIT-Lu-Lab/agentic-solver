"""The same portfolio problem for each solver, in the formulation that suits it.

All of them share the scaling of the MOSEK baseline: the cost of a trade enters the cone, so that the objective has no huge
coefficients, and the 6 factor exposures are variables of their own, which keeps the risk term sparse.
`cones` picks how z >= x^1.5 is written: "power", one power cone, or "soc", x^2 <= s z and s^2 <= x.
`unit` is the number of parts that a holding is measured in: 1 is the whole fund, n the average position, which makes the unknowns
about 1 in size. The objective is multiplied by it.
Every solve_* returns (weights, claimed status, seconds reported by the solver, iterations)."""
import numpy as np
import scipy.sparse as sp


def standard_form(p, cones, unit):
    """min 1/2 v'Pv + q'v  s.t.  Av + s = b, s in K. Order of K: equalities, inequalities, cones of dimension 3."""
    n, T, N = p.n, p.T, p.N
    size = dict(w=n * N, a=n * N, d=n * T, z=n * T, u=6 * N, s=n * T if cones == "soc" else 0)
    at, start = {}, 0
    for k, m in size.items():
        at[k], start = start, start + m
    total = start
    eye = sp.identity(n * T, format="csr")
    pick = lambda k, M: sp.hstack([M if j == k else sp.csr_matrix((M.shape[0], m)) for j, m in size.items() if m or j == k], format="csr")
    # trades as a function of w: D_t = w_t - w_{t-1}
    step = sp.kron(sp.diags([np.ones(N), -np.ones(N)], [0, -1], shape=(T, N)), sp.identity(n), format="csr")
    fixed = np.zeros(n * T)
    fixed[:n] = -unit * p.w0
    each = sp.kron(sp.identity(N), np.full((1, n), 1 / unit), format="csr")
    factors = sp.kron(sp.identity(N), p.X.T / unit, format="csr")
    one = np.ones(N)
    eq = pick("w", factors) - pick("u", sp.identity(6 * N, format="csr"))
    ineq = [(pick("w", step) - pick("d", eye), -fixed), (-pick("w", step) - pick("d", eye), fixed),
            (pick("w", sp.identity(n * N, format="csr")) - pick("a", sp.identity(n * N, format="csr")), np.zeros(n * N)),
            (-pick("w", sp.identity(n * N, format="csr")) - pick("a", sp.identity(n * N, format="csr")), np.zeros(n * N)),
            (pick("a", each), one), (pick("w", each), p.ub[0] * one), (-pick("w", each), -p.lb[0] * one),
            (pick("u", sp.identity(6 * N, format="csr")), np.tile(p.ub[1:], N)), (-pick("u", sp.identity(6 * N, format="csr")), -np.tile(p.lb[1:], N))]
    scale = sp.diags(((p.impact / np.sqrt(unit)) ** (2 / 3)).T.ravel())  # c with z >= (c d)^1.5
    x, z, half = pick("d", scale.tocsr()), pick("z", eye), np.full(n * T, .5)
    zero = sp.csr_matrix(x.shape)
    interleave = lambda rows: sp.vstack(rows, format="csr")[np.arange(3 * n * T).reshape(3, -1).T.ravel()]
    if cones == "power":  # (z, 1, c d) with exponent 2/3
        cone = [(interleave([-z, zero, -x]), np.tile([0., 1, 0], n * T))]
    else:  # 2 a b >= c^2 as (a + b, a - b, sqrt(2) c) in the second-order cone
        s, r = pick("s", eye), np.sqrt(2)
        cone = [(interleave([-(s + .5 * z), -(s - .5 * z), -r * x]), np.zeros(3 * n * T)),
                (interleave([-x, -x, -r * s]), np.tile([.5, -.5, 0], n * T))]
    parts = [(eq, np.zeros(6 * N))] + ineq + cone
    P = sp.block_diag([sp.kron(sp.identity(N), sp.diags(2 * p.kappa * p.D / unit)), sp.csr_matrix((n * N, n * N)), sp.csr_matrix((n * T, n * T)), sp.csr_matrix((n * T, n * T)),
                       sp.kron(sp.identity(N), 2 * p.kappa * p.Sigma * unit)] + ([sp.csr_matrix((n * T, n * T))] if cones == "soc" else []), format="csc")
    q = np.concatenate([-np.tile(p.alpha, N), np.zeros(n * N), p.spread.T.ravel(), np.ones(n * T), np.zeros(6 * N), np.zeros(size["s"])])
    A = sp.vstack([M for M, _ in parts], format="csc")
    assert A.shape == (sum(len(b) for _, b in parts), total) and P.shape == (total, total)
    return dict(P=P, q=q, A=A, b=np.concatenate([b for _, b in parts]), equalities=6 * N, inequalities=sum(len(b) for _, b in ineq), cones=n * T * len(cone), kind=cones)


def weights(p, v, unit):
    return np.asarray(v[:p.n * p.N]).reshape(p.N, p.n).T / unit


def solve_clarabel(p, cones, unit, threads, tol, limit, **options):
    import clarabel as c
    f = standard_form(p, cones, unit)
    K = [c.ZeroConeT(f["equalities"]), c.NonnegativeConeT(f["inequalities"])] + [c.SecondOrderConeT(3) if cones == "soc" else c.PowerConeT(2 / 3)] * f["cones"]
    o = c.DefaultSettings()
    o.verbose, o.time_limit, o.max_threads, o.tol_gap_abs, o.tol_gap_rel, o.tol_feas = False, float(limit), threads, tol, tol, tol
    for k, v in options.items():
        setattr(o, k, v)
    r = c.DefaultSolver(sp.triu(f["P"], format="csc"), f["q"], f["A"], f["b"], K, o).solve()
    return weights(p, r.x, unit), str(r.status), r.solve_time, r.iterations


def solve_scs(p, cones, unit, threads, tol, limit, **options):
    import scs
    f = standard_form(p, cones, unit)
    K = dict(z=f["equalities"], l=f["inequalities"], **(dict(q=[3] * f["cones"]) if cones == "soc" else dict(p=[2 / 3] * f["cones"])))
    s = scs.SCS(dict(P=sp.triu(f["P"], format="csc"), A=f["A"], b=f["b"], c=f["q"]), K, eps_abs=tol, eps_rel=tol, verbose=False, max_iters=10**7, time_limit_secs=float(limit), **options)
    r = s.solve()
    return weights(p, r["x"], unit), r["info"]["status"], (r["info"]["setup_time"] + r["info"]["solve_time"]) / 1e3, r["info"]["iter"]


def solve_gurobi(p, cones, unit, threads, tol, limit, **options):
    import gurobipy as gp
    n, T, N = p.n, p.T, p.N
    with gp.Env(params=dict(OutputFlag=0)) as env, gp.Model(env=env) as m:
        m.Params.Threads, m.Params.TimeLimit, m.Params.Method = threads, limit, 2
        m.Params.BarConvTol, m.Params.BarQCPConvTol, m.Params.FeasibilityTol, m.Params.OptimalityTol = tol, tol, max(tol, 1e-9), max(tol, 1e-9)
        for k, v in options.items():
            m.setParam(k, v)
        free, inf = -gp.GRB.INFINITY, gp.GRB.INFINITY
        w, a = m.addMVar((n, N), lb=free), m.addMVar((n, N))
        d, z, s = (m.addMVar((n, T)) for _ in range(3))
        u = m.addMVar((6, N), lb=np.tile(p.lb[1:, None], N), ub=np.tile(p.ub[1:, None], N))
        x = m.addMVar((n, T))  # x = c d, so that z >= x^1.5
        c = (p.impact / np.sqrt(unit)) ** (2 / 3)
        for t in range(T):
            now, before = (w[:, t] if t < N else np.zeros(n)), (w[:, t - 1] if t else unit * p.w0)
            m.addConstr(d[:, t] >= now - before)
            m.addConstr(d[:, t] >= before - now)
            m.addConstr(x[:, t] == c[:, t] * d[:, t])
        for t in range(N):
            m.addConstr(a[:, t] >= w[:, t])
            m.addConstr(a[:, t] >= -w[:, t])
            m.addConstr(a[:, t].sum() / unit <= 1)
            m.addConstr(w[:, t].sum() / unit <= p.ub[0])
            m.addConstr(w[:, t].sum() / unit >= p.lb[0])
            m.addConstr((p.X.T / unit) @ w[:, t] == u[:, t])
        m.update()
        for xi, zi, si in zip(x.tolist(), z.tolist(), s.tolist()):
            for xt, zt, st in zip(xi, zi, si):
                m.addQConstr(xt * xt <= st * zt)
                m.addQConstr(st * st <= xt)
        risk = sum(u[:, t] @ (p.kappa * unit * p.Sigma) @ u[:, t] + w[:, t] @ sp.diags(p.kappa / unit * p.D) @ w[:, t] for t in range(N))
        m.setObjective(risk + (p.spread * d).sum() + z.sum() - sum(p.alpha @ w[:, t] for t in range(N)))
        m.optimize()
        names = {getattr(gp.GRB.Status, k): k for k in dir(gp.GRB.Status) if k.isupper()}
        return (np.array(w.X) / unit if m.SolCount else np.full((n, N), np.nan)), names[m.Status], m.Runtime, m.BarIterCount


def solve_mosek(p, cones, unit, threads, tol, limit, **options):
    """MOSEK takes no quadratic objective next to cones, so the two parts of the risk become rotated cones, as in its baseline."""
    import mosek
    f = standard_form(p, cones, unit)
    A, b, m, k = f["A"].tocsr(), f["b"], f["equalities"] + f["inequalities"], f["q"].size
    at = np.cumsum([0, p.n * p.N, p.n * p.N, p.n * p.T, p.n * p.T])  # w, a, d, z, u
    L = np.linalg.cholesky(p.kappa * p.Sigma * unit)
    with mosek.Env() as env, env.Task() as task:
        task.putintparam(mosek.iparam.num_threads, threads)
        task.putdouparam(mosek.dparam.optimizer_max_time, float(limit))
        for d in ("pfeas", "dfeas", "rel_gap"):
            task.putdouparam(getattr(mosek.dparam, f"intpnt_co_tol_{d}"), tol)
        total = k + 2 * p.N  # one more unknown for each part of the risk
        task.appendvars(total)
        task.putvarboundsliceconst(0, total, mosek.boundkey.fr, -np.inf, np.inf)
        task.putclist(range(total), np.r_[f["q"], np.ones(2 * p.N)])
        rows = A[:m].tocoo()
        task.appendcons(m)
        task.putaijlist(rows.row, rows.col, rows.data)
        task.putconboundslice(0, f["equalities"], [mosek.boundkey.fx] * f["equalities"], b[:f["equalities"]], b[:f["equalities"]])
        task.putconboundslice(f["equalities"], m, [mosek.boundkey.up] * f["inequalities"], np.full(f["inequalities"], -np.inf), b[f["equalities"]:m])
        # cones: s = b - A v, and (r, 1/2, factor * unknowns) for the risk
        C, count = -A[m:].tocoo(), 3 * f["cones"]
        task.appendafes(count + p.N * (8 + p.n + 2))
        task.putafefentrylist(C.row, C.col.astype(np.int32), C.data)
        task.putafegslice(0, count, b[m:])
        dom = task.appendquadraticconedomain(3) if cones == "soc" else task.appendprimalpowerconedomain(3, [2 / 3, 1 / 3])
        task.appendaccsseq([dom] * f["cones"], count, 0, None)
        small, large, D = task.appendrquadraticconedomain(8), task.appendrquadraticconedomain(p.n + 2), np.sqrt(p.kappa * p.D / unit)
        for t in range(p.N):
            i, j = count + t * (8 + p.n + 2), count + t * (8 + p.n + 2) + 8
            r, c = np.nonzero(L.T)
            task.putafefentrylist(np.r_[i, i + 2 + r], np.r_[k + 2 * t, at[4] + 6 * t + c].astype(np.int32), np.r_[1, L.T[r, c]])
            task.putafefentrylist(np.r_[j, j + 2 + np.arange(p.n)], np.r_[k + 2 * t + 1, t * p.n + np.arange(p.n)].astype(np.int32), np.r_[1, D])
            task.putafeg(i + 1, .5)
            task.putafeg(j + 1, .5)
            task.appendaccseq(small, i, None)
            task.appendaccseq(large, j, None)
        task.putobjsense(mosek.objsense.minimize)
        code = task.optimize()
        status = str(task.getsolsta(mosek.soltype.itr)).split(".")[-1] + ("" if code == mosek.rescode.ok else " " + str(code).split(".")[-1])
        return weights(p, task.getxx(mosek.soltype.itr), unit), status, task.getdouinf(mosek.dinfitem.optimizer_time), task.getintinf(mosek.iinfitem.intpnt_iter)
