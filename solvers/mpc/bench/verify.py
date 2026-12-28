#!/usr/bin/env python3
"""Independent check of the solutions written by bench_<name> --dump FILE.

For every step and solver this recomputes, in double precision and without using any solver code,
  prim  |w - P(w + l / rho)|_inf: violation of the constraints and of complementarity,
  dual  |grad L|_inf: stationarity of the Lagrangian,
where w stands for the inputs and states obtained by rolling out the returned inputs, l for the
returned multipliers, P for the projection onto the constraints and rho for TinyMPC's penalty.
These are the quantities behind TinyMPC's primal and dual residual. A sample of the instances is
also solved to high accuracy with Clarabel, which gives the true feasibility status, the error of
the first input and the suboptimality.

usage: verify.py FILE... [--ref M] [--steps OUT]

M is the number of steps per run compared with Clarabel. Files of the same configuration (names that
differ in the suffix _o3 or _euclid only) are evaluated together. OUT receives one line per step with
  objective  of the inputs and the states obtained by rolling them out,
  primal     their distance to the box and to the cone in the maximum norm, in which both solvers
             measure it; unlike prim it does not depend on the multipliers,
  gap        (objective - optimum) / max(1, |optimum|), negative if the violation of the constraints
             pays off, empty if the instance is infeasible.
"""
import argparse
import itertools
import os
import re

import numpy as np
import scipy.sparse as sp


def load(path):
    """Problem data and runs of a dump. Runs are called PROTOCOL/SOLVER."""
    b = open(path, "rb").read()
    nx, nu, N, K, nruns = map(int, np.frombuffer(b, np.int32, 5))
    names = [b[20 + 32 * i:52 + 32 * i].rstrip(b"\0").decode() for i in range(nruns)]
    o, p = 20 + 32 * nruns, dict(nx=nx, nu=nu, N=N, K=K)
    for key, shape in dict(A=(nx, nx), B=(nx, nu), f=(nx,), Q=(nx,), R=(nu,), P=(nx, nx),
                           Qref=(nx,), Rref=(nu,), Pref=(nx, nx), umin=(nu,), umax=(nu,),
                           xmin=(nx,), xmax=(nx,), misc=(4,)).items():
        n = int(np.prod(shape))
        p[key] = np.frombuffer(b, np.float64, n, o).reshape(shape).copy()
        o += 8 * n
    p["state_box"], p["mu"], p["tol"], p["rho"] = p.pop("misc")
    step = [("x0", nx), ("xref", (N, nx)), ("uref", (N - 1, nu))]
    res = [("x", (N, nx)), ("u", (N - 1, nu)), ("lu", (N - 1, nu)), ("lx", (N, nx)),
           ("lc", (N - 1, nu)), ("iter", 1), ("status", 1)]

    def table(fields):
        nonlocal o
        t = np.dtype([(n, np.int32 if n in ("iter", "status") else np.float32, s) for n, s in fields])
        a = np.frombuffer(b, t, K, o)
        o += t.itemsize * K
        return {n: a[n].astype(float) for n, _ in fields}

    runs = {name: {**table(step), **table(res)} for name in names}
    assert o == len(b), "unexpected file size"
    return p, runs


def project_cone(w, mu):
    r, z = np.hypot(w[..., 0], w[..., 1]), w[..., 2]
    t = np.where(mu * r <= -z, 0, (mu * r + z) / (1 + mu * mu))
    s = mu * t / np.where(r > 0, r, 1)
    out = np.stack([s * w[..., 0], s * w[..., 1], t], -1)
    return np.where((r <= mu * z)[..., None], w, out)


def rollout(p, s):
    x = np.zeros((p["K"], p["N"], p["nx"]))
    x[:, 0] = s["x0"]
    for k in range(p["N"] - 1):
        x[:, k + 1] = x[:, k] @ p["A"].T + s["u"][:, k] @ p["B"].T + p["f"]
    return x


def residuals(p, s):
    """prim, dual and |x - rollout(u)|_inf of every step."""
    K, N, rho = p["K"], p["N"], p["rho"]
    x, u = rollout(p, s), s["u"]
    z = np.clip(u + s["lu"] / rho, p["umin"], p["umax"])
    lam_u, prim = s["lu"], np.abs(u - z).max((1, 2))
    if p["mu"] > 0:
        z = project_cone(u + s["lc"] / rho, p["mu"])
        lam_u = lam_u + s["lc"]
        prim = np.maximum(prim, np.abs(u - z).max((1, 2)))
    lam_x = np.zeros_like(x)
    if p["state_box"]:
        z = np.clip(x + s["lx"] / rho, p["xmin"], p["xmax"])
        lam_x = s["lx"]
        prim = np.maximum(prim, np.abs(x - z)[:, 1:].max((1, 2)))
    c = x[:, -1] @ p["P"].T - s["xref"][:, -1] @ p["Pref"].T + lam_x[:, -1]
    dual = np.zeros(K)
    for k in range(N - 2, -1, -1):
        g = p["R"] * u[:, k] - p["Rref"] * s["uref"][:, k] + lam_u[:, k] + c @ p["B"]
        dual = np.maximum(dual, np.abs(g).max(1))
        c = p["Q"] * x[:, k] - p["Qref"] * s["xref"][:, k] + lam_x[:, k] + c @ p["A"]
    return prim, dual, np.abs(x - s["x"]).max((1, 2))


def violation(p, s):
    """Distance of inputs and states to box and cone in the maximum norm, for every step."""
    x, u = rollout(p, s), s["u"]
    v = np.maximum(u - p["umax"], p["umin"] - u).max((1, 2))
    if p["state_box"]:
        v = np.maximum(v, np.maximum(x - p["xmax"], p["xmin"] - x)[:, 1:].max((1, 2)))
    if p["mu"] > 0:  # the smallest t for which a change of all components by up to t suffices
        a, z = np.abs(u[..., :2]), u[..., 2]
        lo, hi = np.zeros_like(z), np.abs(u).max(-1)
        for _ in range(60):
            t = (lo + hi) / 2
            inside = np.hypot(*np.moveaxis(np.maximum(a - t[..., None], 0), -1, 0)) <= p["mu"] * (z + t)
            lo, hi = np.where(inside, lo, t), np.where(inside, t, hi)
        v = np.maximum(v, hi.max(1))
    return np.maximum(v, 0)


class Reference:
    """Sparse formulation in (u, x_1..x_{N-1}) for Clarabel."""

    def __init__(self, p):
        import clarabel
        self.c, self.p = clarabel, p
        nx, nu, M = p["nx"], p["nu"], p["N"] - 1
        self.nU, self.nX = nu * M, nx * M
        self.H = sp.block_diag([sp.kron(sp.eye(M), sp.diags(p["R"]))] + [sp.diags(p["Q"])] * (M - 1)
                               + [sp.csc_matrix((p["P"] + p["P"].T) / 2)], format="csc")
        rows = [sp.hstack([sp.kron(sp.eye(M), p["B"]),
                           sp.kron(sp.eye(M, k=-1), p["A"]) - sp.eye(self.nX)])]
        self.cones, box = [clarabel.ZeroConeT(self.nX)], []
        box.append(sp.hstack([sp.eye(self.nU), sp.csc_matrix((self.nU, self.nX))]))
        if p["state_box"]:
            box.append(sp.hstack([sp.csc_matrix((self.nX, self.nU)), sp.eye(self.nX)]))
        for b in box:
            rows += [b, -b]
            self.cones.append(clarabel.NonnegativeConeT(2 * b.shape[0]))
        if p["mu"] > 0:
            T = -np.array([[0, 0, p["mu"]], [1, 0, 0], [0, 1, 0]])
            rows.append(sp.hstack([sp.kron(sp.eye(M), T), sp.csc_matrix((3 * M, self.nX))]))
            self.cones += [clarabel.SecondOrderConeT(3)] * M
        self.G = sp.vstack(rows, format="csc")
        self.cache = {}

    def q(self, s, k):
        p, N = self.p, self.p["N"]
        return np.concatenate([(-p["Rref"] * s["uref"][k]).ravel(),
                               (-p["Qref"] * s["xref"][k, 1:N - 1]).ravel(),
                               -p["Pref"] @ s["xref"][k, N - 1]])

    def solve(self, s, k):
        """Status and solution; runs of the same protocol share their instances."""
        key = b"".join(s[f][k].tobytes() for f in ("x0", "xref", "uref"))
        if key not in self.cache:
            self.cache[key] = self._solve(s, k)
        return self.cache[key]

    def _solve(self, s, k):
        p, M, c = self.p, self.p["N"] - 1, self.c
        eq = -np.tile(p["f"], (M, 1))
        eq[0] -= p["A"] @ s["x0"][k]
        rhs = [eq.ravel(), np.tile(p["umax"], M), -np.tile(p["umin"], M)]
        if p["state_box"]:
            rhs += [np.tile(p["xmax"], M), -np.tile(p["xmin"], M)]
        if p["mu"] > 0:
            rhs.append(np.zeros(3 * M))
        st = c.DefaultSettings()
        st.verbose = False
        st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-10
        st.max_threads = 1
        r = c.DefaultSolver(sp.triu(self.H, format="csc"), self.q(s, k), self.G,
                            np.concatenate(rhs), self.cones, st).solve()
        return str(r.status), np.array(r.x)

    def cost(self, s, k, v):
        return 0.5 * v @ (self.H @ v) + self.q(s, k) @ v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", type=int, default=20)
    ap.add_argument("--steps")
    args = ap.parse_args()
    steps = open(args.steps, "w") if args.steps else None
    if steps:
        print("config,protocol,solver,step,iters,status,objective,primal,gap,feasible", file=steps)
    print("config,protocol,solver,steps,solved,iter_max,prim_max,dual_max,prim_p50,dual_p50,"
          "rollout_max,primal_max,ref_steps,ref_infeasible,infeasible_accepted,feasible_missed,"
          "u0_err_max,u0_err_mean,gap_rel_max,u0_err_max_common,u0_err_mean_common")
    config = lambda path: re.sub(r"_(o3|euclid)$", "", os.path.basename(path))
    for name, paths in itertools.groupby(sorted(args.files, key=lambda f: (config(f), f)), config):
        p, runs = None, {}
        for path in paths:
            q, more = load(path)
            p = p or q
            assert all(np.allclose(p[k], q[k], 1e-9, 1e-9) for k in p), "different problems"
            runs.update(more)
        ref = Reference(p) if args.ref else None
        solved = lambda run: runs[run]["status"][:, 0] == 0
        # Errors on the steps solved by TinyMPC and ampc: both face the same instance there.
        common = np.ones(p["K"], bool)
        for run in ("trace/tinympc-native", "trace/ampc"):
            if run in runs:
                common &= solved(run)
        for run, s in runs.items():
            prim, dual, roll = residuals(p, s)
            primal, x, ok = violation(p, s), rollout(p, s), solved(run)
            protocol, solver = run.split("/")
            sel = np.unique(np.linspace(0, p["K"] - 1, min(args.ref, p["K"])).astype(int)) \
                if args.ref else []
            err, err_common, gap, infeasible, accepted, missed = [], [], [], 0, 0, 0
            for k in sel:
                status, v = ref.solve(s, k)
                feasible = "Solved" in status
                infeasible += not feasible
                accepted += ok[k] and not feasible
                missed += feasible and not ok[k]
                mine = ref.cost(s, k, np.concatenate([s["u"][k].ravel(), x[k, 1:].ravel()]))
                if feasible:
                    fs = ref.cost(s, k, v)
                    g = (mine - fs) / max(1.0, abs(fs))
                if feasible and ok[k]:
                    err.append(np.abs(v[:p["nu"]] - s["u"][k, 0]).max())
                    if common[k] and protocol == "trace":
                        err_common.append(err[-1])
                    gap.append(abs(g))
                if steps:
                    print(f"{name},{protocol},{solver},{k},{int(s['iter'][k, 0])},"
                          f"{int(s['status'][k, 0])},{mine:.6g},{primal[k]:.3g},"
                          f"{f'{g:.2g}' if feasible else ''},{int(feasible)}", file=steps)
            m = lambda a, f=np.max: f(a) if len(a) else np.nan
            print(f"{name},{protocol},{solver},{p['K']},{ok.sum()},{int(s['iter'].max())},"
                  f"{m(prim[ok]):.2e},{m(dual[ok]):.2e},{m(prim[ok], np.median):.2e},"
                  f"{m(dual[ok], np.median):.2e},{m(roll[ok]):.1e},{m(primal[ok]):.2e},{len(sel)},"
                  f"{infeasible},{accepted},{missed},{m(err):.2e},{m(err, np.mean):.2e},"
                  f"{m(gap):.1e},{m(err_common):.2e},{m(err_common, np.mean):.2e}", flush=True)


if __name__ == "__main__":
    main()
