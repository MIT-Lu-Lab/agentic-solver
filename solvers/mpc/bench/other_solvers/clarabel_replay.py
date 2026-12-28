"""Replays the recorded control steps with Clarabel; the counterpart of driver.hpp.

usage: clarabel_replay.py VERIFY WHEEL DUMP OUT [key=value ...]

VERIFY is bench/verify.py of the solver's repository (reads the dumps), WHEEL the directory with the
unpacked wheel. Building Clarabel needs Rust, so this is the binary from PyPI: it is not compiled for
the CPU of the benchmark. The times come from Clarabel's own clock: the entry "solve" of its timers,
because solution.solve_time also contains the setup and adds up the post-processing of all earlier
solves. Only the update is timed from Python, with all its overhead.
  tol=       tol_feas and tol_gap_abs (default: tolerance of the family); gap_rel= (default 0)
  method=    direct_solve_method (auto, qdldl, faer)
  equilibrate=0|1 refine=0|1 step=     scaling, iterative refinement, max_step_fraction
  max_iter= reps=
  split=1    one independent part of the problem after the other, see Split in driver.hpp: all of them, or
  stop=1     until the first one without a solution. Cutting the vectors to pieces is not on the clock
             here, like the rest of their preparation.
"""
import os
import re
import sys
import tempfile
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.dont_write_bytecode = True
sys.path[:0] = [sys.argv[2], os.path.dirname(os.path.abspath(sys.argv[1]))]
import clarabel  # noqa: E402
import verify  # noqa: E402


def split(p):
    """States and inputs of the parts with no entry of A, B, P and Pref between them."""
    links = np.block([[(p["A"] != 0) | (p["P"] != 0) | (p["Pref"] != 0), p["B"] != 0],
                      [np.zeros((p["nu"], p["nx"] + p["nu"]), bool)]])
    count, part = connected_components(sp.csr_matrix(links), directed=False)
    return [(np.flatnonzero(part[:p["nx"]] == c), np.flatnonzero(part[p["nx"]:] == c)) for c in range(count)]


def restricted(p, s, x, u):
    """Problem and instances with the states x and the inputs u only."""
    q = dict(p, nx=len(x), nu=len(u), A=p["A"][np.ix_(x, x)], B=p["B"][np.ix_(x, u)], P=p["P"][np.ix_(x, x)],
             Pref=p["Pref"][np.ix_(x, x)])
    q.update({k: p[k][x] for k in ("f", "Q", "Qref", "xmin", "xmax")})
    q.update({k: p[k][u] for k in ("R", "Rref", "umin", "umax")})
    return q, dict(x0=s["x0"][:, x], xref=s["xref"][:, :, x], uref=s["uref"][:, :, u])


class Formulation:
    """Variables (u_0, x_1, u_1, ..., x_M), rows: dynamics, bounds, thrust cones."""

    def __init__(self, p):
        nx, nu, M = p["nx"], p["nu"], p["N"] - 1
        self.p, self.M, n = p, M, (nx + nu) * M
        self.u = np.arange(M)[:, None] * (nx + nu) + np.arange(nu)
        self.x = self.u[:, :1] + nu + np.arange(nx)  # x[k] is the position of x_{k+1}
        pick = lambda index: sp.csr_matrix((np.ones(index.size), (np.arange(index.size), index.ravel())),
                                           (index.size, n))
        U, X = pick(self.u), pick(self.x)
        cost = [sp.diags(p["Q"])] * (M - 1) + [sp.csc_matrix((p["P"] + p["P"].T) / 2)]
        self.P = U.T @ sp.kron(sp.eye(M), sp.diags(p["R"])) @ U + X.T @ sp.block_diag(cost) @ X
        rows = [sp.kron(sp.eye(M), sp.csr_matrix(p["B"])) @ U
                + (sp.kron(sp.eye(M, k=-1), sp.csr_matrix(p["A"])) - sp.eye(nx * M)) @ X, U, -U]
        self.limits = [np.tile(p["umax"], M), -np.tile(p["umin"], M)]
        self.cones = [clarabel.ZeroConeT(nx * M), clarabel.NonnegativeConeT(2 * nu * M)]
        if p["state_box"]:
            rows += [X, -X]
            self.limits += [np.tile(p["xmax"], M), -np.tile(p["xmin"], M)]
            self.cones.append(clarabel.NonnegativeConeT(2 * nx * M))
        if p["mu"] > 0:
            T = -sp.csr_matrix([[0, 0, p["mu"]], [1, 0, 0], [0, 1, 0]])
            rows.append(sp.kron(sp.eye(M), T) @ U)
            self.limits.append(np.zeros(3 * M))
            self.cones += [clarabel.SecondOrderConeT(3)] * M
        self.P, self.A = sp.triu(self.P, format="csc"), sp.vstack(rows, format="csc")
        for m in self.P, self.A:
            m.eliminate_zeros()
            m.sort_indices()

    def vectors(self, s, k):
        p, M = self.p, self.M
        q = np.zeros(self.P.shape[0])
        q[self.u] = -p["Rref"] * s["uref"][k]
        q[self.x] = -p["Qref"] * s["xref"][k, 1:]
        q[self.x[-1]] = -p["Pref"] @ s["xref"][k, M]
        b = -np.tile(p["f"], (M, 1))
        b[0] -= p["A"] @ s["x0"][k]
        return q, np.concatenate([b.ravel()] + self.limits)


class Timers:
    """Clarabel's timers. It only prints them, to the standard output, so that one goes to a file."""

    def __init__(self):
        self.file = tempfile.TemporaryFile()
        os.dup2(self.file.fileno(), 1)

    def solve_times(self):
        """Seconds of the solve in every print so far."""
        self.file.seek(0)
        found = re.findall(r"^solve : ([\d.]+)(\S+)", self.file.read().decode(), re.M)
        return np.array([float(v) * {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1}[unit] for v, unit in found])


def main():
    p, runs = verify.load(sys.argv[3])
    s, out = next(iter(runs.values())), sys.argv[4]
    opt = dict(a.split("=") for a in sys.argv[5:])
    st = clarabel.DefaultSettings()
    st.verbose, st.max_threads, st.presolve_enable = False, 1, False
    st.tol_feas = st.tol_gap_abs = float(opt.pop("tol", p["tol"]))
    st.tol_gap_rel = float(opt.pop("gap_rel", 0))
    st.direct_solve_method = opt.pop("method", st.direct_solve_method)
    st.equilibrate_enable = opt.pop("equilibrate", "1") == "1"
    st.iterative_refinement_enable = opt.pop("refine", "1") == "1"
    st.max_step_fraction = float(opt.pop("step", st.max_step_fraction))
    st.max_iter = int(opt.pop("max_iter", st.max_iter))
    reps, one_by_one, stop = int(opt.pop("reps", 5)), opt.pop("split", "0") == "1", opt.pop("stop", "0") == "1"
    assert not opt, f"unknown options {opt}"
    assert one_by_one or not stop, "stop=1 without split=1"
    assert not (one_by_one and p["mu"] > 0), "the thrust cone couples the inputs"

    timers, parts = Timers(), []
    for x, u in split(p) if one_by_one else [(np.arange(p["nx"]), np.arange(p["nu"]))]:
        q, t = restricted(p, s, x, u) if one_by_one else (p, s)
        form = Formulation(q)
        steps = [form.vectors(t, k) for k in range(p["K"])]
        solver = clarabel.DefaultSolver(form.P, steps[0][0], form.A, steps[0][1], form.cones, st)
        parts.append((u, form, steps, solver))
    outer, update, rows, timed = np.zeros((reps, p["K"], len(parts))), np.zeros((reps, p["K"], len(parts))), [], []
    inputs = np.zeros((p["K"], p["N"] - 1, p["nu"]))
    for rep in range(-1, reps):
        for k in range(p["K"]):
            results = []
            for i, (_, _, steps, solver) in enumerate(parts):
                q, b = steps[k]
                t = time.perf_counter()
                solver.update(q=q, b=b)
                t_update = time.perf_counter() - t
                t = time.perf_counter()
                results.append(solver.solve())
                t_solve = time.perf_counter() - t
                if rep >= 0:
                    solver.print_timers()
                    timed.append((rep, k, i))
                    outer[rep, k, i], update[rep, k, i] = t_solve, t_update
                if stop and results[-1].status != clarabel.SolverStatus.Solved:
                    break
            solved = len(results) == len(parts) and all(r.status == clarabel.SolverStatus.Solved for r in results)
            row = int(solved), sum(r.iterations for r in results)
            if rep < 0:
                rows.append(row)
                for (u, form, _, _), r in zip(parts, results) if solved else ():
                    inputs[k][:, u] = np.array(r.x)[form.u]
            else:
                assert row == rows[k], f"step {k} differs between the passes"
    solve, timed = np.zeros(outer.shape), tuple(np.transpose(timed))
    solve[timed] = timers.solve_times()
    assert (solve[timed] < outer[timed]).all() and np.median(solve[timed] / outer[timed]) > 0.8, \
        "Clarabel's clock disagrees with Python's"
    solve, update = solve.sum(2), update.sum(2)
    with open(out + ".csv", "w") as f:
        for k, row in enumerate(rows):
            print(k, *row, *(f"{t * 1e6:.4f}" for t in (*solve[:, k], *update[:, k])), sep=",", file=f)
    inputs.tofile(out + ".u")


main()
