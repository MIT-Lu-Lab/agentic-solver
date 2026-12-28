"""Gurobi 14 on cases of PGLib-OPF, in the polar formulation, with its nonlinear barrier method. bench/run.sh starts it.

python3 bench/gurobi.py OUT.csv CASE.m...
"""
import os, sys
from pathlib import Path
from statistics import median

import gurobipy as gp
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB, nlfunc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify import table

TOLERANCE, LIMIT, RUNS = os.environ.get("TOL", "1e-6"), float(os.environ.get("LIMIT", 600)), int(os.environ.get("RUNS", 3))
THREADS = int(os.environ.get("OMP_NUM_THREADS", 8))
ENV = gp.Env(params={"OutputFlag": 0})


def read(path):
    """The buses, generators and lines in service, in per unit and radians."""
    text = Path(path).read_text()
    base = float(text.split("mpc.baseMVA")[1].split("=")[1].split(";")[0])
    bus, gen, branch, gencost = (table(text, k) for k in ("bus", "gen", "branch", "gencost"))
    buses = [b for b in bus if b[1] != 4]
    pos = {int(b[0]): k for k, b in enumerate(buses)}
    on = [k for k, g in enumerate(gen) if g[7] > 0 and int(g[0]) in pos]
    B, G = np.array(buses), np.array([gen[k] for k in on])
    L = np.array([l for l in branch if l[10] > 0 and int(l[0]) in pos and int(l[1]) in pos])
    cost = np.zeros((len(on), 3))  # constant, linear, quadratic
    for row, k in zip(cost, on):
        c = gencost[k]
        n = int(c[3])
        assert c[0] == 2 and n <= 3
        row[:n] = c[4:4 + n][::-1]
    index = lambda column: np.array([pos[int(i)] for i in column])
    y, charge = 1 / (L[:, 2] + 1j * L[:, 3]), 1j * L[:, 4] / 2
    tap = np.where(L[:, 8] == 0, 1, L[:, 8]) * np.exp(1j * np.radians(L[:, 9]))
    return dict(base=base, bus=[int(b[0]) for b in buses], gen=on, cost=cost,
                pd=B[:, 2] / base, qd=B[:, 3] / base, gs=B[:, 4] / base, bs=B[:, 5] / base, vmin=B[:, 12], vmax=B[:, 11], ref=np.flatnonzero(B[:, 1] == 3),
                at=index(G[:, 0]), pmin=G[:, 9] / base, pmax=G[:, 8] / base, qmin=G[:, 4] / base, qmax=G[:, 3] / base,
                f=index(L[:, 0]), t=index(L[:, 1]), yff=(y + charge) / abs(tap)**2, yft=-y / tap.conj(), ytf=-y / tap, ytt=y + charge,
                rate=np.where(L[:, 5] == 0, np.inf, L[:, 5]) / base, amin=np.radians(L[:, 11]), amax=np.radians(L[:, 12]))


def solve(d):
    """(status, iterations, seconds, objective, (va, vm, pg, qg) or None)"""
    m = gp.Model(env=ENV)
    m.Params.Threads, m.Params.TimeLimit = THREADS, LIMIT
    m.Params.OptimalityTarget = 1  # a local optimum, like the other solvers
    m.Params.NLBarIterLimit = 1000000
    m.Params.Presolve = 0  # faster than with presolve
    m.Params.NLBarPFeasTol = m.Params.NLBarDFeasTol = float(TOLERANCE)
    nb, ng, nl, f, t = len(d["bus"]), len(d["gen"]), len(d["f"]), d["f"], d["t"]
    pg, qg = m.addMVar(ng, lb=d["pmin"], ub=d["pmax"]), m.addMVar(ng, lb=d["qmin"], ub=d["qmax"])
    flows = [m.addMVar(nl, lb=-d["rate"], ub=d["rate"]) for _ in range(4)]  # active and reactive, at both ends
    va, vm = m.addMVar(nb, lb=-GRB.INFINITY), m.addMVar(nb, lb=d["vmin"], ub=d["vmax"])
    for i in d["ref"]:
        m.addConstr(va[i] == 0)
    m.addConstr(va[f] - va[t] >= d["amin"])
    m.addConstr(va[f] - va[t] <= d["amax"])
    A, V, F = va.tolist(), vm.tolist(), [x.tolist() for x in flows]

    def flow(i, j, own, other, p, q):
        c, s, g, b = nlfunc.cos(A[i] - A[j]), nlfunc.sin(A[i] - A[j]), other.real, other.imag
        m.addConstr(p == own.real * V[i] * V[i] + V[i] * V[j] * (g * c + b * s))
        m.addConstr(q == -own.imag * V[i] * V[i] + V[i] * V[j] * (g * s - b * c))

    for l in range(nl):
        flow(f[l], t[l], d["yff"][l], d["yft"][l], F[0][l], F[1][l])
        flow(t[l], f[l], d["ytt"][l], d["ytf"][l], F[2][l], F[3][l])
        if np.isfinite(d["rate"][l]):
            m.addConstr(F[0][l] * F[0][l] + F[1][l] * F[1][l] <= d["rate"][l]**2)
            m.addConstr(F[2][l] * F[2][l] + F[3][l] * F[3][l] <= d["rate"][l]**2)
    at = lambda index: sp.csr_matrix((np.ones(len(index)), (index, np.arange(len(index)))), shape=(nb, len(index)))
    for made, out, back, shunt, demand in ((pg, flows[0], flows[2], -d["gs"], d["pd"]), (qg, flows[1], flows[3], d["bs"], d["qd"])):
        left = at(d["at"]) @ made - at(f) @ out - at(t) @ back
        none = np.flatnonzero(shunt == 0)
        m.addConstr(left[none] == demand[none])
        for i in np.flatnonzero(shunt):
            m.addConstr(left[i] + shunt[i] * (vm[i] * vm[i]) == demand[i])
    b, c = d["base"], d["cost"]
    cost = c[:, 1] * b @ pg + c[:, 0].sum()
    m.setObjective(cost + pg @ sp.diags(c[:, 2] * b * b) @ pg if c[:, 2].any() else cost)
    m.update()
    # The starting point: voltages 1, angles 0, generators in the middle of their range. Gurobi ignores it if constraints follow.
    middle = lambda lo, hi: np.where(np.isfinite(lo) & np.isfinite(hi), (lo + hi) / 2, 0)
    here, there = d["yff"] + d["yft"], d["ytt"] + d["ytf"]
    va.PStart, vm.PStart, pg.PStart, qg.PStart = 0, 1, middle(d["pmin"], d["pmax"]), middle(d["qmin"], d["qmax"])
    for x, value in zip(flows, (here.real, -here.imag, there.real, -there.imag)):
        x.PStart = value
    m.update()
    m.optimize()
    names = {getattr(GRB.Status, k): k for k in dir(GRB.Status) if k.isupper()}
    solution = (va.X, vm.X, pg.X, qg.X) if m.SolCount else None
    return names.get(m.Status, m.Status), m.getAttr("NLBarIterCount"), m.Runtime, m.ObjVal if m.SolCount else None, solution


out, *files = sys.argv[1:]
for file in files:
    name, d, times = Path(file).stem.replace("pglib_opf_case", ""), read(file), []
    for _ in range(RUNS):
        status, iterations, seconds, objective, solution = solve(d)
        times.append(seconds)
        solved = status in ("OPTIMAL", "LOCALLY_OPTIMAL")
        if not solved:
            break
    if solved:
        va, vm, pg, qg = solution
        with open(Path(out).with_suffix("") / f"{name}.gurobi-14.{TOLERANCE}.txt", "w") as f:
            print("objective", objective, file=f)
            f.writelines(f"bus {i} {a} {v}\n" for i, a, v in zip(d["bus"], va, vm))
            f.writelines(f"gen {k} {p} {q}\n" for k, p, q in zip(d["gen"], pg, qg))
    line = f"{name},gurobi-14,{TOLERANCE},{'solved' if solved else 'failed'},{status},{iterations},{median(times):.6f},{len(times)}"
    with open(out, "a") as f:
        print(line, file=f)
    print(line)
