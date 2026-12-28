#!/usr/bin/env python3
"""Makes data/go2_plan.json: the small grid in the page head of Challenge 2.

usage: python3 art/go2_plan.py        (needs numpy and scipy)

The grid is made up: two plants, three cities and six equal lines, the same as in the drawing of Challenge 1. The plan is the
cheapest one for linear power flows, over normal operation and the average of all failures of a single line. After a failure the
plants can lower their output, but raise it only a little. With flexible demand, every city can also use less power, at a price."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

LINES, LIMIT = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4)], 100
PLANTS, PRICE, RAMP = [0, 3], [20, 50], 10
CITIES, DEMAND, FLEX, GIVE_UP = [1, 2, 4], np.array([50, 70, 60]), 20, 80  # MW now, MW that a city can save, dollars per MWh


def flows(out):
    """power on every line per MW that enters at each bus and leaves at bus 4, without line `out`"""
    a = np.zeros((len(LINES), 5))
    for k, (i, j) in enumerate(LINES):
        if k != out: a[k, i], a[k, j] = 1, -1
    x = np.zeros((5, 5))
    x[:4, :4] = np.linalg.inv((a.T @ a)[:4, :4])
    return a @ x


def plan(flex):
    cases = [None, *range(len(LINES))]
    n = 5 * len(cases)  # per case: output of two plants, what three cities save
    cost, eq, eqb, ub, ubb, bounds = np.zeros(n), [], [], [], [], []
    for c, out in enumerate(cases):
        w = 1 if c == 0 else 1 / len(LINES)
        cost[5 * c:5 * c + 5] = [w * PRICE[0], w * PRICE[1]] + [w * GIVE_UP] * 3
        bounds += [(0, 200)] * 2 + [(0, flex if c else 0)] * 3
        row = np.zeros(n); row[5 * c:5 * c + 5] = 1
        eq.append(row); eqb.append(DEMAND.sum())
        f = flows(out)
        row = np.zeros((len(LINES), n)); row[:, 5 * c:5 * c + 5] = f[:, PLANTS + CITIES]
        base = f[:, CITIES] @ DEMAND
        ub += [*row, *-row]; ubb += [*(LIMIT + base), *(LIMIT - base)]
        if c:
            for g in range(2):
                row = np.zeros(n); row[5 * c + g], row[g] = 1, -1
                ub.append(row); ubb.append(RAMP)
    r = linprog(cost, np.array(ub), ubb, np.array(eq), eqb, bounds)
    assert r.status == 0, r.message
    states = []
    for x, out in zip(r.x.reshape(-1, 5), cases):
        f = flows(out)
        states.append(dict(plants=[round(p) for p in x[:2]], cities=[round(d) for d in DEMAND - x[2:]], loads=[round(100 * abs(v) / LIMIT) for v in f[:, PLANTS] @ x[:2] - f[:, CITIES] @ (DEMAND - x[2:])]))
    return dict(cost=round(np.dot(PRICE, r.x[:2])), total=round(r.fun), states=states)


data = dict(lines=LINES, price=PRICE, demand=DEMAND.tolist(), plans=dict(fixed=plan(0), flexible=plan(FLEX)))
Path("data/go2_plan.json").write_text(json.dumps(data) + "\n")
for k, v in data["plans"].items():
    print(k, v["cost"], v["total"], *(f"{s['plants']} {s['cities']} {s['loads']}" for s in v["states"]), sep="\n  ")
