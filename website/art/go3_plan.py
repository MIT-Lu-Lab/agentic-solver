#!/usr/bin/env python3
"""Makes data/go3_plan.json: the small grid in the page head of Challenge 3.

usage: python3 art/go3_plan.py        (needs numpy and scipy)

The grid is made up: three plants, three cities and ten equal lines. The plan covers one day by the hour and is the cheapest
one for linear power flows: which plants run and how much they produce, with a minimum output and a cost for every start,
so that no line is above its limit, also after the failure of any single line."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

LINES = [(0, 3), (0, 4), (3, 4), (3, 5), (4, 5), (3, 1), (4, 2), (5, 1), (5, 2), (1, 2)]  # plants are 0 to 2, cities 3 to 5
PRICE, LEAST, MOST, START, LIMIT = [20, 32, 45], [60, 30, 20], [190, 110, 80], [2000, 600, 200], 125
DAY = np.array([45, 42, 40, 40, 42, 50, 62, 76, 82, 82, 80, 79, 78, 77, 77, 79, 84, 93, 100, 99, 92, 80, 64, 53]) / 100
CITIES = np.array([105, 80, 85])


def flows(out):
    """power on every line per MW that enters at each bus and leaves at bus 5, without line `out`"""
    a = np.zeros((len(LINES), 6))
    for k, (i, j) in enumerate(LINES):
        if k != out: a[k, i], a[k, j] = 1, -1
    x = np.zeros((6, 6))
    x[:5, :5] = np.linalg.inv((a.T @ a)[:5, :5])
    return a @ x


cases, T = [flows(k) for k in (None, *range(len(LINES)))], len(DAY)
at = lambda t, kind, g: 9 * t + 3 * kind + g  # kinds: runs, starts, output
rows, low, high = [], [], []


def rule(terms, lo, hi):
    row = np.zeros(9 * T)
    for k, v in terms: row[k] += v
    rows.append(row); low.append(lo); high.append(hi)


for t in range(T):
    need = DAY[t] * CITIES
    rule([(at(t, 2, g), 1) for g in range(3)], need.sum(), need.sum())
    for g in range(3):
        rule([(at(t, 2, g), 1), (at(t, 0, g), -MOST[g])], -np.inf, 0)
        rule([(at(t, 2, g), 1), (at(t, 0, g), -LEAST[g])], 0, np.inf)
        rule([(at(t, 1, g), 1), (at(t, 0, g), -1), (at((t - 1) % T, 0, g), 1)], 0, np.inf)  # every day is the same
    for f in cases:
        for k in range(len(LINES)):
            base = f[k, 3:] @ need
            rule([(at(t, 2, g), f[k, g]) for g in range(3)], base - LIMIT, base + LIMIT)
cost = np.tile([0, 0, 0, *START, *PRICE], T)
best = milp(cost, constraints=LinearConstraint(np.array(rows), low, high), bounds=Bounds(0, np.tile([1] * 6 + MOST, T)), integrality=np.tile([1] * 6 + [0] * 3, T))
assert best.status == 0, best.message
x = best.x.reshape(T, 3, 3)
plan = [dict(plants=[round(p) for p in x[t, 2]], cities=[round(v) for v in DAY[t] * CITIES], loads=[round(abs(v) / LIMIT, 2) for v in cases[0] @ np.r_[x[t, 2], -DAY[t] * CITIES]]) for t in range(T)]
Path("data/go3_plan.json").write_text(json.dumps(dict(lines=LINES, hours=plan)) + "\n")
