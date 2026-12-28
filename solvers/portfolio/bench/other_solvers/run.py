#!/usr/bin/env python3
"""Runs one solver with one group of settings and appends a line per run to a CSV file.

usage: run.py DATA OUT.csv SOLVER {single|multi} [--cones power|soc] [--unit 1|n] [--threads K] [--tol EPS] [--limit SECONDS] [--set NAME=VALUE ...] [DATE ...]

DATA is the folder with the market data, which is not public. The time is the one that the solver
reports, from its first to its last step, without building the model. Objective and violation are recomputed from the raw data.
"""
import argparse
import ast
import csv
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("solver"); ap.add_argument("kind", choices=["single", "multi"])
ap.add_argument("--cones", default="soc"); ap.add_argument("--unit", default="1"); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--tol", type=float, default=1e-8); ap.add_argument("--limit", type=float); ap.add_argument("--set", action="append", default=[]); ap.add_argument("dates", nargs="*")
a = ap.parse_args()
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):  # read when the solvers are loaded
    os.environ[k] = str(a.threads)

import importlib.metadata
import numpy as np
import models
from problem import DATES, load, objective, violation

limit = a.limit or dict(single=900, multi=360)[a.kind]  # as in ../run.sh
options = {}
for s in a.set:
    k, v = s.split("=")
    try:
        options[k] = ast.literal_eval(v)
    except ValueError:  # a word
        options[k] = v
version = importlib.metadata.version({"gurobi": "gurobipy", "mosek": "Mosek"}.get(a.solver, a.solver))
done = [r[:8] for r in csv.reader(open(a.out))] if os.path.exists(a.out) else []  # so that a stopped job can go on
with open(a.out, "a", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    if not done:
        w.writerow("date kind solver cones unit tol threads options time_s time_limit_s claimed iterations objective violation".split())
    for date in a.dates or DATES:
        key = [date, a.kind, f"{a.solver}-{version}", a.cones, a.unit, str(a.tol), str(a.threads), " ".join(a.set)]
        if key in done:
            continue
        p = load(a.data, date, 10 if a.kind == "multi" else None)
        start = time.time()
        try:
            x, claimed, seconds, steps = getattr(models, f"solve_{a.solver}")(p, a.cones, p.n if a.unit == "n" else 1, a.threads, a.tol, limit, **options)
            row = [f"{seconds:.6g}", limit, claimed, steps, repr(float(objective(p, x))), f"{violation(p, x):.3g}"]
        except Exception as e:  # a crash is a result, too
            row = [f"{time.time() - start:.6g}", limit, f"error: {type(e).__name__} {e}".replace("\n", " ")[:200], "", "", ""]
        w.writerow(key + row)
        f.flush()
        print(*key, *row, flush=True)
