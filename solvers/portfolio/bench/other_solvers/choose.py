#!/usr/bin/env python3
"""Judges runs, and picks the settings of each solver.

usage: choose.py APS_RESULTS RUNS.csv settings.txt     from a sweep: the best settings of each solver, one line each
       choose.py APS_RESULTS RUNS.csv results.csv      from the final runs: those with the best settings, in the format of the website

APS_RESULTS is the folder results/new that ../run.sh writes. Its solver proves an upper bound for every problem. A run is accepted if its
objective is within 1e-6 of that bound (relative to max(1, bound)) and no constraint is violated by more than 1e-6. The best settings
have the smallest geometric mean time, where a run that is not accepted counts as the time limit.
"""
import csv
import math
import sys
from collections import defaultdict

TOL = 1e-6
folder, runs, out = sys.argv[1:]
rows = list(csv.DictReader(open(runs)))
bound = {}
for kind in ("single", "multi"):
    for r in csv.DictReader(open(f"{folder}/aps_{kind}.csv")):
        key = kind, r["instance"]
        bound[key] = min(bound.get(key, 1e9), float(r["objective"]) + float(r["gap"]))  # the file has the absolute gap
for r in rows:
    b = bound[r["kind"], r["date"]]
    r["gap"] = (b - float(r["objective"])) / max(1, abs(b)) if r["objective"] not in ("", "nan") else float("inf")
    r["good"] = r["gap"] <= TOL and float(r["violation"] or "inf") <= TOL and float(r["time_s"]) <= float(r["time_limit_s"])

    r["counted"] = float(r["time_s"] if r["good"] else r["time_limit_s"])

group = defaultdict(dict)
for r in rows:
    group[r["solver"], r["kind"], r["cones"], r["unit"], r["tol"], r["threads"], r["options"]][r["date"]] = r
best = {}
for k, runs in group.items():
    v = runs.values()
    mean, counted = (math.exp(sum(math.log(float(r[c])) for r in v) / len(v)) for c in ("time_s", "counted"))
    print(f"{k[1]:6s} {k[0]:16s} {' '.join(k[2:]):60s} {mean:9.3f} s, {sum(r['good'] for r in v)} of {len(v)} accepted, "
          f"worst gap {max(r['gap'] for r in v):.1e}, violation {max(float(r['violation'] or 'inf') for r in v):.0e}")
    if k[:2] not in best or (-len(v), counted) < best[k[:2]][0]:
        best[k[:2]] = (-len(v), counted), k

if out.endswith(".txt"):
    with open(out, "w") as f:
        for (solver, kind), (_, k) in sorted(best.items()):
            f.write(f"{solver.split('-')[0]} {kind} --cones {k[2]} --unit {k[3]} --tol {k[4]} --threads {k[5]}" + "".join(f" --set {o}" for o in k[6].split()) + "\n")
    print(open(out).read())
else:
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("instance split solver run step time_s time_limit_s status objective primal_res gap threads claimed".split())
        for (solver, kind), (_, k) in sorted(best.items()):
            for date, r in sorted(group[k].items()):
                late = float(r["time_s"]) >= float(r["time_limit_s"])
                w.writerow([f"{kind}/{date[:4]}-{date[4:6]}-{date[6:]}", "dev", solver, 1, "", r["time_s"], r["time_limit_s"], "time_limit" if late else "solved" if r["good"] else "failed",
                            "", r["violation"], f"{r['gap']:.3g}", r["threads"], r["claimed"]])  # no objective: the license of the data is open
