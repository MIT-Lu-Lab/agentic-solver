#!/usr/bin/env python3
"""Compares runs of ucsolve with the Gurobi baseline.

usage: compare.py RUN.txt... [-l LONGER_RUN.txt...] [-b BASELINE_DIR] [-i | -m] [-g GAP]
  RUN.txt       output of bench/run.sh; of several runs the median counts, instance by instance
  -l            runs with a longer time limit, for the instances that the others leave open. The limit does not
                change the course of a solve, so with 3600 s here both solvers have had the same limit.
  BASELINE_DIR  JSON-lines files of bench/julia/baseline.jl (default results/gurobi_9474F)
  -i            also list every instance
  -m            the same as Markdown tables

Speedup = solve time of Gurobi / solve time of ucsolve, both without reading the file. An instance that
is not closed within the time limit counts with the time limit, for either solver, so one that neither
closes has a speedup of 1.
"""
import argparse, glob, json, math, re

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="+"); ap.add_argument("-l", nargs="+", default=[])
ap.add_argument("-b", default="results/gurobi_9474F"); ap.add_argument("-i", action="store_true"); ap.add_argument("-m", action="store_true"); ap.add_argument("-g", type=float, default=1e-4)
ap.add_argument("--limit", type=float, default=3600, help="time limit of both solvers in seconds")
a = ap.parse_args()

def read(path):
    r = {}
    for line in open(path):
        m = re.search(r"data/(\S+)\.json\.gz read \S+ solve (\S+) root \S+ obj (\S+) bound (\S+) gap (\S+) nodes (\S+) violation (\S+)", line)
        if m: r[m[1]] = dict(t=float(m[2]), obj=float(m[3]), bound=float(m[4]), gap=float(m[5]), viol=float(m[7]))
        elif m := re.match(r"FAIL data/(\S+)\.json\.gz", line): r[m[1]] = dict(t=math.inf, obj=math.inf, bound=-math.inf, gap=math.inf, viol=0.0)
        else: print("no result:", line.strip())
    return r

closed = lambda gap: gap <= a.g * (1 + 1e-6)
def median(runs, n):
    R = sorted((r[n] for r in runs if n in r), key=lambda r: (not closed(r["gap"]), r["t"]))
    return R, dict(R[len(R) // 2], viol=max(r["viol"] for r in R), bound=max(r["bound"] for r in R), obj=min(r["obj"] for r in R))

runs, longer = [read(f) for f in a.run], [read(f) for f in a.l]
ours, spread = {}, []
for n in runs[0]:
    R, ours[n] = median(runs, n)
    if closed(R[-1]["gap"]): spread.append(R[-1]["t"] / R[0]["t"])
    if not closed(ours[n]["gap"]) and any(n in r for r in longer): ours[n] = median(longer, n)[1]
ref = {}
for f in glob.glob(a.b + "/*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        ref[r["name"]] = r

cls = lambda n: n.split("/")[1] if n.startswith("pglib-uc") else n.split("/")[0]
rows, contradictions, worst = [], [], 0.0
for n, r in ours.items():
    g = ref.get(n)
    worst = max(worst, r["viol"])
    solved_g = bool(g) and g.get("status") == "OPTIMAL"
    if g and g.get("obj") is not None:
        tol = 1e-9 * abs(g["obj"])
        if r["bound"] > g["obj"] + tol or g["bound"] > r["obj"] + tol: contradictions.append(n)
    s = closed(r["gap"])
    rows.append((cls(n), n, (g["t_opt"] if solved_g else a.limit) if g and "t_opt" in g else None, r["t"] if s else a.limit, s, solved_g, r["gap"]))

gm = lambda v: math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")

def table(head, body, widths):
    if a.m:
        print("| " + " | ".join(head) + " |\n|---" + "|--:" * (len(head) - 1) + "|")
        for r in body: print("| " + " | ".join(r) + " |")
        print()
    else:
        for r in [head] + body: print(" ".join(x.ljust(w) if k == 0 else x.rjust(w) for k, (x, w) in enumerate(zip(r, widths))))

body = []
for c in sorted({r[0] for r in rows}) + ["all"]:
    R = [r for r in rows if c in (r[0], "all")]
    U = [r for r in R if r[2]]
    sp = sorted(r[2] / r[3] for r in U)
    if not sp: continue
    med = sp[len(sp) // 2] if len(sp) % 2 else math.sqrt(sp[len(sp) // 2 - 1] * sp[len(sp) // 2])
    body.append([c, str(len(R)), str(sum(r[4] for r in R)), str(sum(r[5] for r in R)), f"{gm([r[2] for r in U]):.2f}", f"{gm([r[3] for r in U]):.3f}", f"{gm(sp):.1f}", f"{med:.1f}",
                 f"{sp[0]:.2f}", f"{sp[-1]:.0f}", str(sum(x >= 100 for x in sp)), str(sum(x >= 10 for x in sp)), str(sum(x < 1 for x in sp))])
table(["class", "n", "closed", "Gurobi closed", "Gurobi s", "ours s", "speedup", "median", "min", "max", ">=100x", ">=10x", "<1x"], body, [10, 4, 7, 13, 9, 8, 8, 7, 7, 7, 7, 6, 4])
print("Geometric means of the times and speedups. 'closed': instances solved to the gap.\n")
for what, pick in (("neither", lambda r: not r[4] and not r[5]), ("Gurobi only", lambda r: not r[4] and r[5]), ("ucsolve only", lambda r: r[4] and not r[5])):
    print(f"- closed by {what}:", ", ".join(r[1] for r in rows if pick(r)) or "none")
print(f"- largest violation {worst:.1e}; intervals [bound, objective] that contradict Gurobi's: {', '.join(contradictions) or 'none'}")
if len(runs) > 1: print(f"- slowest over fastest of {len(runs)} runs: geometric mean {gm(spread):.2f}, largest {max(spread):.1f}")
if a.i or a.m:
    print()
    table(["instance", "Gurobi s", "ours s", "speedup", "gap reached"],
          [[r[1], f"{r[2]:.2f}{'' if r[5] else ' *'}" if r[2] else "-", f"{r[3]:.3f}{'' if r[4] else ' *'}", f"{r[2] / r[3]:.2f}" if r[2] else "-", f"{r[6]:.1e}"] for r in sorted(rows, key=lambda r: (r[0], r[1]))],
          [42, 12, 12, 9, 12])
    print("* not closed within the time limit")
