#!/usr/bin/env python3
"""tables.py: prints the tables of README.md and more, from results/summary.json and results/extra.csv (written by collect.py)."""
import csv
import json
import os
import sys
from collections import defaultdict
from statistics import median

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
OURS = "tap"
RG = ["1e-04", "1e-06", "1e-10"]
NAMES = {"tap-b": "tap-b", "tap-b-pool": "tap-b (thread pool)", "bfw-tapb": "tap-b (Frank–Wolfe)", "opentnm-igp-ipow": "open-TNM (iGP)",
         "opentnm-greedy-ipow": "open-TNM (Greedy)", "opentnm-itapas": "open-TNM (iTAPAS)", "task-tapas": "TAsK (TAPAS)",
         "task-bstep": "TAsK (Algorithm B)", "bfw-task": "TAsK (Frank–Wolfe)"}


def load():
    cells = defaultdict(list)
    with open(os.path.join(ROOT, "results", "extra.csv")) as f:
        for r in csv.DictReader(f):
            cells[r["split"], r["instance"], int(r["threads"]), r["solver"], r["target_rg"]].append(r)
    return cells


def value(rows):
    """median seconds if every run was solved, else None"""
    return median(float(r["time_s"]) for r in rows) if rows and all(r["status"] == "solved" for r in rows) else None


def show(rows):
    if not rows:
        return ""
    v = value(rows)
    if v is None:
        bad = next(r for r in rows if r["status"] != "solved")
        return "failed" if bad["status"] == "failed" else f"> {float(bad['time_limit_s']):g}"
    return f"{v:.4f}" if v < 0.1 else f"{v:.2f}" if v < 10 else f"{v:.1f}"


def full(cells, split, threads):
    """every solver on every network at every RG"""
    out = ["| Network | Solver | Runs | " + " | ".join("RG " + x.replace("e-0", "e-") for x in RG) + " |", "|---|---|---|---|---|---|"]
    for i in dict.fromkeys(k[1] for k in cells if k[0] == split and k[2] == threads):
        solvers = [s for s in dict.fromkeys(k[3] for k in cells if k[1] == i and k[2] == threads) if ":" not in s and "@" not in s]
        for s in sorted(solvers, key=lambda s: (s != OURS, value(cells[split, i, threads, s, "1e-06"]) or 1e9, value(cells[split, i, threads, s, "1e-04"]) or 1e9)):
            rows = [cells.get((split, i, threads, s, x), []) for x in RG]
            text = [show(r) for r in rows]
            if s == OURS:
                text = [f"**{t}**" for t in text]
            runs = [str(len(r)) for r in rows]
            out.append(f"| {i} | {s} | {runs[0] if len(set(runs)) == 1 else ', '.join(runs)} | " + " | ".join(text) + " |")
    return "\n".join(out)


def seconds(t):
    return f"{t:.3g} s" if 1 <= t < 100 else f"{t:.0f} s" if t >= 100 else f"{t:.2f} s" if t >= 0.1 else f"{1e3 * t:.3g} ms"


def main_table(cells):
    """ours against the fastest baseline at RG 1e-6; with several threads, a baseline that is faster with 1 thread counts too"""
    out = ["| Network | Ours, 1 thread | Fastest alternative | Speedup | Ours, 8 threads | Fastest alternative | Speedup |", "|:---|---:|---:|---:|---:|---:|---:|"]
    names = dict.fromkeys(k[:2] for k in cells)
    ours = {(i, t): value(cells.get((split, i, t, OURS, "1e-06"), [])) for split, i in names for t in (1, 8)}
    for split, i in sorted(names, key=lambda k: (k[0] != "heldout", -ours[k[1], 1])):
        row = f"| {i}{' (new)' if split == 'heldout' else ''} |"
        for t in (1, 8):
            base = [(value(cells[k]), k[3]) for k in list(cells) if k[:2] == (split, i) and k[2] <= t and k[4] == "1e-06" and k[3] != OURS and ":" not in k[3] and "@" not in k[3]]
            b, solver = min(x for x in base if x[0] is not None)
            row += f" {seconds(ours[i, t])} | {seconds(b)}, {NAMES[solver]} | {b / ours[i, t]:.{0 if b / ours[i, t] >= 10 else 1}f}× |"
        out.append(row)
    return "\n".join(out)


def summary(split):
    """mean times, speedups and solved counts from results/summary.json"""
    with open(os.path.join(ROOT, "results", "summary.json")) as f:
        rows = [r for r in json.load(f)["comparisons"] if r["split"] == split]
    out = ["| Solver | Time | Our speedup | Solved |", "|:---|---:|---:|---:|"]
    line = lambda name, r, n, x: f"| {name} | {seconds(r['mean_time_s'])} | {x} | {r['solved']} of {n} |"
    out.append(line("Our solver", rows[0]["ours"], rows[0]["instances_compared"], ""))
    for r in sorted(rows, key=lambda r: r["speedup"]):
        out.append(line(NAMES[r["baseline"]], r["baseline_stats"], r["instances_compared"], f"{r['speedup']:,.0f}×"))
    return "\n".join(out)


def ablation(cells):
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    from ablation import VARIANTS
    cols = [("ChicagoSketch", 1), ("ChicagoRegional", 1), ("ChicagoRegional", 8)]
    out = ["| Without | " + " | ".join(f"{i}, {t} thread{'s' * (t > 1)}" for i, t in cols) + " |", "|---|---|---|---|"]
    base = [value(cells.get(("dev", i, t, "tap:full", "1e-06"), [])) for i, t in cols]
    for name, (what, _, _) in VARIANTS.items():
        rows = [cells.get(("dev", i, t, "tap:" + name, "1e-06"), []) for i, t in cols]
        if not any(rows):
            continue
        text = []
        for r, b in zip(rows, base):
            v = value(r)
            done = sum(x["status"] == "solved" for x in r)
            text.append("" if not r else f"{done} of {len(r)} solved in {float(r[0]['time_limit_s']):g} s" if v is None else show(r) + (f" ({v / b:.2f}x)" if b and name != "full" else ""))
        out.append(f"| {what} | " + " | ".join(text) + " |")
    return "\n".join(out)


def main():
    cells = load()
    tables = {"heldout networks, 1 thread": summary("heldout"), "dev networks, 1 thread": summary("dev"), "every network": main_table(cells), "ablation": ablation(cells)}
    for split in ("heldout", "dev"):
        for t in (1, 8):
            tables[f"every solver on the {split} networks, {t} thread{'s' * (t > 1)}"] = full(cells, split, t)
    for name, text in tables.items():
        print(f"\n## {name}\n\n{text}")


if __name__ == "__main__":
    main()
