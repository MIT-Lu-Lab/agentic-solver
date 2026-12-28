"""Compute headline numbers from results/. Usage: python bench/summarize.py [REPO]

Standard library only. Speedup = ratio of the geometric means of the times; a run that did not solve the problem counts with the time limit.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def geomean(times):
    return math.exp(sum(map(math.log, times)) / len(times))


def summarize(root):
    root = Path(root)
    problem = json.loads((root / "problem.json").read_text(encoding="utf-8"))
    split = {r["instance"]: r["split"] for r in read_csv(root / "results/instances.csv")}
    ours = next(s["name"] for s in problem["solvers"] if s["role"] == "ours")
    baselines = [s["name"] for s in problem["solvers"] if s["role"] == "baseline"]

    runs = defaultdict(list)
    for r in read_csv(root / "results/results.csv"):
        ok = r["status"] == "solved"
        runs[r["solver"], r["instance"]].append((float(r["time_s"] if ok else r["time_limit_s"]), ok))

    def stats(solver, instances):
        times = [median(t for t, _ in runs[solver, i]) for i in instances]
        return {
            "solved": sum(all(ok for _, ok in runs[solver, i]) for i in instances),
            "mean_time_s": geomean(times),
        }

    comparisons = []
    for name in ("heldout", "dev"):
        members = sorted(i for i, s in split.items() if s == name)
        for b in baselines:
            common = [i for i in members if runs.get((ours, i)) and runs.get((b, i))]
            if not common:
                continue
            a, c = stats(ours, common), stats(b, common)
            comparisons.append({
                "split": name,
                "baseline": b,
                "instances_compared": len(common),
                "instances_in_split": len(members),
                "ours": a,
                "baseline_stats": c,
                "speedup": c["mean_time_s"] / a["mean_time_s"],
            })
    return {
        "problem": problem["problem"],
        "ours": ours,
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    repo = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    result = summarize(repo)
    if not result["comparisons"]:
        sys.exit("No comparable results found, summary.json was not written.")
    (repo / "results/summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for c in result["comparisons"]:
        n = c["instances_compared"]
        print(f"{c['split']:8} vs {c['baseline']}: {c['speedup']:.2f}x, solved "
              f"{c['ours']['solved']}/{n} vs {c['baseline_stats']['solved']}/{n}")
