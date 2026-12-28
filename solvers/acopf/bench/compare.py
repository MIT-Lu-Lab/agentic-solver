"""Speedups of our solver from the output of bench/run.sh, and a check of all solutions with tools/verify.py.

python3 bench/compare.py OUT.csv [FOLDER WITH THE CASES]

Geometric means over the cases that both solvers ran at the same tolerance. A case that was not solved counts as ten minutes.
"""
import csv, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify import check

LIMIT = 600
out = Path(sys.argv[1])
files = {f.stem.replace("pglib_opf_case", ""): f for f in Path(sys.argv[2]).rglob("*.m")} if len(sys.argv) > 2 else {}
mean = lambda times: math.exp(sum(map(math.log, times)) / len(times))
runs = {}
for r in csv.DictReader(open(out)):
    time = float(r["time_s"]) if r["result"] == "solved" else LIMIT
    runs.setdefault((r["tolerance"], r["solver"]), {})[r["case"]] = time, r["result"] == "solved"

print("| Tolerance | Solver | Cases | Solved | Time | Our time | Speedup | Largest violation |")
print("|:---|:---|---:|---:|---:|---:|---:|---:|")
for (tol, solver), theirs in sorted(runs.items()):
    ours = runs.get((tol, "acopf"), {})
    both = [c for c in theirs if c in ours]
    violation = "not checked"
    if files:
        found = [check(files[c], out.with_suffix("") / f"{c}.{solver}.{tol}.txt")[2] for c, (_, good) in theirs.items() if good]
        violation = f"{max(max(e.values()) for e in found):.1e}" if found else ""
    line = [tol, solver, len(theirs), sum(good for _, good in theirs.values()), f"{mean([t for t, _ in theirs.values()]):.4g} s"]
    if both and solver != "acopf":
        a, b = mean([ours[c][0] for c in both]), mean([theirs[c][0] for c in both])
        line += [f"{a:.4g} s", f"{b / a:.1f}×"]
    else:
        line += ["", ""]
    print("|", " | ".join(map(str, line + [violation])), "|")
