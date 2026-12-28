"""Score a solution with the evaluator of GO Competition Challenge 1, whose files are used unmodified.

evaluate.py evaluator_dir scenario_dir solution_dir [processes]

evaluator_dir holds the evaluator's evaluation.py and data.py (they need NumPy). solution2 may come in several parts
(solution2.*), as scopf writes them; every outage has to appear exactly once.
"""
import contextlib
import glob
import io
import multiprocessing as mp
import os
import sys

tool, scenario, solution = sys.argv[1:4]
processes = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count()
sys.path.insert(0, tool)
import numpy
if not hasattr(numpy, "float_"): numpy.float_ = numpy.float64  # the evaluator was written for NumPy 1
import data
import evaluation


def find(ext):
    name = f"{scenario}/case.{ext}"
    return name if os.path.exists(name) else f"{scenario}/../case.{ext}"


problem = data.Data()
with contextlib.redirect_stdout(io.StringIO()):
    for ext in ("raw", "rop", "con", "inl"):
        getattr(problem, ext).read(find(ext))
    e = evaluation.Evaluation()
    e.set_data(problem)
    e.set_params()
    normal = evaluation.Solution1()
    normal.read(f"{solution}/solution1.txt", e.num_bus, e.num_gen)
    e.set_solution1(normal)
    e.eval_base()
base = e.obj
block = evaluation.get_ctg_block_size(e.num_bus, e.num_gen)


def work(name):
    """Score the outages of one file: objective, largest violations, infeasibility, labels."""
    with open(name) as h:
        lines = sum(1 for _ in h)
    if lines % block:
        raise SystemExit(f"{name}: {lines} lines, not a multiple of {block}")
    labels = []
    state = evaluation.Solution2()
    e.obj = 0.0
    with contextlib.redirect_stdout(io.StringIO()), open(name) as h:
        for _ in range(lines // block):
            state.read_next_ctg(h, e.num_bus, e.num_gen)
            e.set_solution2(state)
            labels.append(e.ctg_current)
            e.set_ctg_data()
            e.eval_ctg()
    return e.obj, e.max_nonobj_viol, e.infeas, labels


files = [f for f in glob.glob(f"{solution}/solution2.*") if os.path.getsize(f)]
with mp.get_context("fork").Pool(processes) as pool:
    parts = pool.map(work, files, chunksize=1)
labels = [k for p in parts for k in p[3]]
complete = len(labels) == len(set(labels)) == e.num_ctg
total = base + sum(p[0] for p in parts)
violation = max([e.max_nonobj_viol] + [p[1] for p in parts])
infeasible = max([e.infeas] + [p[2] for p in parts])
print(
    f"objective {total:.4f} cost {e.cost:.4f} infeasible {infeasible} hard violation {violation:.2e} "
    f"outages {len(set(labels))} of {e.num_ctg} {'complete' if complete else 'INCOMPLETE'}"
)
