#!/usr/bin/env python3
"""Replays recorded control steps with all solvers, checks every solution and writes the tables.

usage: bench.py reference WORK                          optimum of every step, once
       bench.py run WORK NAME SETTINGS                  times and solutions into WORK/NAME
       bench.py table WORK NAME RESULTS SUMMARY         check them, statistics
options:
  --ampc REPO      folder solvers/mpc; REPO/build_zen4 holds the recorded steps (dump/) and the
                   executables of ampc and TinyMPC (bin/), REPO/bench/verify.py the checks
  --fetched DIR, --build BUILD      directories of build.sh
  --filter REGEX   configurations (all)
  --copies C, --reps R, --jobs J    of a run (3, 5, 4)
  --only SETTINGS, --steps FILE     table: restrict it to these settings; also write one line per step

SETTINGS has one line for every solver: family, name in the tables, driver, options. Alternatives
(rho=0.1|1) are expanded to all combinations. The option target= selects the build of BLASFEO.
"FAMILY original" stands for ampc and TinyMPC. Runs that WORK/NAME already has are not repeated.

A step counts as solved if the solver claims it and verify.py agrees: with the states rolled out from
the inputs in double precision, the constraints hold up to the tolerance of the family and the
objective is within 1 % of the optimum (Clarabel, tolerance 1e-10). As in REPO/results.csv, a step
without a feasible point only has to meet the first condition.

Every solver runs from C fresh copies of its files on one core of its own; the time of a step is the
median over the copies of the median over the repetitions, as in REPO/bench/run_benchmarks.py.
"""
import argparse
import collections
import concurrent.futures
import csv
import functools
import itertools
import math
import os
import queue
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"icra": "random_qp", "sf": "safety_filter", "rocket": "rocket"}
SEED = "20261224"  # of the held-out safety filters and landings
BUILDS = "tinympc-native", "tinympc-ofast", "tinympc-o3"
MAX_GAP = 1e-2
COLUMNS = ("instance split solver steps feasible solved rejected common solved_common mean_us_common "
           "mean_us_all max_us max_warm_us iters_mean update_us tol solved_feasible total_us_common "
           "total_us_all total_us_feasible total_max_us total_max_warm_us settings").split()


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def load_verify(args):
    sys.dont_write_bytecode = True
    sys.path[:0] = [os.path.join(args.ampc, "bench")]
    if args.fetched:
        sys.path[:0] = [os.path.join(args.fetched, "wheel", "py")]
    import verify
    return verify


def load_steps(args, config):
    """Problem, instances and the steps that TinyMPC solves."""
    p, runs = load_verify(args).load(os.path.join(args.dumps, config))
    first = runs["trace/tinympc-native"]
    return p, {k: first[k] for k in ("x0", "xref", "uref")}, first["status"][:, 0] == 0


# ------------------------------------------------------------------------------------- reference
def reference(args, config):
    p, s, _ = load_steps(args, config)
    ref, status, optimum = load_verify(args).Reference(p), [], np.full(p["K"], np.nan)
    for k in range(p["K"]):
        text, x = ref.solve(s, k)
        status.append(text)
        if "Solved" in text:
            optimum[k] = ref.cost(s, k, x)
    np.savez(os.path.join(args.work, "reference", config), status=status, optimum=optimum)
    print(config, dict(collections.Counter(status)), flush=True)


# ------------------------------------------------------------------------------------- run
Setting = collections.namedtuple("Setting", "family words")  # words: name, driver, options


def read_settings(path):
    with open(path) as f:
        for family, *words in filter(None, (line.split("#")[0].split() for line in f)):
            alternatives = [[f"{w.split('=')[0]}={v}" for v in w.split("=")[1].split("|")] if "=" in w else [w]
                            for w in words]
            for combination in itertools.product(*alternatives):
                yield Setting(family, combination)


def physical_cores(count):
    """Usable CPUs on different physical cores, spread over the available ones."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            cores.setdefault(f.read(), str(cpu))
    cpus = list(cores.values())
    count = min(count, len(cpus))
    return [cpus[(2 * i + 1) * len(cpus) // (2 * count)] for i in range(count)]


def copy(source, target):
    """By another process: a program that Python itself has just written may still be busy."""
    subprocess.run(["cp", "-r", source, target], check=True)
    return target


def call(cpu, *command):
    r = subprocess.run(["taskset", "-c", cpu, *command], capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if r.returncode:
        raise RuntimeError(f"{' '.join(command)}: {(r.stdout + r.stderr).strip()[-300:]}")


def rival(args, config, words, cpu, tmp):
    """Runs a driver: {label: arrays}."""
    dump, out, solve, update = os.path.join(args.dumps, config), os.path.join(tmp, "out"), [], []
    _, nu, N, K, _ = np.fromfile(dump, np.int32, 5)
    driver, options = words[1], [w for w in words[2:] if not w.startswith("target=")]
    program = "_".join([driver, *(w.split("=")[1] for w in words[2:] if w.startswith("target="))])
    for i in range(args.copies):
        if driver == "clarabel":
            files = copy(os.path.join(args.fetched, "wheel", "py"), os.path.join(tmp, str(i)))
            command = [sys.executable, os.path.join(HERE, "clarabel_replay.py"),
                       os.path.join(args.ampc, "bench", "verify.py"), files]
        else:
            command = [copy(os.path.join(args.build, "bin", program), os.path.join(tmp, str(i)))]
        call(cpu, *command, dump, out, f"reps={args.reps}", *options)
        t = np.loadtxt(out + ".csv", delimiter=",")
        assert i == 0 or (t[:, :3] == rows).all(), "the copies differ"
        rows = t[:, :3]
        solve.append(t[:, 3:3 + args.reps]), update.append(t[:, 3 + args.reps:])
    u = np.fromfile(out + ".u").reshape(K, N - 1, nu)
    return {" ".join(words): dict(claim=rows[:, 1] == 1, iterations=rows[:, 2], u=u, solve=np.stack(solve, 1),
                                  update=np.stack(update, 1))}


def original(args, config, cpu, tmp):
    """Runs the executables of ampc and TinyMPC: {label: arrays}."""
    options = ["--seed", SEED] if config.endswith("-new") and not config.startswith("icra") else []
    found = {}
    for suffix in "", "_o3":
        name = config if config.startswith("icra") else config.removesuffix("-new")
        exe = os.path.join(args.ampc, "build_zen4", "bin", f"bench_{name}{suffix}")
        dump, out = os.path.join(tmp, "dump" + suffix), os.path.join(tmp, "out")
        trace = ["--trace", os.path.join(tmp, "dump")] if suffix else []
        call(cpu, exe, *options, *trace, "--reps", "0", "--dump", dump)
        if not suffix:
            with open(dump, "rb") as a, open(os.path.join(args.dumps, config), "rb") as b:
                assert a.read() == b.read(), "the recorded steps are not reproduced"
        _, runs = load_verify(args).load(dump)
        times = collections.defaultdict(list)
        for i in range(args.copies):
            call(cpu, copy(exe, os.path.join(tmp, str(i))), *options, *trace, "--reps", str(args.reps),
                 "--steps", out)
            rows = collections.defaultdict(list)
            with open(out) as f:
                for protocol, solver, _, _, _, *t in csv.reader(f):
                    if protocol == "trace":
                        rows[solver].append([float(v) for v in t])
            for solver, t in rows.items():
                times[solver].append(np.array(t))
        for solver, t in times.items():
            s = runs["trace/" + solver]
            found[solver] = dict(claim=s["status"][:, 0] == 0, iterations=s["iter"][:, 0], u=s["u"],
                                 solve=np.stack(t, 1), update=np.zeros((len(s["u"]), 1, 0)))
    return found


def run(args, configs):
    folder, cpus, failures = os.path.join(args.work, args.name), queue.SimpleQueue(), []
    for cpu in physical_cores(args.jobs):
        cpus.put(cpu)

    def one(job):
        config, words = job
        out, cpu = os.path.join(folder, config, " ".join(words) + ".npz"), cpus.get()
        try:
            with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
                found = (original(args, config, cpu, tmp) if words == ("original",) else
                         rival(args, config, words, cpu, tmp))
                np.savez(tmp + "/result.npz",
                         **{f"{label}|{key}": a for label, r in found.items() for key, a in r.items()})
                os.rename(tmp + "/result.npz", out)
        except Exception as e:  # goes to the log and to the exit code
            failures.append(job)
            print(f"FAILED {config} {' '.join(words)}: {e}", flush=True)
        cpus.put(cpu)

    jobs = [(c, s.words) for s in read_settings(args.settings) for c in configs if c.split("_")[0] == s.family]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(folder, j[0], " ".join(j[1]) + ".npz"))]
    jobs.sort(key=lambda j: -os.path.getsize(os.path.join(args.dumps, j[0])))
    for config in configs:
        os.makedirs(os.path.join(folder, config), exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, jobs))
    print(f"{len(jobs) - len(failures)} of {len(jobs)} runs")
    return bool(failures)


# ------------------------------------------------------------------------------------- table
def judge(args, config):
    """All solvers of a configuration: rows of the table with some more keys, and one line per step."""
    verify, (p, s, common) = load_verify(args), load_steps(args, config)
    optimum = np.load(os.path.join(args.work, "reference", config + ".npz"))["optimum"]
    ref, feasible, folder = verify.Reference(p), ~np.isnan(optimum), os.path.join(args.work, args.name, config)
    rows, lines = [], []
    only = args.only and {" ".join(s.words) + ".npz" for s in read_settings(args.only)}
    for file in os.listdir(folder):
        if only and file not in only:
            continue
        data = np.load(os.path.join(folder, file))
        for label in dict.fromkeys(k.split("|")[0] for k in data):
            r = {k: data[f"{label}|{k}"] for k in ("claim", "iterations", "u", "solve", "update")}
            t = dict(s, u=r["u"])
            violation, x = verify.violation(p, t), verify.rollout(p, t)
            objective = np.array([ref.cost(s, k, np.concatenate([t["u"][k].ravel(), x[k, 1:].ravel()]))
                                  for k in range(p["K"])])
            gap = (objective - optimum) / np.maximum(1, np.abs(optimum))
            solved = r["claim"] & (violation <= p["tol"] * 1.0001) & (~feasible | (np.abs(gap) <= MAX_GAP))
            solve = np.median(np.median(r["solve"], 2), 1)
            update = np.median(np.median(r["update"], 2), 1) if r["update"].size else np.full(p["K"], np.nan)
            total = solve + np.nan_to_num(update)
            rows.append(dict(
                instance=f"{NAMES[config.split('_')[0]]}/{config}", split="heldout" if "-new" in config else "dev",
                solver=label.split(" ")[0], steps=p["K"], feasible=feasible.sum(), solved=solved.sum(),
                rejected=(r["claim"] & ~solved).sum(), common=common.sum(), solved_common=(solved & common).sum(),
                mean_us_common=solve[common].mean(), mean_us_all=solve.mean(), max_us=solve.max(),
                max_warm_us=solve[1:].max(), iters_mean=r["iterations"].mean(), update_us=update[common].mean(),
                tol=p["tol"], solved_feasible=(solved & feasible).sum(), total_us_common=total[common].mean(),
                total_us_all=total.mean(), total_us_feasible=total[feasible].mean(),
                total_max_us=total.max(), total_max_warm_us=total[1:].max(),
                settings=" ".join(label.split(" ")[1:]), iterations_max=r["iterations"][solved].max(initial=0),
                violation=violation[r["claim"] & feasible].max(initial=0),
                gap=np.abs(gap[r["claim"] & feasible]).max(initial=0)))
            for k in range(p["K"]) if args.steps else ():
                claimed = r["claim"][k]
                lines.append([config, label, k, int(claimed), int(solved[k]), int(feasible[k]), int(common[k]),
                              int(r["iterations"][k]), *((f"{v[k]:.4g}" if claimed else "") for v in
                                                         (objective, violation, gap)),
                              f"{solve[k]:.4f}", f"{update[k]:.4f}"])
    return rows, lines


def fastest_build(rows):
    """TinyMPC: every time is the best of the three builds, the rest belongs to the best on the common steps."""
    kept = [r for r in rows if r["solver"] not in BUILDS]
    for instance in dict.fromkeys(r["instance"] for r in rows):
        builds = [r for r in rows if r["instance"] == instance and r["solver"] in BUILDS]
        if builds:
            best = min(builds, key=lambda r: r["mean_us_common"])
            best = dict(best, solver="tinympc-fastest-build", settings=best["solver"])
            for key in best:
                if key.startswith(("mean_", "max_", "total_")):
                    best[key] = min(r[key] for r in builds)
            kept.append(best)
    return kept


def geometric_mean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def summarize(rows):
    """Per family, split and setting: accuracy, times and the speedup of ampc. The times are geometric
    means over the sequences of the mean over the common steps (all: over all steps), total: with the update."""
    groups = collections.defaultdict(list)
    for r in rows:  # the build of TinyMPC may differ from sequence to sequence
        settings = "" if r["solver"] == "tinympc-fastest-build" else r["settings"]
        groups[r["instance"].split("/")[0], r["split"], r["solver"], settings].append(r)
    ampc = {r["instance"]: r for r in rows if r["solver"] == "ampc"}
    for (kind, split, solver, settings), g in groups.items():
        total = lambda key: sum(int(r[key]) for r in g)
        mean = lambda key: f"{geometric_mean([r[key] for r in g]):.4g}"
        out = dict(family=kind, split=split, solver=solver, settings=settings, sequences=len(g),
                   feasible_solved=f"{total('solved_feasible') / total('feasible'):.4f}",
                   worst_sequence=f"{min(r['solved_feasible'] / r['feasible'] for r in g):.4f}",
                   rejected=total("rejected"), common=total("common"), solved_common=total("solved_common"),
                   geomean_us=mean("mean_us_common"), geomean_total_us=mean("total_us_common"),
                   geomean_total_us_all=mean("total_us_all"), iterations_max=int(max(r["iterations_max"] for r in g)),
                   violation_max=f"{max(r['violation'] for r in g):.2g}", gap_max=f"{max(r['gap'] for r in g):.2g}")
        for name, key in ("speedup", "total_us_common"), ("speedup_all", "total_us_all"):
            ratio = [r[key] / ampc[r["instance"]][key] for r in g if r["instance"] in ampc]
            if ratio:
                out.update({name: f"{geometric_mean(ratio):.4g}", name + "_min": f"{min(ratio):.4g}",
                            name + "_max": f"{max(ratio):.4g}"})
        yield out


def write(path, columns, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def table(args, configs):
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        found = list(pool.map(functools.partial(judge, args), configs))
    rows = [r for part, _ in found for r in part]
    if args.steps:
        with open(args.steps, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("config solver step claim solved feasible common iterations objective violation gap "
                       "solve_us update_us".split())
            w.writerows(line for _, part in found for line in part)
    rows = sorted(fastest_build(rows), key=lambda r: (natural(r["instance"]), r["solver"], r["settings"]))
    short = lambda v: "" if isinstance(v, float) and math.isnan(v) else f"{v:.5g}" if isinstance(v, float) else v
    write(args.results, COLUMNS, [{k: short(v) for k, v in r.items()} for r in rows])
    summary = list(summarize(rows))
    write(args.summary, list(summary[0]), summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("reference", "run", "table"))
    ap.add_argument("work")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--ampc", required=True)
    ap.add_argument("--fetched")
    ap.add_argument("--build")
    ap.add_argument("--filter", default="")
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only")
    ap.add_argument("--steps")
    args = ap.parse_args()
    args.dumps = os.path.join(args.ampc, "build_zen4", "dump")
    configs = sorted((f for f in os.listdir(args.dumps)
                      if not re.search("_(o3|euclid)$", f) and re.search(args.filter, f)), key=natural)
    if args.command == "reference":
        os.makedirs(os.path.join(args.work, "reference"), exist_ok=True)
        with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(functools.partial(reference, args), configs))
    elif args.command == "run":
        args.name, args.settings = args.rest
        return run(args, configs)
    else:
        args.name, args.results, args.summary = args.rest
        have = os.listdir(os.path.join(args.work, args.name))
        table(args, [c for c in configs if c in have])


if __name__ == "__main__":
    sys.exit(main())
