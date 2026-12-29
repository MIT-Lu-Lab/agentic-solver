#!/usr/bin/env python3
"""Runs all benchmark executables, each on one core, checks all solutions and writes the results.

usage: run_benchmarks.py [--build DIR] [--cpu N[,N...] | --jobs J] [--reps R] [--copies C]
                         [--filter REGEX] [--out DIR] [--no-verify]
       run_benchmarks.py --summarize [--out DIR]       only print the speedups again, from benchmark.csv

Writes
  DIR/results/steps.csv         one line per solve: time, and status and accuracy found by verify.py
  DIR/results/benchmark.csv     statistics of every sequence of solves, times in microseconds
  DIR/results/verification.csv  accuracy of every sequence
and prints the speedups over the TinyMPC build with the lowest mean time.
The times of all repetitions stay in BUILD/times.csv, all solutions in BUILD/dump.

With several CPUs, as many configurations are measured at the same time; --jobs picks J different
physical cores among the usable ones. If the build contains new random problems (CMake option
AMPC_HELDOUT_SEED), every configuration is measured on new instances, too ("-new").

Every executable runs from C fresh copies, and the time of a step is the median over the copies of
the median over the repetitions. The times depend on the memory pages that hold the file: with an
unlucky placement, the same executable has many instruction cache misses and stays up to 30 % slower
until the file is written again.
"""
import argparse
import collections
import concurrent.futures
import csv
import math
import os
import platform
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

STATS = ("split nx nu N protocol solver steps solved iters_mean iters_max mean_us median_us p99_us "
         "max_us max_warm_us p99_all_us max_all_us setup_us").split()
RESULTS = ("instance split solver time_s time_limit_s status objective primal_res gap step protocol "
           "time_max_s setup_s").split()
FAMILIES = {"icra": "Random tracking QPs", "sf": "Safety filter", "rocket": "Rocket landing"}
TOLERANCE = {"icra": 1e-4, "sf": 1e-2, "rocket": 1e-2}  # termination tolerance of both solvers
MAX_GAP = 1e-2
BUILDS = ("tinympc-o3", "tinympc-native", "tinympc-ofast")
SUFFIX = "-new"
HERE = os.path.dirname(os.path.abspath(__file__))


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":")[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def physical_cores(count):
    """Usable CPUs on different physical cores, spread over the available ones."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            cores.setdefault(f.read(), str(cpu))
    cpus = list(cores.values())
    count = min(count, len(cpus))
    return ",".join(cpus[(2 * i + 1) * len(cpus) // (2 * count)] for i in range(count))


def commit(directory, *path):
    return subprocess.run(["git", "-C", directory, "log", "-1", "--format=%h", "--abbrev=7", "--",
                           *path], capture_output=True, text=True).stdout.strip() or "unknown"


def short(value, digits):
    """The shortest notation: steps.csv has more than 100000 lines."""
    if not value:
        return "0"
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".") if "." in mantissa else mantissa
    return min(f"{mantissa}e{int(exponent)}", f"{value:.{digits}g}", key=len)


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


Job = collections.namedtuple("Job", "config exe dump options")


def find_jobs(args):
    """Executables with their options; those that solve the trace of another one come last."""
    bins, dumps = os.path.join(args.build, "bin"), os.path.join(args.build, "dump")
    seed = None
    if os.path.exists(os.path.join(args.build, "heldout", "seed.txt")):
        with open(os.path.join(args.build, "heldout", "seed.txt")) as f:
            seed = f.read().strip()
    first, second = [], []
    for name in sorted((f[6:] for f in os.listdir(bins) if f.startswith("bench_")), key=natural):
        base, variant = re.fullmatch(r"(.*?)((?:_o3|_euclid)?)", name).groups()
        seeds = [(base, [])]
        if seed and not base.startswith("icra"):  # new random QPs are executables of their own
            seeds.append((base + SUFFIX, ["--seed", seed]))
        for config, options in seeds:
            if re.search(args.filter, config + variant):
                if variant:
                    options = options + ["--trace", os.path.join(dumps, config)]
                (second if variant else first).append(
                    Job(config, os.path.join(bins, "bench_" + name),
                        os.path.join(dumps, config + variant), options))
    return first, second


def record(first, second):
    """Writes the instances and solutions of all jobs, without measuring times."""
    os.makedirs(os.path.dirname(first[0].dump), exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for jobs in first, second:
            list(pool.map(lambda j: subprocess.run(
                [j.exe, *j.options, "--reps", "0", "--dump", j.dump], check=True), jobs))


def measure(args, jobs):
    """Times of all repetitions: {(config, protocol, solver): [(iterations, status, copies)]}, where
    copies holds a list of times for every copy of the executable."""
    cpus = queue.SimpleQueue()
    for cpu in args.cpu.split(","):
        cpus.put(cpu)

    def one(job):
        cpu, steps = cpus.get(), collections.defaultdict(list)
        with tempfile.TemporaryDirectory(dir=args.build) as tmp:
            for i in range(args.copies):
                exe, out = shutil.copy(job.exe, os.path.join(tmp, str(i))), os.path.join(tmp, "out")
                subprocess.run(["taskset", "-c", cpu, exe, *job.options, "--reps", str(args.reps),
                                "--steps", out], check=True, stdout=subprocess.DEVNULL)
                with open(out) as f:
                    for protocol, solver, k, iters, status, *t in csv.reader(f):
                        run = steps[job.config, protocol, solver]
                        if i == 0:
                            run.append((int(iters), int(status), []))
                        assert run[int(k)][:2] == (int(iters), int(status))
                        run[int(k)][2].append([float(v) for v in t])
        cpus.put(cpu)
        print(f"{os.path.basename(job.dump)}: done", flush=True)
        return steps

    times = {}
    with concurrent.futures.ThreadPoolExecutor(cpus.qsize()) as pool:
        for steps in pool.map(one, jobs):
            times.update(steps)
    with open(os.path.join(args.build, "times.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "protocol", "solver", "step", "iters", "status"]
                   + [f"copy{c}_rep{r}_us" for c in range(args.copies) for r in range(args.reps)])
        for key, run in times.items():
            w.writerows([*key, k, i, s, *sum(copies, [])] for k, (i, s, copies) in enumerate(run))
    return times


def step_time(copies):
    return statistics.median(statistics.median(c) for c in copies)


def setup_time(times, config):
    """Median over the copies of the first repetition, which starts with cold caches."""
    return statistics.median(c[0] for c in times[config, "setup", "ampc"][0][2])


def split(config):
    return "heldout" if config.endswith(SUFFIX) else "dev"


def statistics_table(args, times, sizes):
    rows = []
    for (config, protocol, solver), run in times.items():
        if protocol == "setup":
            continue
        kinds = [(protocol, run)]
        if protocol == "trace":  # restricted to the steps that TinyMPC solves to its tolerance
            native = times[config, "trace", "tinympc-native"]
            kinds.append(("trace_solved", [r for r, t in zip(run, native) if t[1] == 0]))
        for kind, part in kinds:
            if not part:
                continue
            t = [step_time(copies) for _, _, copies in part]
            every = [v for _, _, copies in part for c in copies for v in c]
            warm = [step_time(r[2]) for r in part if r is not run[0]]
            values = [sum(t) / len(t), quantile(t, 0.5), quantile(t, 0.99), max(t),
                      max(warm, default=0), quantile(every, 0.99), max(every)]
            rows.append(dict(zip(["config"] + STATS, [
                config, split(config), *sizes[config], kind, solver, len(part),
                sum(r[1] == 0 for r in part), f"{sum(r[0] for r in part) / len(part):.2f}",
                max(r[0] for r in part), *(f"{v:.4f}" for v in values),
                f"{setup_time(times, config):.4f}" if solver == "ampc" else ""])))
    with open(os.path.join(args.out, "results", "benchmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["config"] + STATS)
        w.writeheader()
        w.writerows(rows)


def verify(args, configs):
    """Accuracy of every step according to verify.py: {(config, protocol, solver, step): row}."""
    dumps = os.path.join(args.build, "dump")
    os.makedirs(os.path.join(args.build, "check"), exist_ok=True)

    def one(config):
        steps = os.path.join(args.build, "check", config + ".csv")
        files = [os.path.join(dumps, config + v) for v in ("", "_o3", "_euclid")]
        return subprocess.run([sys.executable, os.path.join(HERE, "verify.py"),
                               *filter(os.path.exists, files), "--ref", "1000", "--steps", steps],
                              check=True, capture_output=True, text=True,
                              env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout.splitlines()

    with concurrent.futures.ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        tables = list(pool.map(one, configs))
    with open(os.path.join(args.out, "results", "verification.csv"), "w") as f:
        f.write("\n".join([tables[0][0]] + [line for t in tables for line in t[1:]]) + "\n")
    checks = {}
    for config in configs:
        with open(os.path.join(args.build, "check", config + ".csv")) as f:
            for r in csv.DictReader(f):
                checks[config, r["protocol"], r["solver"], int(r["step"])] = r
    return checks


def judge(config, solver, check):
    """Status of a step. "solved" needs the claim of the solver and the consent of verify.py: the
    constraints hold up to the termination tolerance and the objective is within 1 % of the optimum.
    If verify.py finds the instance infeasible, there is no optimum to compare with."""
    claim, feasible = int(check["status"]), check["feasible"] == "1"
    if claim == 0:
        ok = float(check["primal"]) <= TOLERANCE[config.split("_")[0]] * 1.0001
        return "solved" if ok and (not feasible or abs(float(check["gap"])) <= MAX_GAP) else "failed"
    if solver == "ampc" and claim == 1:
        return "failed" if feasible else "infeasible"
    return "iteration_limit"


def write_results(args, times, checks):
    ampc = "ampc-" + commit(os.path.join(HERE, ".."), "include/ampc")
    tiny = commit(os.path.join(HERE, "../third_party/mcu-solver-benchmarks"), ".")
    counts = collections.Counter()
    with open(os.path.join(args.out, "results", "steps.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(RESULTS)
        for (config, protocol, solver), run in times.items():
            if protocol == "setup" or solver == "tinympc-euclid":
                continue
            for k, (iters, status, copies) in enumerate(run):
                check = checks[config, protocol, solver, k]
                assert (int(check["iters"]), int(check["status"])) == (iters, status)
                result = judge(config, solver, check)
                counts[solver, protocol, split(config), result] += 1
                gap = check["gap"] and float(check["gap"])
                w.writerow([config, split(config),
                            ampc if solver == "ampc" else solver.replace("-", f"-{tiny}-"),
                            short(step_time(copies) * 1e-6, 4), "", result,
                            short(float(check["objective"]), 5), short(float(check["primal"]), 2),
                            gap if gap == "" else short(gap if abs(gap) > 1e-9 else 0, 2),  # noise
                            k, protocol, short(max(map(max, copies)) * 1e-6, 3),
                            short(setup_time(times, config) * 1e-6, 3)
                            if solver == "ampc" and k == 0 else ""])
    for key, n in sorted(counts.items()):
        print(*key, n)


def summarize(args):
    folder = os.path.join(args.out, "results")
    with open(os.path.join(folder, "benchmark.csv")) as f:
        rows = list(csv.DictReader(f))
    get = {(r["config"], r["protocol"], r["solver"]): r for r in rows}
    configs = sorted({r["config"] for r in rows}, key=natural)
    val = lambda r, k="mean_us": float(r[k])

    def baseline(c, protocol, key="mean_us"):
        have = [get[c, protocol, b] for b in BUILDS if (c, protocol, b) in get]
        return min(have, key=lambda r: float(r[key]))

    head = ["Mean and maximum time per solve in microseconds, one thread, "
            f"{cpu_model()}. \"Warm\" leaves out the cold start in the first step. The solver was "
            "developed on the first group; the second was generated afterwards.", "",
            "| instances | configurations | min speedup | geometric mean | max speedup "
            "| min, solved steps | min, own closed loop | min speedup of max "
            "| min speedup of max, warm |",
            "|---|" + "---:|" * 8]
    for part, label in ("dev", ""), ("heldout", ", new instances"):
        everything = []
        for family, title in FAMILIES.items():
            members = [c for c in configs if c.startswith(family + "_") and split(c) == part]
            if not members:
                continue
            for c in members:
                t, a = baseline(c, "trace"), get[c, "trace", "ampc"]
                tm, closed = baseline(c, "trace", "max_us"), get[c, "closed", "ampc"]
                tw = baseline(c, "trace", "max_warm_us")
                solved = math.nan
                if (c, "trace_solved", "ampc") in get:
                    solved = val(baseline(c, "trace_solved")) / val(get[c, "trace_solved", "ampc"])
                s = (val(t) / val(a), solved, val(t) / val(closed),
                     val(tm, "max_us") / val(a, "max_us"),
                     val(tw, "max_warm_us") / val(a, "max_warm_us"))
                everything.append((family, c) + s)
        for family, title in list(FAMILIES.items()) + [("", "**all**")]:
            e = [x for x in everything if not family or x[0] == family]
            if e:
                col = lambda i: [x[i] for x in e if not math.isnan(x[i])]
                geo = math.exp(sum(map(math.log, col(2))) / len(e))
                head.append(f"| {title}{label} | {len(e)} | {min(col(2)):.1f}x | {geo:.1f}x | "
                            f"{max(col(2)):.0f}x | {min(col(3)):.1f}x | {min(col(4)):.1f}x | "
                            f"{min(col(5)):.1f}x | {min(col(6)):.1f}x |")
    print("\n".join(head))


def main(args):
    os.makedirs(os.path.join(args.out, "results"), exist_ok=True)
    if not args.summarize:
        first, second = find_jobs(args)
        record(first, second)
        sizes = {}
        for job in first:
            with open(job.dump, "rb") as f:
                sizes[job.config] = [int.from_bytes(f.read(4), "little") for _ in range(3)]
        times = measure(args, sorted(first + second, key=lambda j: natural(j.dump)))
        statistics_table(args, times, sizes)
    summarize(args)
    if not args.summarize and not args.no_verify:
        write_results(args, times, verify(args, list(sizes)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="build")
    ap.add_argument("--out", default=".")
    ap.add_argument("--cpu", default=str(min(os.sched_getaffinity(0))))
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--filter", default="")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.jobs:
        a.cpu = physical_cores(a.jobs)
    main(a)
