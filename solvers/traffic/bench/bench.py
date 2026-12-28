#!/usr/bin/env python3
"""Timed runs of bin/tap and the baselines, one program at a time, every output checked by the independent checker.

bench.py --out RAW.jsonl --cpus 16 --threads 1 --instances A,B --solvers tap,tap-b --reps 5 --limit 600

One JSON line per (solver, instance, threads, repeat, target). bin/tap is started once per target. A baseline runs once
and records the time at which it passes each target; its time excludes its own gap evaluations, ours includes them.
Runs that time out or fail are recorded too. A run already in RAW is skipped, so an interrupted benchmark can continue.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATA = os.path.join(ROOT, "third_party", "TransportationNetworks")


def check(inst, flows, target):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "checker", "check.py"), os.path.join(DATA, inst["net"]),
                        os.path.join(DATA, inst["trips"]), flows, "--toll", inst["toll"], "--dist", inst["dist"],
                        "--rg", str(target), "--json"] + (["--ref-obj", inst["ref_obj"]] if inst["ref_obj"] else []),
                       capture_output=True, text=True)
    c = json.loads(p.stdout) if p.stdout else {"pass": False, "reasons": [p.stderr[-300:]]}
    return {k: c.get(k) for k in ("pass", "rg", "objective", "obj_rel_diff", "primal_res", "reasons")}


def tap(inst, a, target, tmp):
    f = os.path.join(tmp, "flow.bin")
    cmd = [a.tap, os.path.join(DATA, inst["net"]), os.path.join(DATA, inst["trips"]), "--toll", inst["toll"], "--dist",
           inst["dist"], "--rg", str(target), "--threads", str(a.threads), "--time-limit", str(a.limit), "--out", f] + a.opts.split()
    p = subprocess.run(["taskset", "-c", a.cpus] + cmd, capture_output=True, text=True)
    r = {"target": target, "time_s": None, "status": "failed", "check": None}
    if p.stdout:
        j = json.loads(p.stdout.strip().splitlines()[-1])
        r.update(self_rg=j["rg"], iterations=j["iterations"], status="reached" if j["converged"] else "time_limit")
        if j["converged"]:
            r.update(time_s=j["time_s"], check=check(inst, f, target))
    else:
        r["detail"] = p.stderr[-300:]
    return [r]


def baseline(solver, inst, a, targets, tmp):
    env = dict(os.environ, BENCH_TARGETS=",".join(f"{t:.0e}" for t in targets))
    p = subprocess.run(["taskset", "-c", a.cpus, sys.executable, os.path.join(ROOT, "bench", "baselines", "run.py"), solver, inst["name"],
                        str(a.threads), str(a.limit), tmp], capture_output=True, text=True, env=env)
    rows = []
    for line in p.stdout.splitlines():
        j = json.loads(line)
        r = {k: j.get(k) for k in ("target", "self_rg", "iterations", "status", "detail")}
        r.update(time_s=j["time_excl_gap_s"], time_with_gap_s=j["time_s"], check=check(inst, j["flows"], j["target"]) if j.get("flows") else None)
        rows.append(r)
    return rows or [{"target": t, "time_s": None, "status": "failed", "check": None, "detail": p.stderr[-300:]} for t in targets]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--solvers", default="tap")
    ap.add_argument("--targets", default="1e-4,1e-6,1e-10")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--limit", type=float, default=600)
    ap.add_argument("--tap", default=os.path.join(ROOT, "bin", "tap"))
    ap.add_argument("--name", default="tap", help="name recorded for bin/tap, for example an ablation")
    ap.add_argument("--opts", default="", help="more options for bin/tap")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "data", "instances.tsv")) as f:
        inst = {r["name"]: r for r in csv.DictReader(f, delimiter="\t")}
    targets = [float(t) for t in a.targets.split(",")]
    binary = hashlib.sha256(open(a.tap, "rb").read()).hexdigest()[:12] if os.path.exists(a.tap) else None
    seen = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            seen.add((r["solver"], r["instance"], r["threads"], r["repeat"], r["target"]))
    os.environ.update(OMP_PROC_BIND="close", OMP_PLACES="cores")
    for rep in range(a.reps):                            # repeats outside, so slow drifts of the machine hit all solvers
        for name in a.instances.split(","):
            for s in a.solvers.split(","):
                label = a.name if s == "tap" else s
                todo = [t for t in targets if (label, name, a.threads, rep, t) not in seen]
                if not todo:
                    continue
                with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "out")) as tmp:
                    rows = [r for t in todo for r in tap(inst[name], a, t, tmp)] if s == "tap" else baseline(s, inst[name], a, targets, tmp)
                for r in rows:
                    r = dict(solver=label, instance=name, threads=a.threads, repeat=rep, limit_s=a.limit, **({"binary": binary} if s == "tap" else {}), **r)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(r) + "\n")
                    c = r["check"]
                    print(f"{label:16} {name:16} t{a.threads} #{rep} {r['target']:.0e} {r['status']:10} "
                          f"{'-' if r['time_s'] is None else format(r['time_s'], '.4f'):>10} s  checker "
                          f"{'-' if not c else 'PASS' if c['pass'] else 'FAIL ' + '; '.join(c['reasons'])} {'' if not c or c['rg'] is None else format(c['rg'], '.2e')}", flush=True)


if __name__ == "__main__":
    main()
