#!/usr/bin/env python3
"""collect.py RAW.jsonl [RAW.jsonl ...]: turns the records of bench.py into results/{instances,results,extra}.csv and
describes this machine in results/env.json.

results.csv holds the primary setting (RG 1e-6, 1 thread), extra.csv every run at every RG and thread count, including
ablations and failed runs that were repeated (NAME@first-attempt). With --table, prints medians per network instead and writes nothing.
--keep-env leaves results/env.json alone, for records that were measured on another machine than this one. Records name their
environment in the field "env" (default node8).
"""
import csv
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from statistics import median

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATA = os.path.join(ROOT, "third_party", "TransportationNetworks")
OURS = "tap"


def size(row):
    """nodes, links, origins with demand, OD pairs; read here, independently of the solver"""
    net = open(os.path.join(DATA, row["net"])).read()
    nodes = int(re.search(r"<NUMBER OF NODES>\s*(\d+)", net).group(1))
    links = int(re.search(r"<NUMBER OF LINKS>\s*(\d+)", net).group(1))
    origins, pairs, o = set(), 0, None
    body = open(os.path.join(DATA, row["trips"])).read().split("<END OF METADATA>")[1]
    for part in re.split(r"(?i)origin", body)[1:]:
        o, rest = part.split(None, 1) if len(part.split(None, 1)) == 2 else (part.strip(), "")
        for d, q in re.findall(r"(\d+)\s*:\s*([0-9.eE+-]+)", rest):
            if float(q) > 0 and int(d) != int(o):
                pairs += 1
                origins.add(int(o))
    return nodes, links, len(origins), pairs


def environment():
    first = lambda cmd: subprocess.run(cmd, capture_output=True, text=True).stdout.split("\n")[0].strip()
    cpu = next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    ram = os.environ.get("RAM_GB") or os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    system = dict(x.rstrip().split("=", 1) for x in open("/etc/os-release") if "=" in x).get("PRETTY_NAME", "Linux").strip('"')
    import numpy
    import scipy
    return {"node8": {"cpu": cpu, "cpu_threads": len(os.sched_getaffinity(0)), "gpu": None, "ram_gb": round(float(ram)), "os": system,
                      "software": f"{first(['g++', '--version'])}; checker: Python {sys.version.split()[0]}, NumPy {numpy.__version__}, SciPy {scipy.__version__}",
                      "exclusive_node": os.environ.get("EXCLUSIVE_NODE") == "true"}}


def main():
    files = [f for f in sys.argv[1:] if not f.startswith("--")]
    runs = [json.loads(line) for f in files for line in open(f)]
    for r in runs:
        if r.get("superseded"):                          # failed because of our setup and repeated; kept in extra.csv under this name
            r["solver"] += "@first-attempt"
    with open(os.path.join(ROOT, "data", "instances.tsv")) as f:
        inst = [r for r in csv.DictReader(f, delimiter="\t")]
    split = {r["name"]: r["split"] for r in inst}
    ok = lambda r: r["status"] == "reached" and r["check"] and r["check"]["pass"]
    if "--table" in sys.argv:
        cells = defaultdict(list)
        for r in runs:
            cells[r["instance"], r["threads"], r["solver"], r["target"]].append(r)
        targets = sorted({r["target"] for r in runs}, reverse=True)
        for i in [r["name"] for r in inst]:
            for t in sorted({k[1] for k in cells if k[0] == i}):
                print(f"\n{i}, {t} thread(s), median seconds (runs)\n{'':18}" + "".join(f"{x:>22.0e}" for x in targets))
                for s in dict.fromkeys(k[2] for k in cells if k[0] == i and k[1] == t):
                    line = f"{s:18}"
                    for x in targets:
                        rs = cells.get((i, t, s, x), [])
                        if not rs:
                            line += f"{'':>22}"
                        elif all(ok(r) for r in rs):
                            line += f"{median(r['time_s'] for r in rs):>17.4f} ({len(rs)}) "
                        else:
                            bad = next(r for r in rs if not ok(r))
                            word = "checker" if bad["status"] == "reached" else bad["status"]
                            line += f"{word + (' %.0e' % bad['self_rg'] if bad.get('self_rg') else ''):>22}"
                    print(line)
        return
    out = os.path.join(ROOT, "results")
    used = {r["instance"] for r in runs}
    with open(os.path.join(out, "instances.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("instance split n_vars n_cons nnz source".split())
        for r in inst:
            if r["name"] in used:
                n, m, o, _ = size(r)                     # origin-based formulation: link flows and node balances per origin
                w.writerow([r["name"], r["split"], m * o, n * o, 2 * m * o, "TransportationNetworks " + r["net"]])
    if "--keep-env" not in sys.argv:
        with open(os.path.join(out, "env.json"), "w") as f:
            f.write(json.dumps(environment(), indent=2) + "\n")
    fmt = lambda x, p: "" if x is None else format(x, p)
    with open(os.path.join(out, "results.csv"), "w", newline="") as f, open(os.path.join(out, "extra.csv"), "w", newline="") as g:
        w, e = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        w.writerow("instance solver seed env_id time_limit_s time_s status objective primal_res dual_res gap checker_pass".split())
        e.writerow("instance split solver threads target_rg repeat time_limit_s time_s time_with_gap_checks_s status iterations rg objective "
                   "obj_rel_diff_to_reference primal_res checker_pass env_id".split())
        main_solvers = {s["name"] for s in json.load(open(os.path.join(ROOT, "problem.json")))["solvers"]}
        for r in runs:
            c = r["check"] or {}
            status = "solved" if ok(r) else "time_limit" if r["status"] == "time_limit" else "failed"
            if r["time_s"] is not None and r["time_s"] > r["limit_s"]:
                status = "time_limit"
            verdict = "" if not c else "true" if c["pass"] else "false"
            t = fmt(r["time_s"], ".6f")
            e.writerow([r["instance"], split[r["instance"]], r["solver"], r["threads"], f"{r['target']:.0e}", r["repeat"], f"{r['limit_s']:g}", t,
                        fmt(r.get("time_with_gap_s"), ".6f"), status, r.get("iterations") or "", fmt(c.get("rg"), ".6e"), fmt(c.get("objective"), ".10g"),
                        fmt(c.get("obj_rel_diff"), ".3e"), fmt(c.get("primal_res"), ".3e"), verdict, r.get("env", "node8")])
            if r["threads"] == 1 and r["target"] == 1e-6 and r["solver"] in main_solvers:
                w.writerow([r["instance"], r["solver"], r["repeat"], r.get("env", "node8"), f"{r['limit_s']:g}", t, status, fmt(c.get("objective"), ".10g"),
                            fmt(c.get("primal_res"), ".3e"), "", fmt(max(0.0, c["rg"]) if c.get("rg") is not None else None, ".6e"), verdict])


if __name__ == "__main__":
    main()
