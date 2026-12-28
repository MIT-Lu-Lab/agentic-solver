#!/usr/bin/env python3
"""run.py SOLVER INSTANCE THREADS TIME_LIMIT_S OUTDIR

Runs one baseline once and prints one JSON line per RG target. The solver runs with OUTDIR as working
directory and inherits the CPU affinity of the caller. Environment (optional):
  BENCH_TARGETS  comma separated decreasing gaps, default 1e-4,1e-6,1e-10
  BENCH_NODUMP   set to skip the flow dumps
  BENCH_BUILD    suffix of another build variant, e.g. .O2 (see build.sh)
"""
import csv
import json
import os
import re
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.path.join(ROOT, "out", "baselines")
DATA = os.path.join(ROOT, "third_party", "TransportationNetworks")


def instance(name):
    with open(os.path.join(ROOT, "data", "instances.tsv")) as f:
        row = {r["name"]: r for r in csv.DictReader(f, delimiter="\t")}[name]
    net, trips = (os.path.join(BASE, "net", f"{name}_{k}.tntp") for k in ("net", "trips"))
    if not (os.path.exists(net) and os.path.exists(trips)):
        os.makedirs(os.path.dirname(net), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), os.path.join(DATA, row["net"]),
                        os.path.join(DATA, row["trips"]), row["toll"], row["dist"], net + ".tmp",
                        trips + ".tmp"], check=True)
        os.replace(net + ".tmp", net)
        os.replace(trips + ".tmp", trips)
    return net, trips


def split_parallel(net, trips):
    """open-TNM rejects networks with parallel links. Every further link between the same two nodes gets a new node and a
    free link behind it, which are appended, so the problem and the numbers of the other links stay the same.
    Returns the files and the original number of links."""
    head, body = open(net).read().split("~", 1)
    title, *rows = body.splitlines()
    rows = [r.split("\t") for r in rows if r.strip()]
    nodes, links = (int(re.search(rf"<NUMBER OF {k}> (\d+)", head).group(1)) for k in ("NODES", "LINKS"))
    seen, extra = set(), []
    for r in rows:
        if (r[1], r[2]) in seen:
            extra.append(["", str(nodes + len(extra) + 1), r[2], "1e10", "0", "0", "0", "1", "0", "0", "1", ";"])
            r[2] = extra[-1][1]
        else:
            seen.add((r[1], r[2]))
    if not extra:
        return net, trips, None
    net2, trips2 = (x.replace("_net.tntp", "-split_net.tntp").replace("_trips.tntp", "-split_trips.tntp") for x in (net, trips))
    head = head.replace(f"<NUMBER OF NODES> {nodes}", f"<NUMBER OF NODES> {nodes + len(extra)}")
    head = head.replace(f"<NUMBER OF LINKS> {links}", f"<NUMBER OF LINKS> {links + len(extra)}")
    with open(net2, "w") as f:
        f.write(head + "~" + title + "\n" + "".join("\t".join(r) + "\n" for r in rows + extra))
    shutil.copyfile(trips, trips2)
    return net2, trips2, links


def drop_links(path, links):
    """remove the links after number `links` from a flow file (format: checker/README.md)"""
    b = open(path, "rb").read()
    kind, _ = struct.unpack_from("<2i", b, 8)
    assert b[:8] == b"TAPFLOW1" and kind in (1, 2)
    out, at = [b[:8], struct.pack("<2i", kind, links)], 16

    def read(fmt, n):
        nonlocal at
        x = struct.unpack_from(f"<{n}{fmt}", b, at)
        at += struct.calcsize(f"<{n}{fmt}")
        return x

    while at < len(b):
        if kind == 1:                                     # origin, n, links, flows
            o, n = read("i", 2)
            a, x = read("i", n), read("d", n)
            keep = [k for k in range(n) if a[k] < links]
            out += [struct.pack("<2i", o, len(keep)), struct.pack(f"<{len(keep)}i", *(a[k] for k in keep)), struct.pack(f"<{len(keep)}d", *(x[k] for k in keep))]
        else:                                             # origin, paths, total, destinations, lengths, flows, links
            o, n, total = read("i", 3)
            dest, size, x, a = read("i", n), read("i", n), read("d", n), read("i", total)
            paths, k = [], 0
            for q in size:
                paths.append([y for y in a[k:k + q] if y < links])
                k += q
            flat = [y for q in paths for y in q]
            out += [struct.pack("<3i", o, n, len(flat)), struct.pack(f"<{2 * n}i", *dest, *map(len, paths)), struct.pack(f"<{n}d", *x),
                    struct.pack(f"<{len(flat)}i", *flat)]
    with open(path, "wb") as f:
        f.write(b"".join(out))


def tapb(net, trips, threads, out, limit, last):
    p = os.path.join(out, "params.txt")
    with open(p, "w") as f:
        f.write(f"<NETWORK FILE> {net}\n<TRIPS FILE> {trips}\n<FILE PATH> \n<DATA PATH> {out}/\n"
                f"<CONVERGENCE GAP> {last}\n<OMIT BECKMANN>\n")
        if threads > 1:
            f.write(f"<NUMBER OF THREADS> {threads}\n")
    return ["tap-b-serial" if threads == 1 else "tap-b-par", p]


def pool(net, trips, threads, out, limit, last):
    return (["tap-b-pool-serial", net, trips] if threads == 1 else
            ["tap-b-pool-par", net, trips, str(threads)])


def tapb_bfw(net, trips, threads, out, limit, last):
    return ["tap-b-bfw-serial" if threads == 1 else "tap-b-bfw-par", net, trips, str(threads)]


def opentnm(exe):
    def cmd(net, trips, threads, out, limit, last):
        return [exe, net[:-len("_net.tntp")]]  # reads <name>_net.tntp and <name>_trips.tntp
    return cmd


# TAsK: settings of the authors' example files (input.params, inputNonAdd.params) and README.
# ZERO_FLOW and DIR_TOLERANCE: 1e-10 (README, inputNonAdd.params). The 1e-15 of input.params is meant for long
# double; in double precision Algorithm B then stalls near RG 1e-4 on Barcelona and 1e-5 on Winnipeg.
TASK = {"ShPathAlgo": "LC", "CONV_MEASURE": "RGAP", "ZERO_FLOW": "1e-10", "DIR_TOLERANCE": "1e-10",
        "LINE_SEARCH": "QUAD_APP", "LS_PRECISION": "1e-15", "ARMIJO_DEC": "2", "EQUILIBRATION": "EQI",
        "MAX_ITER": "0", "APPROACH": "APP1", "ALPHA": "0.25", "SLOPE": "1e-15", "ISP_SCALE": "0.15",
        "NEWTON_STEPS": "SINGLE", "MU": "0.5", "V": "0.25", "SHOW_CONVERGENCE": "yes"}
TASK_EMPTY = ("WRITE_RND_TOLLS_TO_FILE RND_TOLLS_PROBABILITY RND_TOLLS_MAX_TOLL INDIFF_CURVE_TYPE INDIFF_CURVE "
              "MAX_NB_POINTS_PER_CURVE MAX_TOLL MAX_TIME NODES UseP2PShPathWithRandomReturn FIXED_PROBABILITY "
              "BIOBJ_SHPATH_P2P BLS_BOUNDS USE_EXISTING_PATHS USE_PATH_COST_DOMINATION LINK_FLOWS CONVERGENCE "
              "PATH_SET LATEX_OUTPUT").split()


def task(algorithm, **kw):
    def cmd(net, trips, threads, out, limit, last):
        d = dict(TASK, NETWORK=net, OD_MATRIX=trips, TIME_LIMIT=str(limit), PRECISION=last, ALGORITHM=algorithm, **{
            k: "" for k in TASK_EMPTY})
        d.update(kw)
        p = os.path.join(out, "task.params")
        with open(p, "w") as f:
            f.writelines(f"<{k}>: {{{v}}}\n" for k, v in d.items())
        return ["task", p]
    return cmd


# name -> (command builder, threads supported)
SOLVERS = {
    "tap-b": (tapb, True),
    "tap-b-pool": (pool, True),
    "opentnm-greedy": (opentnm("opentnm-greedy"), False),
    "opentnm-itapas": (opentnm("opentnm-itapas"), False),
    "opentnm-igp": (opentnm("opentnm-igp"), False),
    # integer powers of the link cost by multiplication instead of pow(); same algorithm (see open-tnm/bpr_pow.h)
    "opentnm-greedy-ipow": (opentnm("opentnm-greedy-ipow"), False),
    "opentnm-igp-ipow": (opentnm("opentnm-igp-ipow"), False),
    "task-bstep": (task("Bstep"), False),
    "task-b": (task("B"), False),
    "task-tapas": (task("TAPAS"), False),
    "task-luce": (task("LUCE"), False),
    "task-pe": (task("PE", ShPathAlgo="Astar", APPROACH="APP3"), False),
    "task-gp": (task("GP", ShPathAlgo="Astar", APPROACH="APP3"), False),
    "bfw-task": (task("BFW"), False),
    "bfw-tapb": (tapb_bfw, True),
}


def main():
    solver, name, threads, limit, out = sys.argv[1:6]
    threads, limit, out = int(threads), float(limit), os.path.realpath(out)
    targets = os.environ.get("BENCH_TARGETS", "1e-4,1e-6,1e-10").split(",")
    build, parallel = SOLVERS[solver]
    if threads > 1 and not parallel:
        sys.exit(f"{solver} is serial only")
    net, trips = instance(name)
    links = None
    if solver.startswith("opentnm"):
        net, trips, links = split_parallel(net, trips)
    os.makedirs(out, exist_ok=True)
    rec = os.path.join(out, "records.txt")
    if os.path.exists(rec):
        os.remove(rec)
    cmd = build(net, trips, threads, out, limit, targets[-1])
    cmd[0] = os.path.join(BASE, "bin", cmd[0] + os.environ.get("BENCH_BUILD", ""))
    env = dict(os.environ, BENCH_OUT=out, BENCH_LIMIT=str(limit), BENCH_TARGETS=",".join(targets))
    with open(os.path.join(out, "log.txt"), "w") as log:
        try:
            code = subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=2 * limit + 600).returncode
        except subprocess.TimeoutExpired:
            code = "killed"
    got, end = {}, None
    if os.path.exists(rec):
        for line in open(rec):
            w = line.split()
            if w[0] == "end":
                end = w
            else:
                got[float(w[0])] = w
    if links is not None:
        for path in {w[5] for w in got.values()} - {"-"}:
            drop_links(path, links)
    for t in targets:
        r = {"solver": solver, "instance": name, "threads": threads, "target": float(t)}
        w = got.get(float(t))
        if w:
            r.update(time_s=float(w[1]), time_excl_gap_s=float(w[2]), self_rg=float(w[3]),
                     iterations=int(w[4]), status="reached", flows=None if w[5] == "-" else w[5])
        else:
            timed_out = code == "killed" or (end and float(end[1]) >= limit)
            r.update(time_s=None, time_excl_gap_s=None, self_rg=float(end[3]) if end else None,
                     iterations=int(end[4]) if end else None,
                     status="time_limit" if timed_out else "failed", flows=None,
                     detail=f"exit={code} " + (" ".join(end[5:]) if end else "no end record"),
                     log=os.path.join(out, "log.txt"))
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
