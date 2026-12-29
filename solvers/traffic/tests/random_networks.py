#!/usr/bin/env python3
"""Small random networks with the awkward cases of the TNTP format, solved by bin/tap and verified by the checker.

random_networks.py [FIRST_SEED [COUNT]]     (environment: TAP = solver binary, JOBS = parallel tests)

Cases, mixed at random: fft = 0 (also in both directions, so zero-cost cycles exist), B = 0, power = 0, other powers,
parallel links, FIRST THRU NODE 1 or above the zones, intrazonal demand, zones without demand, tolls and lengths,
dead ends, one-way links, congestion from none to heavy, links that cost millions of times more than the others.
"""
import json
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TAP = os.environ.get("TAP", os.path.join(ROOT, "bin", "tap"))


def make(seed, net, trips):
    r = random.Random(seed)
    zones, extra = r.randint(2, 9), r.randint(0, 30)
    n = zones + extra
    split = extra > 1 and r.random() < 0.6                # centroids that must not be passed through
    links = []

    def add(u, v):
        zero = r.random() < p_zero
        links.append((u, v, r.uniform(1, 20), 0 if zero else r.uniform(0.1, 5), 0 if zero else r.choice([0, 1, 1, 7.5]),
                      0 if r.random() < 0.15 else 0.15 * 10 ** r.uniform(-1, 1), r.choice([4, 4, 4, 1, 2.5, 0, 6]), r.choice([0, 0, 3])))

    p_zero = r.choice([0, 0.2, 0.6])
    inner = list(range(zones + 1, n + 1)) if split else list(range(1, n + 1))
    r.shuffle(inner)
    for a, b in zip(inner, inner[1:] + inner[:1]):        # a cycle keeps everything connected
        if a != b:
            add(a, b)
            if r.random() < 0.7:
                add(b, a)
    for _ in range(r.randint(0, 3 * len(inner))):
        a, b = r.choice(inner), r.choice(inner)
        if a != b:
            add(a, b)
            if r.random() < 0.5:
                add(b, a)
    if split:
        for z in range(1, zones + 1):
            for _ in range(r.choice([1, 1, 2, 3])):
                v = r.choice(inner)
                add(z, v)
                add(v, z)
    if r.random() < 0.3 and links:                        # a dead end
        n += 1
        add(r.choice(inner), n)
    r.shuffle(links)
    s = random.Random(-seed)                              # a separate stream: older cases stay as they were
    if s.random() < 0.25:
        closed = s.choice([0.02, 0.1, 0.3])
        links = [(*l[:3], 10 ** s.uniform(4, 8), *l[4:]) if s.random() < closed else l for l in links]
    toll, dist = r.choice([(0, 0), (0.02, 0.04), (0.1, 0)])
    with open(net, "w") as f:
        f.write(f"<NUMBER OF ZONES> {zones}\n<NUMBER OF NODES> {n}\n<FIRST THRU NODE> {zones + 1 if split else 1}\n"
                f"<NUMBER OF LINKS> {len(links)}\n<END OF METADATA>\n\n~ \tinit\tterm\tcap\tlength\tfft\tb\tpower\tspeed\ttoll\ttype\t;\n")
        for u, v, cap, fft, length, b, power, tl in links:
            f.write(f"\t{u}\t{v}\t{cap:.6g}\t{length:.6g}\t{fft:.6g}\t{b:.6g}\t{power:g}\t0\t{tl:g}\t1\t;\n")
    level, total, rows = 10 ** r.uniform(-1, 1.3), 0, []
    for o in range(1, zones + 1):
        row = [(d, round(r.uniform(0, level), 3)) for d in range(1, zones + 1) if r.random() < 0.7]
        total += sum(q for _, q in row)
        rows.append(f"Origin {o}\n" + " ".join(f"{d} : {q};" for d, q in row) + "\n")
    if total == 0:
        rows[0], total = "Origin 1\n2 : 1.0;\n", 1.0
    if s.random() < 0.3:                                  # the origins may come in any order
        s.shuffle(rows)
    with open(trips, "w") as f:
        f.write(f"<NUMBER OF ZONES> {zones}\n<TOTAL OD FLOW> {total}\n<END OF METADATA>\n\n" + "\n".join(rows))
    return ["--toll", str(toll), "--dist", str(dist)]


def test(seed):
    with tempfile.TemporaryDirectory() as d:
        net, trips, flows = (os.path.join(d, x) for x in ("net.tntp", "trips.tntp", "flows.bin"))
        factors = make(seed, net, trips)
        threads = ["--threads", str(1 + seed % 3), "--grain", "1e-9"]    # several threads even though the network is tiny
        try:
            p = subprocess.run([TAP, net, trips, *factors, "--rg", "1e-10", *threads, "--out", flows],
                               capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return seed, False, "solver does not stop"
        if p.returncode or not os.path.exists(flows):
            return seed, False, f"solver exit {p.returncode}: {(p.stdout + p.stderr)[-200:]}"
        c = subprocess.run([sys.executable, os.path.join(ROOT, "checker", "check.py"), net, trips, flows, *factors,
                            "--rg", "1e-10", "--json"], capture_output=True, text=True)
        j = json.loads(c.stdout) if c.stdout else {"pass": False, "reasons": [c.stderr[-200:]]}
        return seed, j["pass"], "; ".join(j["reasons"])


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:
        bad = [r for r in pool.map(test, range(first, first + count)) if not r[1]]
    for seed, _, why in bad:
        print(f"FAIL seed {seed}: {why}")
    print(f"random networks: {count - len(bad)} of {count} pass")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
