#!/usr/bin/env python3
"""The maps in the page head of traffic assignment.

usage: art/traffic_map.py ../solvers/traffic        (needs NumPy, bin/tap and the networks, about 10 seconds)

Solves the three held-out networks to a relative gap of 1e-6 and writes data/traffic_map.json: for every network the roads in five
classes by traffic, as SVG paths on a square of 600 units. Both directions of a road are added up, and the made-up links that connect
the zones are left out. The networks are from TransportationNetworks."""
import json, math, os, subprocess, sys, tempfile, threading
from collections import defaultdict
from pathlib import Path
import numpy as np

repo, root = Path(sys.argv[1]).resolve(), Path(__file__).resolve().parent.parent
SIZE = 600
# name: files, toll factor, corner and width of the square, height of one unit of y in units of x
MAPS = {"Sydney": ("Sydney/Sydney", 0, (150.87, -34.03, .42), 1 / math.cos(math.radians(33.85))),
        "Philadelphia": ("Philadelphia/Philadelphia", .055, (28600, 73400, 4200), 1),
        "Berlin-Center": ("Berlin-Center/berlin-center", 0, (13.6, 4.6, 25), 1)}


def numbers(path):
    """The rows of a TNTP file that start with a number, and its header."""
    head, rows = {}, []
    for line in open(path, errors="ignore"):
        if line.startswith("<"):
            head[line[1:].split(">")[0]] = line.split(">")[1].strip()
        row = line.replace(";", " ").split()
        if row and row[0].isdigit():
            rows.append(row)
    return head, rows


def solve(net, trips, toll, links):
    """Traffic on every link. The solver writes the flow of every origin, which are added up here (format: solvers/traffic/checker/README.md)."""
    flow = np.zeros(links)
    with tempfile.TemporaryDirectory() as tmp:
        pipe = os.path.join(tmp, "flows")
        os.mkfifo(pipe)
        def read():
            with open(pipe, "rb") as f:
                assert f.read(8) == b"TAPFLOW1"
                kind, n = np.frombuffer(f.read(8), "<i4")
                assert (kind, n) == (1, links)
                while head := f.read(8):
                    k = int(np.frombuffer(head, "<i4")[1])
                    flow[np.frombuffer(f.read(4 * k), "<i4")] += np.frombuffer(f.read(8 * k), "<f8")
        reader = threading.Thread(target=read)
        reader.start()
        out = subprocess.run([repo / "bin/tap", net, trips, "--toll", str(toll), "--rg", "1e-6", "--threads", "2", "--out", pipe], capture_output=True, text=True, check=True).stdout
        reader.join()
    assert json.loads(out)["converged"]
    return flow


def simplify(p, tol):
    """Douglas-Peucker"""
    if len(p) < 3:
        return p
    (x0, y0), (x1, y1) = p[0], p[-1]
    d = math.hypot(x1 - x0, y1 - y0)
    off = [abs((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d if d else math.hypot(x - x0, y - y0) for x, y in p]
    k = max(range(len(p)), key=off.__getitem__)
    return [p[0], p[-1]] if off[k] <= tol else simplify(p[:k + 1], tol)[:-1] + simplify(p[k:], tol)


def paths(edges, tol, shortest):
    """Joins the roads to long lines and writes them as one SVG path."""
    at = defaultdict(set)
    for a, b in edges:
        at[a].add(b)
        at[b].add(a)
    out = []
    def walk(a):
        line = [a]
        while at[a]:
            back = line[-2] if len(line) > 1 else None
            def turn(b):  # straight on if possible
                if back is None:
                    return 0
                u, v = (a[0] - back[0], a[1] - back[1]), (b[0] - a[0], b[1] - a[1])
                return -(u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v) or 1)
            b = min(sorted(at[a]), key=turn)
            at[a].discard(b)
            at[b].discard(a)
            line.append(b)
            a = b
        return line
    for a in sorted(at, key=lambda a: (len(at[a]) != 1, a)):
        while at[a]:
            line = walk(a)
            if sum(math.dist(p, q) for p, q in zip(line, line[1:])) >= shortest:
                out.append([(round(x), round(y)) for x, y in simplify(line, tol)])
    text = ""
    for line in out:
        steps = [(x - u, y - v) for (u, v), (x, y) in zip(line, line[1:]) if (x, y) != (u, v)]
        if steps:
            text += f"M{line[0][0]} {line[0][1]}l" + " ".join(f"{x} {y}" for x, y in steps).replace(" -", "-")
    return text


maps = {}
for name, (files, toll, (x0, y0, width), stretch) in MAPS.items():
    base = repo / "third_party/TransportationNetworks" / files
    head, rows = numbers(f"{base}_net.tntp")
    flow = solve(f"{base}_net.tntp", f"{base}_trips.tntp", toll, len(rows))
    place = {int(r[0]): (SIZE * (float(r[1]) - x0) / width, SIZE * (1 - stretch * (float(r[2]) - y0) / width)) for r in numbers(f"{base}_node.tntp")[1]}
    roads, first = defaultdict(float), int(head["FIRST THRU NODE"])
    for r, y in zip(rows, flow):
        a, b = sorted((int(r[0]), int(r[1])))
        if a >= first and place[a] != place[b] and all(-20 < c < SIZE + 20 for n in (a, b) for c in place[n]):
            roads[place[a], place[b]] += y
    top = np.percentile(list(roads.values()), 99.5)
    limits = [.012, .06, .16, .35, .65, math.inf]
    maps[name] = [paths([e for e, y in roads.items() if lo <= y / top < hi], .9, 5) for lo, hi in zip(limits, limits[1:])]
    print(name, len(rows), "links,", len(roads), "roads,", [len(p) for p in maps[name]], "characters")
(root / "data/traffic_map.json").write_text(json.dumps(maps, separators=(",", ":")) + "\n")
