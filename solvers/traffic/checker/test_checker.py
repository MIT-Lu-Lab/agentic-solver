#!/usr/bin/env python3
"""Tests for check.py: accepts true equilibria, rejects corrupted ones. Usage: test_checker.py DATA_DIR

The equilibria come from a small path-based Newton solver written here, so the test does not depend on src/.
"""
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check as C  # noqa: E402

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "third_party/TransportationNetworks")
TMP = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
failures = 0


def sp_tree(net, cost, o):
    """Plain Bellman-Ford on the original link list, used as a second opinion on SciPy."""
    d = np.full(net["nodes"], np.inf)
    pred = np.full(net["nodes"], -1)
    d[o] = 0
    ok = (net["tail"] >= net["ftn"] - 1) | (net["tail"] == o)
    changed = True
    while changed:
        changed = False
        for a in np.flatnonzero(ok):
            t, h = net["tail"][a], net["head"][a]
            if d[t] + cost[a] < d[h] - 1e-15 and h != o:
                d[h], pred[h], changed = d[t] + cost[a], a, True
    return d, pred


def solve(net, demand, rg=1e-12, iters=2000):
    v = np.zeros(net["links"])
    paths = {}
    slope_eps = 1e-7
    for it in range(iters):
        gap = tot = 0.0
        for o in range(net["zones"]):
            if not demand[o].any():
                continue
            d, pred = sp_tree(net, C.link_cost(net, v, 0, 0), o)
            for s in np.flatnonzero(demand[o]):
                p, n = [], s
                while n != o:
                    p.append(pred[n]); n = net["tail"][pred[n]]
                p = tuple(reversed(p))
                P = paths.setdefault((o, s), {})
                if it == 0:
                    P[p] = demand[o, s]; v[list(p)] += demand[o, s]
                    continue
                P.setdefault(p, 0.0)
                for _ in range(3):
                    c = C.link_cost(net, v, 0, 0)
                    cc = {q: c[list(q)].sum() for q in P}
                    best = min(cc, key=cc.get)
                    for q in [q for q in P if q != best]:
                        c = C.link_cost(net, v, 0, 0)
                        diff = sorted(set(q) ^ set(best))
                        dc = (C.link_cost(net, v + slope_eps, 0, 0) - c) / slope_eps
                        h = dc[diff].sum()
                        g = c[list(q)].sum() - c[list(best)].sum()
                        x = min(P[q], max(0.0, g / max(h, 1e-12)))
                        P[q] -= x; P[best] += x
                        v[list(q)] -= x; v[list(best)] += x
                        if P[q] <= 0:
                            del P[q]
        v = np.zeros(net["links"])
        for P in paths.values():
            for q, x in P.items():
                v[list(q)] += x
        c = C.link_cost(net, v, 0, 0)
        for o in range(net["zones"]):
            if demand[o].any():
                d, _ = sp_tree(net, c, o)
                for s in np.flatnonzero(demand[o]):
                    for q, x in paths[o, s].items():
                        gap += x * (c[list(q)].sum() - d[s]); tot += x * c[list(q)].sum()
        if it and gap / tot < rg:
            break
    return paths


def write_paths(f, net, paths):
    with open(f, "wb") as h:
        h.write(C.MAGIC + struct.pack("<ii", 2, net["links"]))
        for o in sorted({k[0] for k in paths}):
            rec = [(s, q, x) for (oo, s), P in paths.items() if oo == o for q, x in P.items()]
            h.write(struct.pack("<iii", o + 1, len(rec), sum(len(r[1]) for r in rec)))
            h.write(np.array([r[0] + 1 for r in rec], "<i4").tobytes())
            h.write(np.array([len(r[1]) for r in rec], "<i4").tobytes())
            h.write(np.array([r[2] for r in rec], "<f8").tobytes())
            h.write(np.array([a for r in rec for a in r[1]], "<i4").tobytes())


def origin_flows(net, paths):
    X = {}
    for (o, s), P in paths.items():
        x = X.setdefault(o, np.zeros(net["links"]))
        for q, f in P.items():
            x[list(q)] += f
    return X


def write_origins(f, net, X):
    with open(f, "wb") as h:
        h.write(C.MAGIC + struct.pack("<ii", 1, net["links"]))
        for o, x in X.items():
            k = np.flatnonzero(x)
            h.write(struct.pack("<ii", o + 1, len(k)) + k.astype("<i4").tobytes() + x[k].astype("<f8").tobytes())


def expect(name, ok, f, net, demand, needle="", **kw):
    global failures
    try:
        r = C.verify(net, demand, f, 0, 0, kw.pop("rg", 1e-10), **kw)
    except C.Bad as e:
        r = {"pass": False, "reasons": [str(e)], "rg": float("nan")}
    good = r["pass"] == ok and (ok or any(needle in x for x in r["reasons"]))
    failures += not good
    print(f"{'ok  ' if good else 'FAIL'} {name:46} {'accepted' if r['pass'] else 'rejected'} "
          f"rg={r['rg']:.2e} {'; '.join(r['reasons'])[:110]}")
    return r


def suite(name, net, demand, **kw):
    paths = solve(net, demand)
    X = origin_flows(net, paths)
    f = TMP / "f.bin"
    write_paths(f, net, paths)
    expect(f"{name}: path flows", True, f, net, demand, **kw)
    write_origins(f, net, X)
    expect(f"{name}: origin flows", True, f, net, demand, **kw)
    good = f.read_bytes()
    o = max(X, key=lambda k: X[k].sum())
    used = np.flatnonzero(X[o] > 1e-3 * X[o].max())

    def corrupt(label, edit, needle):
        Y = {k: x.copy() for k, x in X.items()}
        edit(Y)
        write_origins(f, net, Y)
        expect(f"{name}: {label}", False, f, net, demand, needle)

    def scale_one(Y): Y[o][used[0]] *= 1 + 1e-5
    def drop_origin(Y): del Y[o]
    def negative(Y):                                # conservation holds, one unit of flow is negative
        a = used[0]; Y[o][a] -= 2 * Y[o][a]
    def scale_all(Y):
        for x in Y.values(): x *= 0.999
    def swap(Y):                                    # link totals unchanged, origins mixed up
        p, q = list(Y)[:2]; Y[p], Y[q] = Y[q], Y[p]
    def nan(Y): Y[o][used[0]] = np.nan
    corrupt("one link flow +1e-5", scale_one, "conservation")
    corrupt("one origin missing", drop_origin, "conservation")
    corrupt("negative link flow", negative, "negative flow")
    corrupt("all flows scaled by 0.999", scale_all, "conservation")
    corrupt("two origins swapped", swap, "conservation")
    corrupt("NaN flow", nan, "non-finite")
    f.write_bytes(good[:-3])
    expect(f"{name}: truncated file", False, f, net, demand, "truncated")
    f.write_bytes(good[:12] + struct.pack("<i", net["links"] + 1) + good[16:])
    expect(f"{name}: wrong link count", False, f, net, demand, "links")

    # feasible but not optimal: move flow of one OD onto a longer path
    P2 = {k: dict(p) for k, p in paths.items()}
    for (oo, s), p in P2.items():
        c = C.link_cost(net, sum(X.values()), 0, 0)
        q = max(p, key=p.get)
        blocked = c.copy(); blocked[q[len(q) // 2]] = 1e9
        d, pred = sp_tree(net, blocked, oo)
        if d[s] < 1e9:
            alt, n = [], s
            while n != oo:
                alt.append(pred[n]); n = net["tail"][pred[n]]
            alt = tuple(reversed(alt)); m = 0.01 * p[q]
            if alt not in p:
                p[q] -= m; p[alt] = m
                write_paths(f, net, P2)
                expect(f"{name}: 1% of one OD on a longer path", False, f, net, demand, "RG")
                break
    k = next(iter(paths)); P3 = {a: dict(b) for a, b in paths.items()}
    q = next(iter(P3[k])); P3[k][q] *= 1.001
    write_paths(f, net, P3)
    expect(f"{name}: OD total off by 0.1%", False, f, net, demand, "demand")
    if len(q) > 1:
        P4 = {a: dict(b) for a, b in paths.items()}
        x = P4[k].pop(q); P4[k][q[:-1]] = x
        write_paths(f, net, P4)
        expect(f"{name}: path stops early", False, f, net, demand, "connect")
    # total link flows alone: accepted as such, but flagged as not verifying OD conservation
    v = sum(X.values())
    f.write_bytes(C.MAGIC + struct.pack("<ii", 0, net["links"]) + v.astype("<f8").tobytes())
    r = expect(f"{name}: link flows only", True, f, net, demand, **kw)
    assert r["od_conservation_verified"] is False
    return X


# Sioux Falls against the published optimum (flows are 1/1000, objective 1/100000 of the published unit)
d = DATA / "SiouxFalls"
net = C.read_net(d / "SiouxFalls_net.tntp")
dem = C.read_trips(d / "SiouxFalls_trips.tntp", net["zones"])
suite("SiouxFalls", net, dem, ref_obj=42.31335287107440e5, obj_tol=1e-9)

# Hand-made: centroids 1-3 may not be passed through, zero-cost links, a parallel link, power 0, B 0
links = [(1, 4, 1, 0, 0, 0), (4, 2, 1, 0, 0, 0), (2, 5, 1, 0, 0, 0), (5, 3, 1, 0, 0, 0), (4, 5, 10, 2, .15, 4),
         (4, 5, 10, 3, .15, 4), (4, 6, 10, 1, 1, 1), (6, 5, 10, 1.5, 1, 0), (5, 4, 10, 2, .15, 4), (3, 5, 1, 0, 0, 0), (4, 1, 1, 0, 0, 0)]
arr = np.array(links, float)
toy = {"zones": 3, "nodes": 6, "ftn": 4, "links": len(links), "tail": arr[:, 0].astype(int) - 1,
       "head": arr[:, 1].astype(int) - 1, "cap": arr[:, 2], "length": arr[:, 2] * 0, "fft": arr[:, 3], "b": arr[:, 4],
       "power": arr[:, 5], "toll": arr[:, 2] * 0}
td = np.array([[0, 5, 20.], [0, 0, 4.], [2., 1., 0]])
suite("toy", toy, td)
cost = C.link_cost(toy, np.arange(11.), 0, 0)
for o in range(3):
    a = sp_tree(toy, cost, o)[0]
    b = C.dijkstra(C.graph(toy, cost), indices=[o + 6])[0][:6]; b[o] = 0
    assert np.allclose(a, b), (a, b)
through = {0: np.zeros(11), 1: np.zeros(11), 2: np.zeros(11)}
through[0][[0, 1, 2, 3]] = [25, 25, 20, 20]     # zone 1 to 3 through centroid 2: free, but forbidden
through[1][[2, 3]] = 4
through[2][[9, 8, 1, 10]] = [3, 3, 1, 2]
f = TMP / "t.bin"
write_origins(f, toy, through)
expect("toy: route through a centroid", False, f, toy, td, "centroids")
assert np.isclose(C.link_cost(toy, np.zeros(11), 0, 0)[7], 1.5 * 2), "power 0 must give fft*(1+B)"

print("ALL PASS" if not failures else f"{failures} FAILED")
sys.exit(bool(failures))
