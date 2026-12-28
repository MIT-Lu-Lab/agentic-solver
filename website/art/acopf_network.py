#!/usr/bin/env python3
"""Makes data/acopf_network.json: the three grids in the page head of AC optimal power flow.

usage: python3 art/acopf_network.py CASE.m SOLUTION        (needs numpy and scipy; once for each case, three minutes for the largest)

CASE.m is pglib_opf_case1354_pegase.m, pglib_opf_case9241_pegase.m or pglib_opf_case78484_epigrids.m of PGLib-OPF. SOLUTION is a file
with the lines va and vm (angle and magnitude of the voltage at every bus that has a line), here that of MadNLP. The cases have no
coordinates, so the buses are placed by stress majorization: the distance on the page follows the number of lines between two buses.
Large grids use the distances to a few hundred buses only. The width of a line is its power flow."""
import json, re, sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh

text = re.sub(r"%.*", "", Path(sys.argv[1]).read_text())
table = lambda n: np.array([[float(x) for x in r.split()] for r in re.search(r"mpc\." + n + r"\s*=\s*\[(.*?)\];", text, re.S)[1].replace(";", "\n").split("\n") if r.strip()])
bus, line = table("bus"), table("branch")
name, line = str(len(bus)), line[line[:, 10] > 0]
bus = bus[np.isin(bus[:, 0], line[:, :2])]
at = {int(b): k for k, b in enumerate(bus[:, 0])}; n = len(bus)
f, t = (np.array([at[int(b)] for b in line[:, k]]) for k in (0, 1))


def small():
    """All pairs of buses."""
    d = shortest_path(csr_matrix((np.ones(len(f)), (f, t)), (n, n)), directed=False, unweighted=True)
    np.fill_diagonal(d, 1); w = d**-2.; np.fill_diagonal(w, 0); np.fill_diagonal(d, 0)
    c = d**2; c = -.5 * (c - c.mean(0) - c.mean(1)[:, None] + c.mean())
    v, u = eigsh(c, 2, v0=np.ones(n)); x = u * np.sqrt(v)
    F, wd = cho_factor(np.diag(w.sum(1)) - w + 1 / n), w * d
    for _ in range(60):
        b = -wd / (np.sqrt(((x[:, None] - x[None])**2).sum(2)) + 1e-9); np.fill_diagonal(b, 0); np.fill_diagonal(b, -b.sum(1))
        x = cho_solve(F, b @ x)
    return x


def large(pivots, steps):
    """Pairs of buses one or two lines apart, and the distances to some pivots that are far from each other."""
    g = csr_matrix((np.ones(len(f)), (f, t)), (n, n)); g = ((g + g.T) > 0).astype(float).tocsr()
    d, pivot, near = np.empty((n, pivots), np.float32), [int(np.argmax(np.diff(g.indptr)))], np.full(n, np.inf)
    for k in range(pivots):
        dist, front, step = np.full(n, -1), np.array([pivot[-1]]), 0
        dist[front] = 0
        while len(front):
            step += 1; front = np.unique(g[front].indices); front = front[dist[front] < 0]; dist[front] = step
        d[:, k] = dist; near = np.minimum(near, dist); pivot.append(int(np.argmax(near)))
    pivot = np.array(pivot[:pivots])
    c = d**2; c = c - c.mean(0) - c.mean(1)[:, None] + c.mean()
    x = -.5 * (c @ np.linalg.eigh(c.T @ c)[1][:, :-3:-1]); x *= d.max() / 2 / np.sqrt((x**2).sum(1)).max()
    x += np.random.default_rng(1).normal(0, .05, x.shape)
    w = np.bincount(d.argmin(1), minlength=pivots) / np.maximum(d, 1)**2; w[pivot, np.arange(pivots)] = 0
    two = g @ g; two.setdiag(0); two = two - two.multiply(g > 0); two.eliminate_zeros()
    (i, j), (a, b) = g.nonzero(), two.nonzero()
    i, j, far = np.r_[i, a], np.r_[j, b], np.r_[np.ones(len(i)), np.full(len(a), 2.)]
    total = w.sum(1) + np.bincount(i, far**-2, n)
    for _ in range(steps):
        p, new = x[pivot], np.empty((n, 2))
        for s in range(0, n, 8192):
            q = x[s:s + 8192, None] - p; r = np.sqrt((q**2).sum(2)) + 1e-9
            new[s:s + 8192] = (w[s:s + 8192, :, None] * (p + d[s:s + 8192, :, None] * q / r[..., None])).sum(1)
        q = x[i] - x[j]; pull = (far**-2)[:, None] * (x[j] + q * (far / (np.sqrt((q**2).sum(1)) + 1e-9))[:, None])
        x = (new + np.c_[np.bincount(i, pull[:, 0], n), np.bincount(i, pull[:, 1], n)]) / total[:, None]
    return x


def path(lines):
    """One SVG path, in relative moves. Lines that share an end follow each other."""
    ends, left, out, pen = {}, set(range(len(lines))), [], (0, 0)
    for k, line in enumerate(lines):
        for p in line: ends.setdefault(p, []).append(k)
    move = lambda p, q: f"{q[0] - p[0]} {q[1] - p[1]}".replace(" -", "-")
    for k in range(len(lines)):
        if k not in left: continue
        out.append("m" + move(pen, lines[k][0]) + "l"); pen = lines[k][0]; first = True
        while k is not None:
            left.discard(k); a, b = lines[k]; p = b if a == pen else a
            step = move(pen, p); out.append(step if first or step[0] == "-" else " " + step); first = False
            pen = p; k = next((e for e in ends[p] if e in left), None)
    return "".join(out)


X = {r.split()[0]: np.array(r.split()[1:], float) for r in Path(sys.argv[2]).read_text().splitlines()}
V = X["vm"] * np.exp(1j * X["va"]); tap = np.where(line[:, 8] == 0, 1, line[:, 8]) * np.exp(1j * np.radians(line[:, 9])); y = 1 / (line[:, 2] + 1j * line[:, 3])
assert len(V) == n
flow = abs(V[f] * np.conj((y + .5j * line[:, 4]) / abs(tap)**2 * V[f] - y / tap.conj() * V[t]))
x = small() if n < 3000 else large(300, 80) if n < 30000 else large(200, 120)
x = np.round((x - (x.min(0) + x.max(0)) / 2) / (x.max(0) - x.min(0)).max() * 588 + 300).astype(int).tolist()
# five widths; in a large grid the widest is for more than a few lines
level = np.digitize((flow / np.sort(flow)[-max(1, len(flow) // 2000)]).clip(0, 1)**.7, [.06, .14, .27, .5])
seen, lines = set(), [[] for _ in range(5)]
for k in np.argsort(-flow, kind="stable"):   # lines between the same two points of the page: only the one with the most power
    ends = tuple(sorted((tuple(x[f[k]]), tuple(x[t[k]]))))
    if ends[0] != ends[1] and ends not in seen: seen.add(ends); lines[level[k]].append(ends)
file = Path(__file__).parents[1] / "data/acopf_network.json"
grids = json.loads(file.read_text()) if file.exists() else {}
grids[name] = [path(sorted(part)) for part in lines]
file.write_text(json.dumps(dict(sorted(grids.items(), key=lambda g: int(g[0]))), indent=0) + "\n")
print(name, "buses,", [len(part) for part in lines], "lines,", sum(map(len, grids[name])), "characters")
