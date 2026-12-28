"""Change a MATPOWER case at random.

perturb.py in.m out.m seed [--load P] [--scale S] [--lines N] [--gens N] [--limits P]

--load P     move the P and Q load of each bus by its own random share of at most P
--scale S    multiply all loads by S
--lines N    switch off N random lines, never the only line of a bus
--gens N     switch off N random generators
--limits P   change the branch ratings by at most P
"""
import random, re, sys

a = sys.argv[1:]
src, dst, seed = a[0], a[1], int(a[2])
opt = {a[i]: float(a[i + 1]) for i in range(3, len(a), 2)}
R = random.Random(seed)
t = open(src).read()


def edit(name, fn):
    """Apply fn(list of rows) in place to one table, leaving all other text alone."""
    global t
    m = re.search(r"(mpc\.%s\s*=\s*\[)(.*?)(\])" % name, t, re.S)
    lines = m[2].split("\n")
    rows = []
    for i, l in enumerate(lines):
        v = l.split("%")[0].replace(";", " ").split()
        if v:
            rows.append((i, v))
    fn([v for _, v in rows])
    for i, v in rows:
        lines[i] = "\t" + "\t ".join(v) + ";"
    t = t[: m.start(2)] + "\n".join(lines) + t[m.end(2) :]


p, s = opt.get("--load", 0), opt.get("--scale", 1)
if p or s != 1:

    def loads(rows):
        for v in rows:
            u = s * (1 + R.uniform(-p, p))
            v[2] = repr(float(v[2]) * u)
            v[3] = repr(float(v[3]) * u)

    edit("bus", loads)


def branches(rows):
    q = opt.get("--limits", 0)
    if q:
        for v in rows:
            v[5] = repr(float(v[5]) * (1 + R.uniform(-q, q)))
    n = int(opt.get("--lines", 0))
    deg = {}
    on = [v for v in rows if v[10] != "0"]
    for v in on:
        for b in v[:2]:
            deg[b] = deg.get(b, 0) + 1
    R.shuffle(on)
    for v in on:
        if n and deg[v[0]] > 2 and deg[v[1]] > 2:
            v[10] = "0"
            n -= 1
            deg[v[0]] -= 1
            deg[v[1]] -= 1


if "--limits" in opt or "--lines" in opt:
    edit("branch", branches)


def gens(rows):
    on = [v for v in rows if float(v[7]) > 0]
    for v in R.sample(on, min(int(opt["--gens"]), len(on) - 1)):
        v[7] = "0"


if "--gens" in opt:
    edit("gen", gens)
open(dst, "w").write(t)
