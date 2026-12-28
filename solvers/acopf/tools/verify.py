"""Check a solution written with --sol= against the raw MATPOWER case. Shares no code with the solver.

verify.py case.m solution

Prints the objective, the cost recomputed from the generator outputs, and the largest violation (p.u. or rad) of each
kind of constraint.
"""
import sys, re, cmath, math


def table(t, name):
    m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\]" % name, t, re.S)
    return [
        [float(x) for x in l.split("%")[0].replace(";", " ").split()]
        for l in m[1].strip().split("\n")
        if l.split("%")[0].strip(" ;\t")
    ]


def check(case, sol):
    t = open(case).read()
    base = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.eE+]+)", t)[1])
    bus, gen, br, gc = (table(t, n) for n in ("bus", "gen", "branch", "gencost"))
    V, G, obj = {}, {}, None
    for l in open(sol):
        a = l.split()
        if a[0] == "objective":
            obj = float(a[1])
        elif a[0] == "bus":
            V[int(a[1])] = cmath.rect(float(a[3]), float(a[2]))
        elif a[0] == "gen":
            G[int(a[1])] = complex(float(a[2]), float(a[3]))
    act = {int(b[0]) for b in bus if b[1] != 4}
    e = dict(balance=0.0, volt=0.0, gen=0.0, thermal=0.0, angle=0.0)
    cost = 0.0
    S = {i: 0j for i in act}
    for b in bus:
        i = int(b[0])
        if i not in act:
            continue
        v = abs(V[i])
        S[i] -= complex(b[2], b[3]) / base + v * v * complex(b[4], -b[5]) / base
        e["volt"] = max(e["volt"], v - b[11], b[12] - v)
    on = [g for g, r in enumerate(gen) if r[7] > 0 and int(r[0]) in act]
    key = lambda g: g  # solution files number generators from 0, in file order
    if {key(g) for g in on} != set(G):
        raise SystemExit("generator list differs from the case file")
    for g in on:
        r, s = gen[g], G[key(g)]
        S[int(r[0])] += s
        e["gen"] = max(e["gen"], s.real - r[8] / base, r[9] / base - s.real, s.imag - r[3] / base, r[4] / base - s.imag)
        n = int(gc[g][3])
        p = s.real * base
        cost += sum(c * p ** (n - 1 - k) for k, c in enumerate(gc[g][4 : 4 + n]))
    for r in br:
        i, j = int(r[0]), int(r[1])
        if r[10] == 0 or i not in act or j not in act:
            continue
        y = 1 / complex(r[2], r[3])
        c = 0.5j * r[4]
        tap = cmath.rect(r[8] or 1.0, math.radians(r[9]))
        If = (y + c) / abs(tap) ** 2 * V[i] - y / tap.conjugate() * V[j]
        It = (y + c) * V[j] - y / tap * V[i]
        sf, st = V[i] * If.conjugate(), V[j] * It.conjugate()
        S[i] -= sf
        S[j] -= st
        if r[5] > 0:
            e["thermal"] = max(e["thermal"], abs(sf) - r[5] / base, abs(st) - r[5] / base)
        d = cmath.phase(V[i] * V[j].conjugate())
        e["angle"] = max(e["angle"], d - math.radians(r[12]), math.radians(r[11]) - d)
    e["balance"] = max(max(abs(s.real), abs(s.imag)) for s in S.values())
    return obj, cost, e, len(on), len(G)


if __name__ == "__main__":
    o, c, e, n, m = check(*sys.argv[1:3])
    print(
        "objective %.10e recomputed %.10e rel.diff %.1e | gens %d/%d | " % (o, c, abs(o - c) / abs(c), n, m)
        + " ".join("%s %.1e" % x for x in e.items())
    )
