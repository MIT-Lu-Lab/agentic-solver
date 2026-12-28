"""Turn a GO Challenge 1 scenario into a MATPOWER case with the rules of arXiv 2510.13333 (goc1.jl, reg_l1 = false).

goc2mat.py scenario_dir out.m

Strict limits, the voltage limits of the base case in all states, one common response, switched shunts fixed at their
initial value, ratings times voltage. Also writes out.txt: branch numbers of the line outages, in the order of the file.
"""
import os, sys

d, out = sys.argv[1:3]
S = 100.0
path = lambda e: next(p for p in (f"{d}/case.{e}", f"{d}/../case.{e}") if os.path.exists(p))
num = lambda s: float(s) if s.strip() else 0.0


def sections(fn, skip):
    L = open(fn).read().replace("\r", "").split("\n")
    sec, q = 0, skip
    while q < len(L):
        p = L[q].strip()
        q += 1
        if p.startswith("Q"):
            return
        if p == "0" or p[:2] in ("0 ", "0/"):
            sec += 1
            continue
        if p:
            yield sec, [x.strip().strip("'\"").strip() for x in p.split(",")], L, q


bus, gen, br, gi, bi, eat = {}, [], [], {}, {}, 0
for sec, r, L, q in sections(path("raw"), 3):
    if sec == 0:
        S = float(open(path("raw")).readline().split(",")[1])
        b = int(r[0])
        bus[b] = [b, 1, 0, 0, 0, 0, 1, num(r[7]), num(r[8]), num(r[2]) or 1, 1, num(r[9]), num(r[10])]
    elif sec == 1 and int(r[2]) > 0:
        bus[int(r[0])][2] += num(r[5])
        bus[int(r[0])][3] += num(r[6])
    elif sec == 2 and int(r[2]) > 0:
        bus[int(r[0])][4] += num(r[3])
        bus[int(r[0])][5] += num(r[4])
    elif sec == 3:
        gi[int(r[0]), r[1]] = len(gen)
        gen.append(
            [int(r[0]), num(r[2]), num(r[3]), num(r[4]), num(r[5]), 1, S, int(int(r[14]) > 0), num(r[16]), num(r[17])]
        )
    elif sec == 4:
        br.append(
            [
                int(r[0]),
                int(r[1]),
                num(r[3]),
                num(r[4]),
                num(r[5]),
                num(r[6]),
                num(r[6]),
                num(r[8]),
                0,
                0,
                int(int(r[13]) > 0),
                -360,
                360,
            ]
        )
        bi[int(r[0]), int(r[1]), r[2]] = len(br)
    elif sec == 5:
        if eat:
            eat -= 1
            continue
        eat = 3
        r2, r3, r4 = (L[q + k].split(",") for k in range(3))
        if int(r[11]) > 0:
            bus[int(r[0])][4] += S * num(r[7])
            bus[int(r[0])][5] += S * num(r[8])  # magnetising admittance; stays if this very branch is lost
        br.append(
            [
                int(r[0]),
                int(r[1]),
                num(r2[0]),
                num(r2[1]),
                0,
                num(r3[3]),
                num(r3[3]),
                num(r3[5]),
                num(r3[0]) / num(r4[0]),
                num(r3[2]),
                int(int(r[11]) > 0),
                -360,
                360,
            ]
        )
        bi[int(r[0]), int(r[1]), r[3]] = len(br)
    elif sec == 16 and int(r[3]) > 0:
        bus[int(r[0])][5] += num(r[9])
for g in gen:
    bus[g[0]][1] = 2
ref = max((g for g in gen if g[7]), key=lambda g: g[8])
bus[ref[0]][1] = 3
disp, tab, pwl, points = {}, {}, {}, 0
for sec, r, L, q in sections(path("rop"), 0):
    if sec == 5:
        disp[int(r[0]), r[1]] = int(r[3])
    elif sec == 6:
        tab[int(r[0])] = int(r[6])
    elif sec == 10:
        if points:
            points -= 1
            pwl[cur].append((num(r[0]), num(r[1])))
        else:
            cur = int(r[0])
            points = int(r[2])
            pwl[cur] = []
alpha = [0.0] * len(gen)
for sec, r, L, q in sections(path("inl"), 0):
    if sec == 0 and (int(r[0]), r[1]) in gi:
        alpha[gi[int(r[0]), r[1]]] = num(r[5])
cost = [None] * len(gen)
for k, t in disp.items():
    if k in gi:
        c = []
        [c.append(z) for z in pwl[tab[t]] if not c or z[0] > c[-1][0]]
        cost[gi[k]] = [1, 0, 0, len(c)] + [x for z in c for x in z]
w = max(len(c) for c in cost if c)
cost = [(c or [1, 0, 0, 2, 0, 0, 1, 0]) for c in cost]
cost = [c + [0] * (w - len(c)) for c in cost]
outage = []
for l in open(path("con")):
    t = l.split()
    if t and t[0] == "OPEN":
        a, b, c = int(t[4]), int(t[7]), t[9].strip("'")
        outage.append(bi.get((a, b, c)) or bi[b, a, c])
with open(out, "w") as f:
    f.write(f"function mpc = c\nmpc.version = '2';\nmpc.baseMVA = {S:g};\nmpc.vrate = 1;\n")
    for n, t in (
        ("bus", bus.values()),
        ("gen", gen),
        ("branch", br),
        ("gencost", cost),
        ("alpha", [[a] for a in alpha]),
    ):
        f.write(f"mpc.{n} = [\n" + "".join("\t" + "\t".join(repr(x) for x in r) + ";\n" for r in t) + "];\n")
open(out[:-2] + ".txt", "w").write("\n".join(map(str, outage)) + "\n")
