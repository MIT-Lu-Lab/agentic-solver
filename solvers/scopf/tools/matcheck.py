"""Independent check of a solution of a MATPOWER network with line outages against strict limits.

matcheck.py case.m solution_dir

The rules are those of arXiv 2510.13333 (scopf.jl). Prints one line of JSON with violations in p.u.; `rule` is the
largest min(gap to the limit, deviation) of the droop and PV/PQ rules, whose products are held below 1e-5 in the paper.
"""
import glob, json, math, re, sys
import numpy as np


def case(fn):
    s = re.sub(r"%.*", "", open(fn).read())
    T = {}
    for n in ("bus", "gen", "branch", "gencost"):
        m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\]" % n, s, re.S)
        T[n] = [[float(x) for x in l.replace(",", " ").split()] for l in re.split(r"[;\n]", m[1]) if l.strip()]
    m = re.search(r"mpc\.alpha\s*=\s*\[(.*?)\]", s, re.S)
    T["alpha"] = np.array([float(x) for x in re.split(r"[;\s]+", m[1]) if x]) if m else np.ones(len(T["gen"]))
    T["vrate"] = "mpc.vrate" in s
    return float(re.search(r"mpc\.baseMVA\s*=\s*([\d.eE+]+)", s)[1]), T


def states(d):
    def parse(lines):
        out, cur, sec = [], None, ""
        for l in lines:
            l = l.strip()
            if l.startswith("--"):
                sec = l
                if l == "--contingency":
                    cur = {"bus": [], "gen": [], "delta": 0.0, "label": None}
                    out.append(cur)
                elif cur is None:
                    cur = {"bus": [], "gen": [], "delta": 0.0, "label": None}
                    out.append(cur)
                continue
            if not l or l[0].isalpha() and not (sec == "--contingency"):
                continue
            if sec == "--contingency":
                if l != "label":
                    cur["label"] = l
            elif sec == "--bus section":
                cur["bus"].append([float(x) for x in l.split(",")])
            elif sec == "--generator section":
                f = l.split(",")
                cur["gen"].append((int(f[1].strip(" '")), float(f[2]), float(f[3])))
            elif sec == "--delta section":
                cur["delta"] = float(l)
        return out

    r = parse(open(d + "/solution1.txt"))
    for f in sorted(glob.glob(d + "/solution2.*")):
        r += parse(open(f))
    return r


def main(fn, d):
    S, T = case(fn)
    B = np.array([r[:13] for r in T["bus"] if r[1] != 4])
    ix = {int(b): i for i, b in enumerate(B[:, 0])}
    n = len(B)
    G = np.array([r[:10] for r in T["gen"]])
    on = (G[:, 7] > 0) & np.array([int(b) in ix for b in G[:, 0]])
    gb = np.array([ix.get(int(b), 0) for b in G[:, 0]])
    L = [(r + [0, 0])[:13] for r in T["branch"]]
    f = np.array([ix[int(r[0])] for r in L])
    t = np.array([ix[int(r[1])] for r in L])
    br = np.array([r[10] > 0 for r in L])
    L = np.array(L)
    y = 1 / (L[:, 2] + 1j * L[:, 3])
    tap = np.where(L[:, 8] == 0, 1, L[:, 8]) * np.exp(1j * np.radians(L[:, 9]))
    ch = 0.5j * L[:, 4]
    yff, yft, ytf, ytt = (y + ch) / abs(tap) ** 2, -y / tap.conj(), -y / tap, y + ch
    vm = B[:, 11]
    a0, a1 = np.radians(L[:, 11]), np.radians(L[:, 12])
    pad = 1.0472
    a0 = np.where(a0 <= -math.pi / 2, -pad, a0)
    a1 = np.where(a1 >= math.pi / 2, pad, a1)
    z = (a0 == 0) & (a1 == 0)
    a0[z] = -pad
    a1[z] = pad
    own = (
        abs(y)
        * np.maximum(vm[f], vm[t])
        * np.sqrt(vm[f] ** 2 + vm[t] ** 2 - 2 * vm[f] * vm[t] * np.cos(np.maximum(abs(a0), abs(a1))))
    )
    rate = np.where(L[:, 5] > 0, L[:, 5] / S, own)
    st = states(d)
    res = {"states": len(st)}
    worst = {}
    bad = {1e-5: 0, 1e-4: 0, 1e-3: 0}
    per = []
    for k, s in enumerate(st):
        b = np.array(s["bus"])
        assert (b[:, 0] == B[:, 0]).all()
        V = b[:, 1] * np.exp(1j * np.radians(b[:, 2]))
        sh = (B[:, 4] + 1j * (B[:, 5] + b[:, 3])) / S
        P = np.zeros(len(G))
        Q = np.zeros(len(G))
        for g, p, q in s["gen"]:
            P[g - 1] = p / S
            Q[g - 1] = q / S
        live = br.copy()
        if k:
            live[int(s["label"][1:]) - 1] = False
        Sf = V[f] * (yff * V[f] + yft * V[t]).conj() * live
        St = V[t] * (ytf * V[f] + ytt * V[t]).conj() * live
        m = -(B[:, 2] + 1j * B[:, 3]) / S - abs(V) ** 2 * sh.conj()
        np.add.at(m, gb[on], (P + 1j * Q)[on])
        np.add.at(m, f, -Sf)
        np.add.at(m, t, -St)
        v = {
            "balance": max(abs(m.real).max(), abs(m.imag).max()),
            "rating": max(
                0,
                np.maximum(
                    abs(Sf) - rate * (abs(V[f]) if T["vrate"] else 1), abs(St) - rate * (abs(V[t]) if T["vrate"] else 1)
                )[live].max(),
            ),
            "voltage": max(0, (abs(V) - B[:, 11]).max(), (B[:, 12] - abs(V)).max()),
            "shunt": abs(b[:, 3]).max() / S,
            "gen": max(
                0,
                (P - G[:, 8] / S)[on].max(),
                (G[:, 9] / S - P)[on].max(),
                (Q - G[:, 3] / S)[on].max(),
                (G[:, 4] / S - Q)[on].max(),
            ),
        }
        if not k:
            P0, V0 = P.copy(), abs(V)
            C = np.array(
                [
                    (
                        lambda c: np.interp(p * S, c[4 : 4 + 2 * int(c[3]) : 2], c[5 : 5 + 2 * int(c[3]) : 2])
                        if c[0] == 1
                        else sum(x * (p * S) ** (int(c[3]) - 1 - i) for i, x in enumerate(c[4 : 4 + int(c[3])]))
                    )(c)
                    for c, p in zip(T["gencost"], P)
                ]
            )
            res["cost"] = float(C[on].sum())
        else:
            e = P - P0 - T["alpha"] * s["delta"] / S
            w = abs(V)[gb] - V0[gb]
            v["rule"] = float(
                max(
                    np.minimum(np.maximum(-e, 0), G[:, 8] / S - P)[on].max(),
                    np.minimum(np.maximum(e, 0), P - G[:, 9] / S)[on].max(),
                    np.minimum(np.maximum(-w, 0), G[:, 3] / S - Q)[on].max(),
                    np.minimum(np.maximum(w, 0), Q - G[:, 4] / S)[on].max(),
                )
            )
        h = max(v.values())
        per.append((float(h), s["label"] or "base", max(v, key=v.get)))
        for q in v:
            worst[q] = max(worst.get(q, 0), float(v[q]))
        for q in bad:
            bad[q] += h > q
    res["max"] = {q: float("%.3g" % x) for q, x in worst.items()}
    res["over"] = {str(q): int(x) for q, x in bad.items()}
    res["worst"] = [(l, w, float("%.3g" % h)) for h, l, w in sorted(per, reverse=True)[:4]]
    res["bad"] = [l for h, l, w in per if not h <= 1e-5]
    print(json.dumps(res))


main(*sys.argv[1:3])
