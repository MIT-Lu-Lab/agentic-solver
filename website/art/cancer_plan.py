#!/usr/bin/env python3
"""Makes data/cancer_plan.json: the small treatment in the page head of the radiation therapy page.

usage: python3 art/cancer_plan.py ../solvers/radiotherapy        (needs numpy, scipy, h5py, radoptlib and a C compiler)

The patient is made up: one slice, a tumor that bends around the spinal cord, 72 beam directions with 26 strips each. The
beams are parallel and get weaker with depth. The strengths of the strips are optimized by the CPU package of the solver
repo, from a problem of the same form as the benchmark, and accepted by RadOptLIB at 1e-8. static/site.js computes the
dose from them with the same formula as `dose` below. Lengths are in cm, y points to the back of the patient.
"""
import json, sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

BODY, CORD, ORGANS = (17, 11), (0, 3.6, 1.3), [(-9.6, .6, 2.7, 4), (9.6, .6, 2.7, 4)]
CENTER, INNER, OUTER, OPEN = (0, 1.6), 2.5, 5.3, 28  # the tumor is a ring around the cord, open by 2 x 62 degrees at the back
ANGLES, STRIPS, WIDTH, WEAKER, BLUR = 72, 26, .5, .045, .16


def dose(p):
    """dose at the points p per unit strength of every strip, one row per point"""
    out = []
    for a in np.arange(ANGLES) * 2 * np.pi / ANGLES:
        along, across = np.array([-np.sin(a), np.cos(a)]), np.array([np.cos(a), np.sin(a)])
        m, v = p / BODY, along / BODY  # where the beam enters the body: |m - t v| = 1
        depth = (m @ v + np.sqrt((m @ v)**2 + (v @ v) * np.maximum(0, 1 - (m * m).sum(1)))) / (v @ v)
        s = ((p - CENTER) @ across)[:, None] - WIDTH * (np.arange(STRIPS) - (STRIPS - 1) / 2)
        edge = lambda u: 1 / (1 + np.exp(-u / BLUR))
        d = np.exp(-WEAKER * depth)[:, None] * (edge(s + WIDTH / 2) - edge(s - WIDTH / 2))
        out.append(np.where(d > 1e-4, d, 0))
    return sp.csr_matrix(np.hstack(out))


def problem(step=.4):
    x, y = np.meshgrid(np.arange(-BODY[0], BODY[0] + step, step), np.arange(-BODY[1], BODY[1] + step, step))
    p = np.stack([x.ravel(), y.ravel()], 1)
    p = p[((p / BODY)**2).sum(1) < 1]
    from_cord = p - CORD[:2]
    r, turn = np.hypot(*from_cord.T), np.degrees(np.arctan2(-from_cord[:, 1], np.abs(from_cord[:, 0])))
    tumor = (r > INNER) & (r < OUTER) & (turn > -OPEN)
    cord = r < CORD[2] + .3
    organ = np.any([((p - o[:2]) / o[2:])**2 @ [1, 1] < 1 for o in ORGANS], 0)
    rest = ~(tumor | cord | organ) & ~((r > INNER - .7) & (r < OUTER + .7) & (turn > -OPEN - 12))
    A = dose(p)
    q = A.shape[1]
    rows = []  # (dose rows, limit, linear cost, quadratic cost) of penalties for a dose above the limit
    n = tumor.sum()
    rows.append((-A[tumor], -1.0, 0, 400 / n))
    rows.append((A[tumor], 1.03, 0, 200 / n))
    rows.append((A[cord], .22, 0, 60 / cord.sum()))
    rows.append((A[organ], .15, 0, 30 / organ.sum()))
    rows.append((A[rest], .3, 0, 60 / rest.sum()))
    k = [M.shape[0] for M, *_ in rows]
    G = sp.vstack([sp.hstack([sp.vstack([M for M, *_ in rows]), -sp.eye(sum(k))]), sp.hstack([A[tumor], sp.csr_matrix((n, sum(k)))])]).tocsr()
    h = np.concatenate([np.full(m, limit) for m, (_, limit, *_) in zip(k, rows)] + [np.full(n, 1.12)])
    line = sp.diags([1.0, -1.0], [0, 1], shape=(STRIPS - 1, STRIPS))
    turn = sp.eye(ANGLES) - sp.csr_matrix(np.roll(np.eye(ANGLES), 1, 1))
    smooth = sp.kron(sp.eye(ANGLES), line.T @ line) + sp.kron(turn.T @ turn, sp.eye(STRIPS))
    Q = sp.block_diag([2 * smooth + .02 * sp.eye(q) + 2e-3 * A[rest].T @ A[rest], sp.diags(np.concatenate([np.full(m, 2 * w) for m, (*_, w) in zip(k, rows)]))]).tocsr()
    Q = ((Q + Q.T) / 2).tocsr()
    Q.sort_indices(), G.sort_indices()
    size = q + sum(k)
    from radoptlib.io import Problem
    return Problem(name="slice", Q=Q, q=np.zeros(size), c=0.0, G=G, h=h, l=np.zeros(size), u=np.full(size, np.inf), info={}, format_note=""), A, tumor, cord


def main(repo):
    sys.path.insert(0, str(Path(repo) / "cpu"))
    import radoptlib
    from radopt_cpu import Instance, solve
    qp, A, tumor, cord = problem()
    inst = Instance(qp)
    r = solve(inst, tol=1e-8)
    if not radoptlib.evaluate_solution(qp, r.x, r.y, r.z_l, r.z_u, 1e-8)["ok"]:
        raise SystemExit("RadOptLIB does not accept the solution")
    w = r.x[:A.shape[1]]
    d = A @ w
    print(r, inst.stats, f"\ntumor {d[tumor].min():.2f} to {d[tumor].max():.2f}, cord at most {d[cord].max():.2f}", qp.G.shape)
    unit = w.max() / 99
    out = dict(body=BODY, cord=CORD, organs=ORGANS, center=CENTER, tumor=[INNER, OUTER, OPEN], width=WIDTH, weaker=WEAKER, blur=BLUR, unit=float(f"{unit / np.median(d[tumor]):.5g}"),
               strips=np.rint(w / unit).astype(int).reshape(ANGLES, STRIPS).tolist())
    (Path(__file__).parents[1] / "data/cancer_plan.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
