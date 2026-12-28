#!/usr/bin/env python3
"""Generates new random tracking QPs of the 24 sizes of the benchmark suite.

usage: make_heldout.py --seed S --out DIR [--check PROBLEMS]

The problems follow the distribution that the suite describes in gen_mpc_problem.py: Q ~ U(0, 10),
R = 0.1, A with largest singular value 1, B ~ U(-1, 1), the reference is the response to inputs
~ N(0, 1), and TinyMPC's cached matrices come from the Riccati iteration with rho added to Q and R.
They are written as the header files that the benchmark expects. --check recomputes the cached
matrices of the problems in the directory PROBLEMS, which come with the suite, and compares them.
"""
import argparse
import os
import re

import numpy as np

SIZES = ([(f"Nh_{n}", 10, 4, n) for n in (4, 8, 12, 16, 30, 40, 50)]
         + [(f"nu_{m}", 10, m, 10) for m in (4, 8, 12, 16, 20, 24, 28, 32)]
         + [(f"nx_{n}", n, 4, 10) for n in (4, 8, 10, 12, 16, 20, 24, 28, 32)])
RHO, NTOTAL = 0.1, 200


def cache(A, B, Q, R):
    """TinyMPC's cached matrices."""
    Q, R = Q + RHO * np.eye(len(Q)), R + RHO * np.eye(len(R))
    P, K0 = Q, 0
    while True:
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(K - K0)) < 1e-10:
            break
        K0 = K
    AmBKt = (A - B @ K).T
    return dict(Kinf=K, Pinf=P, Quu_inv=np.linalg.inv(R + B.T @ P @ B), AmBKt=AmBKt,
                coeff_d2p=K.T @ R - AmBKt @ P @ B)


def generate(rng, nx, nu, N):
    Q, R = np.diag(rng.uniform(0, 10, nx)), 0.1 * np.eye(nu)
    u = rng.normal(size=(nu, NTOTAL - 1))
    while True:
        U, S, Vh = np.linalg.svd(rng.uniform(-1, 1, (nx, nx)))
        sign = np.sign(U[np.abs(U).argmax(0), range(nx)])  # makes the result independent of LAPACK
        A = (U * sign * S / S[0]) @ (Vh.T * sign)
        B = rng.uniform(-1, 1, (nx, nu))
        blocks = [B]
        for _ in range(nx - 1):
            blocks.append(A @ blocks[-1])
        if np.linalg.matrix_rank(np.hstack(blocks)) == nx:
            break
    x = np.zeros((NTOTAL, nx))
    for k in range(NTOTAL - 1):
        x[k + 1] = A @ x[k] + B @ u[:, k]
    return dict(Adyn=A, Bdyn=B, Q=np.diag(Q), Qf=(N - 1) * np.diag(Q), R=np.diag(R),
                **cache(A, B, Q, R)), x


def array(name, a):
    values = ",\n  ".join(", ".join(repr(float(v)) for v in row) for row in np.atleast_2d(a))
    return f"const PROGMEM tinytype {name}_data[{a.size}] = {{\n  {values}\n}};\n"


def write(path, nx, nu, N, params, xref):
    os.makedirs(path, exist_ok=True)
    head = '#include "types.hpp"\n#pragma once\n'
    files = {
        "constants.hpp": f"#define NSTATES {nx}\n#define NINPUTS {nu}\n#define NHORIZON {N}\n",
        "rand_prob_tinympc_xbar.hpp": head + array("Xref", xref),
        "rand_prob_tinympc_params.hpp": head + f"const PROGMEM tinytype rho_value = {RHO};\n"
                                        + "".join(array(k, v) for k, v in params.items())}
    for name, text in files.items():
        with open(os.path.join(path, name), "w") as f:
            f.write(text)


def check(problems):
    for name, nx, nu, _ in SIZES:
        with open(os.path.join(problems, "prob_" + name, "rand_prob_tinympc_params.hpp")) as f:
            arrays = {k: np.array([float(v) for v in re.split(r"[,\s]+", body) if v])
                      for k, body in re.findall(r"(\w+)_data\[[^]]*\]\s*=\s*\{([^}]*)\}", f.read())}
        A, B = arrays["Adyn"].reshape(nx, nx), arrays["Bdyn"].reshape(nx, nu)
        mine = cache(A, B, np.diag(arrays["Q"]), np.diag(arrays["R"]))
        error = max(np.abs(v.ravel() - arrays[k]).max() / max(1, np.abs(v).max())
                    for k, v in mine.items())
        print(f"{name}: largest relative difference {error:.1e}, "
              f"largest singular value of A {np.linalg.norm(A, 2):.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out")
    ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        check(a.check)
    if a.out:
        for i, (name, nx, nu, N) in enumerate(SIZES):
            rng = np.random.RandomState([a.seed, i])  # its stream is the same in all versions of NumPy
            write(os.path.join(a.out, "prob_" + name), nx, nu, N, *generate(rng, nx, nu, N))
        with open(os.path.join(a.out, "seed.txt"), "w") as f:
            f.write(f"{a.seed}\n")
