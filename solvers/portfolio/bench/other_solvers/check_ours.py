#!/usr/bin/env python3
"""Runs our solver on all instances, and judges its plans with problem.py, which shares no code with it.

usage: check_ours.py PORTFOLIO LIBAPS.so OTHERS.csv > our_check.csv

LIBAPS.so is the library built from the repo, OTHERS.csv has runs of the other solvers (run.py). Columns: the largest violation, how
far the objective is below the bound that our solver claims, and how far the best plan of the other solvers is below that bound. If
the bound were wrong, the last two could not both be close to zero, unless all solvers were wrong in the same way.
"""
import csv
import sys
from ctypes import CDLL, POINTER, Structure, byref, c_double, c_int
from multiprocessing import Pool

import numpy as np

from problem import DATES, load, objective, violation

REPO, LIB, OTHERS = sys.argv[1:]
real, reals = c_double, POINTER(c_double)


class Problem(Structure):
    _fields_ = [(k, c_int) for k in ("n", "T", "nf")] + [(k, real) for k in ("kappa", "b", "gross")] + [
        (k, reals) for k in "alpha D X Sigma spread impact w0 w_target lb ub".split()]


class Options(Structure):
    _fields_ = [("tol_feas", real), ("tol_gap", real)] + [(k, c_int) for k in ("max_iter", "threads", "verbose", "method")]


class Result(Structure):
    _fields_ = [("status", c_int), ("iterations", c_int)] + [(k, real) for k in ("pobj", "dobj", "viol", "solve_time")] + [("method", c_int)]


def solve(p):
    kept = {k: np.asfortranarray(getattr(p, k), dtype=float) for k in "alpha D X Sigma spread impact w0 lb ub".split()}
    kept["w_target"] = np.zeros(p.n) if p.last else None
    at = {k: v.ctypes.data_as(reals) if v is not None else None for k, v in kept.items()}
    w, r = np.zeros((p.n, p.T), order="F"), Result()
    CDLL(LIB).aps_solve(byref(Problem(n=p.n, T=p.T, nf=6, kappa=p.kappa, b=1.5, gross=1, **at)), byref(Options(1e-8, 1e-8, 200, 4, 0, 0)), w.ctypes.data_as(reals), byref(r))
    return w, r


def check(date):
    out = []
    for kind, T in ("single", None), ("multi", 10):
        p = load(f"{REPO}/data", date, T)
        w, r = solve(p)
        bound, size = -r.dobj, max(1, abs(r.dobj))
        best = max([float(x["objective"]) for x in csv.DictReader(open(OTHERS)) if (x["date"], x["kind"]) == (date, kind) and x["objective"] and float(x["violation"]) <= 1e-9], default=np.nan)
        out.append([kind, date, r.status, f"{violation(p, w):.3g}", f"{(bound - objective(p, w)) / size:.3g}", f"{(bound - best) / size:.3g}"])
    return out


if __name__ == "__main__":
    print("kind,date,status,primal_res,gap,gap_of_best_other")
    with Pool(4) as pool:
        for rows in pool.imap(check, DATES):
            for r in rows:
                print(*r, sep=",", flush=True)
