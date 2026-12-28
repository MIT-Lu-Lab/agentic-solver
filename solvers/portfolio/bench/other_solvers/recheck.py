#!/usr/bin/env python3
"""Recomputes the objective and the largest violation of all stored MOSEK solutions from the raw data.

usage: recheck.py PORTFOLIO > mosek_check.csv
"""
import csv
import glob
import sys
from multiprocessing import Pool

import pandas as pd

from problem import DATES, load, objective, violation

REPO = sys.argv[1]


def check(date):
    out = []
    for kind, T in ("single", None), ("multi", 10):
        p = load(f"{REPO}/data", date, T)
        for form in "rescaled", "original":
            run = f"{REPO}/results/new/mosek_{form}_{kind}"  # written by bench/run.sh
            said = {r["instance"]: float(r["objective"]) for r in csv.DictReader(open(run + ".csv"))}[date]
            for file in glob.glob(f"{run}/mosek_solution/{date}.parquet"):
                s = pd.read_parquet(file)
                assert list(s.iloc[:, 0]) == p.names, file
                w = s.iloc[:, 1:].to_numpy(float)
                out.append([kind, form, date, f"{violation(p, w):.3g}", f"{objective(p, w) - said:.3g}"])
    return out


if __name__ == "__main__":
    print("kind,form,date,primal_res,objective_minus_reported")
    with Pool(4) as pool:
        for rows in pool.imap(check, DATES):
            for r in rows:
                print(*r, sep=",", flush=True)
