"""The portfolio problems, read without using any code of our solver.

For periods t = 1..T, with trades D_t = w_t - w_{t-1}:

    max  sum_t [ alpha'w_t - kappa w_t'(X Sigma X' + diag(D)) w_t - sum_i ( spread_it |D_it| + impact_it |D_it|^1.5 ) ]
    s.t. ||w_t||_1 <= 1,  lb <= [1 X]'w_t <= ub,  w_0 given, and with several periods w_T = 0.

`objective` and `violation` judge a plan from the raw data, whatever solver it comes from.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

FACTORS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
DATES = """20220103 20220201 20220301 20220401 20220502 20220601 20220701 20220801 20220901 20221003 20221101 20221201
20230103 20230201 20230301 20230403 20230501 20230601 20230703 20230801 20230831""".split()
GMV, RISK = 1e6, 1e-7


def load(data, date, T=None):
    read = lambda kind: pd.read_parquet(f"{data}/df_{kind}_{date}.parquet")
    first = lambda df: df.dropna(subset=["ticker"]).drop_duplicates("ticker").set_index("ticker")
    alpha, exposure, info = (first(read(k)) for k in ("alpha", "factor_exp", "stock_info"))
    info = info.dropna(subset=["rv", "rv_residual", "adv"])
    info = info[(info.adv != 0) & (info.spread >= 0)]
    names = sorted(set(alpha.index) & set(exposure.index) & set(info.index))
    alpha, exposure, info = alpha.loc[names], exposure.loc[names], info.loc[names].astype({k: float for k in ("rv", "rv_residual", "adv", "spread", "price")})
    n, periods = len(names), T or 1
    X, w0 = exposure[FACTORS].to_numpy(float), np.full(n, 1 / n)
    if T is None:
        volume, spread = info.adv.to_numpy()[:, None], info.spread.to_numpy()[:, None]
        lb, ub = np.r_[-.001, np.full(6, -.1)], np.r_[.001, np.full(6, .1)]
    else:  # volume is U-shaped over the day, and the plan ends without holdings
        u = .5 + 2 * (np.arange(1, T + 1) / T - .5) ** 2
        volume, spread = np.outer(info.adv / u.sum(), u), np.repeat(info.spread.to_numpy()[:, None] / T, T, 1)
        lb, ub = np.r_[0, np.minimum(X.T @ w0, 0)], np.r_[1, np.maximum(X.T @ w0, 0)]
    impact = (info.rv.to_numpy() / np.sqrt(252))[:, None] * np.sqrt(GMV / volume / info.price.to_numpy()[:, None])
    return SimpleNamespace(names=names, n=n, T=periods, N=periods if T is None else T - 1, last=T is not None, kappa=RISK * GMV, alpha=alpha.alpha.to_numpy(float),
                           D=info.rv_residual.to_numpy() ** 2, X=X, Sigma=read("factor_cov")[FACTORS].to_numpy(float), spread=spread, impact=impact, w0=w0, lb=lb, ub=ub)


def plan(p, w):
    """All T periods of a plan; the solvers do not see the final one if it is fixed."""
    return np.hstack([w, np.zeros((p.n, 1))]) if p.last and w.shape[1] == p.T - 1 else w


def objective(p, w):
    w = plan(p, w)
    trade, u = np.abs(np.diff(np.hstack([p.w0[:, None], w]))), p.X.T @ w
    return (p.alpha @ w).sum() - (p.spread * trade).sum() - (p.impact * trade ** 1.5).sum() - p.kappa * ((u * (p.Sigma @ u)).sum() + (p.D @ w ** 2).sum())


def violation(p, w):
    w = plan(p, w)
    e = np.vstack([w.sum(0), p.X.T @ w])
    parts = [np.abs(w).sum(0).max() - 1, (p.lb[:, None] - e).max(), (e - p.ub[:, None]).max(), 0]
    return max(parts + [np.abs(w[:, -1]).max()] if p.last else parts)
