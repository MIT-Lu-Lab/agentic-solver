#!/usr/bin/env python3
"""Makes data/portfolio_plan.json: the small rebalancing in the page head of the portfolio page.

usage: python3 art/portfolio_plan.py        (needs numpy and cvxpy)

Everything is made up: 14 stocks with random expected returns and costs, and three risk factors. Both plans maximize the
expected return minus risk, the spread and a market impact that grows with the size of a trade to the power 1.5. The first
one chooses the trades of ten periods. Impact is lower when more is traded, as at the start and the end of a day. The second
one only chooses the new holdings. Money is neither added nor taken out, and no stock may be more than 20%.
"""
import json
from pathlib import Path

import cvxpy as cp
import numpy as np

STOCKS, FACTORS, SEED = 14, 3, 46
VOLUME = np.array([1.9, 1.25, .95, .8, .7, .7, .8, .95, 1.25, 1.7])
rng = np.random.default_rng(SEED)
now = rng.dirichlet(np.full(STOCKS, 4.))
gain, loads, own = rng.normal(0, .02, STOCKS), rng.normal(0, .05, (STOCKS, FACTORS)), rng.uniform(.05, .10, STOCKS)
spread, impact = rng.uniform(.0002, .0008, STOCKS), rng.uniform(.06, .14, STOCKS)


def plan(volume, weight):
    """holdings after every period; `weight` is how much the return and risk of each period count"""
    x, last, value, rules = cp.Variable((len(volume), STOCKS), nonneg=True), now, 0, []
    for t, v in enumerate(volume):
        trade = x[t] - last
        value += weight[t] * (gain @ x[t] - 3 * (cp.sum_squares(loads.T @ x[t]) + cp.sum_squares(cp.multiply(own, x[t]))))
        value -= spread @ cp.abs(trade) + cp.sum(cp.multiply(impact / v**.5, cp.power(cp.abs(trade), 1.5)))
        rules += [cp.sum(x[t]) == 1, x[t] <= .2]
        last = x[t]
    problem = cp.Problem(cp.Maximize(value), rules)
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == "optimal", problem.status
    return x.value


if __name__ == "__main__":
    many, one = plan(VOLUME, [.02] * 9 + [2]), plan([10], [2])  # the holdings stay after the last period
    trades = np.diff(np.vstack([now, many]), axis=0).T
    out = dict(now=now.round(4).tolist(), after=one[0].round(4).tolist(), trades=trades.round(5).tolist())
    Path("data/portfolio_plan.json").write_text(json.dumps(out) + "\n")
