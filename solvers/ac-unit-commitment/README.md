# Security-Constrained AC Unit Commitment Solver

This is a CPU solver for security-constrained AC unit commitment, the problem of deciding which power plants should run over the next hours or days,
and how much each one should produce, so that the grid still works if any single line on a list is lost. In every period, the plan has to satisfy the
nonlinear equations of alternating current. Together with the on/off decisions, this makes it a nonconvex mixed-integer nonlinear program (MINLP).

The problem comes from Challenge 3 of the [Grid Optimization (GO) Competition](https://data.openei.org/submissions/5997) of the US agency ARPA-E
([problem description](https://arxiv.org/abs/2411.12033)). In **570 of the 590 scenarios** of the final event, the solver finds a **better plan than
any team** of the competition did.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/go3.html) has the full comparison. Its sister solvers for power grids:
[AC optimal power flow](../acopf),
[security-constrained optimal power flow](../scopf) and
[the same with flexible demand](../flexible-scopf). For unit commitment with a linear model of the grid,
which can be solved with a proof of optimality, see [unit commitment](../unit-commitment).

## Method

The solver is a decomposition method, written in C++20. It splits the problem into one small scheduling problem per plant and one optimal power flow
per period, and prices for energy and reserves connect the two. A dynamic program solves the scheduling problems, and an interior-point method, the
same as in our solver for AC optimal power flow, solves the periods:

1. **Get prices.** Solve every period as if plants could be partly on.
2. **Schedule each plant.** Find the best on/off schedule of every plant and flexible customer at these prices, with ramping and minimum up and down
   times.
3. **Make a complete plan.** Solve the full equations for every period with this schedule.
4. **Improve in rounds.** Find the outages that overload a line, add them as limits, update the schedules and solve again. Changes that lower the
   objective are taken back.

When the rounds stop helping, the solver tries pairs of changes, switches lines off and starts again from other prices. The best plan so far is
written to disk whenever it improves, so the solver can be stopped at any time. Over all scenarios, the first complete plan takes 35 seconds in the
median, and the objective is within 0.01% of its final value after 66 seconds.

The plans are good, but not proven to be the best.

## Getting started

The solver needs Linux, an x86-64 CPU with AVX2 and FMA, and GCC 13 or newer. It does not use any other solver.

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/ac-unit-commitment
make
```

Download some small scenarios of the competition (0.6 MB), solve one with 73 buses and 18 periods, and compute the exact objective of the solution:

```bash
wget https://data.openei.org/files/5997/C3S0.1_20230804.zip
unzip C3S0.1_20230804.zip
build/acuc S0.1/D1/C3S0N00073D1/scenario_002.json solution.json --threads=4
build/acuc-check S0.1/D1/C3S0N00073D1/scenario_002.json solution.json
```

The objective should be about 8.661e+06, and the solver needs a few seconds.

## Usage

```bash
build/acuc problem.json solution.json [options]
```

The input and the solution are JSON files in the format of the competition.

| Option | Description | Default |
|:---|:---|:---|
| `--time=s` | time limit in seconds; the solver stops earlier if it finds no more improvements | 600 |
| `--threads=n` | number of threads | all cores |
| `--rounds=n` | largest number of rounds | 1000 |
| `--gap=x` | relative accuracy of the optimal power flow of each period | 1e-6 |
| `--verbose=n` | 0: result only, 1: one line per step, 2: details | 1 |

The largest grid of the competition, with 23,643 buses, needs up to 46 GB of memory. The solver is fastest if its threads run on cores that share a
cache, for example with `OMP_PLACES=cores OMP_PROC_BIND=close`.

## Benchmark

**Instances.** All 591 public scenarios of the final event: 9 grids with 73 to 23,643 buses, each planned 8 hours (D1, 18 periods), 48 hours (D2, 48
periods) or 7 days ahead (D3, 42 periods). The final did not use one of them, so 590 can be compared.

**Setup.** Each run used 1 to 16 cores of an Intel Xeon E5-2690 v4 or AMD EPYC 7352. We chose the number of cores and the time limit for each group of
scenarios, always within the limits of the competition (10 minutes for D1, 2 hours for D2, 4 hours for D3). The official evaluator checked all
plans, and we compare each objective with the best that any team reached for the same scenario.

We compare only the plans, not the solve times, because the teams ran on other computers. The scenarios were public when we built our solver, and we
developed it on some of them. Each scenario ran once, except the 39 with 2,000 buses, which ran a second time with longer time limits. The results
are those of the second runs, whether better or worse.

**Quality of the plans.** The evaluator accepted all 591 plans. The plan is better than that of any team in 570 of 590 scenarios, typically by 0.030%.
In the other 20, it is at most 0.078% behind. The table shows in how many scenarios our plan is better, and the median gain over the best team:

| Buses | Outages | 8 hours ahead | 48 hours ahead | 7 days ahead |
|---:|---:|---:|---:|---:|
| 73 | 2 | 24 of 24, +0.114% | 40 of 40, +0.065% | 24 of 24, +0.029% |
| 617 | 562 | 37 of 38, +0.008% | 24 of 24, +0.008% | 24 of 24, +0.009% |
| 1,576 | 147 | 24 of 24, +0.071% | no scenarios | 24 of 24, +0.083% |
| 2,000 | 2,756 | 18 of 18, +0.010% | 7 of 18, -0.002% | 1 of 3, -0.0002% |
| 4,224 | 2,313 | 24 of 24, +0.019% | 24 of 24, +0.031% | 24 of 24, +0.030% |
| 6,049 | 3,902 | 32 of 36, +0.026% | 18 of 18, +0.026% | 24 of 24, +0.029% |
| 6,717 | 2,670 | 36 of 36, +0.305% | 16 of 18, +0.027% | 3 of 3, +0.027% |
| 8,316 | 6,289 | 48 of 48, +0.033% | 24 of 24, +0.034% | 44 of 44, +0.046% |
| 23,643 | 26,870 | 2 of 2, +3.780% | 2 of 2, +1.415% | 2 of 2, +0.609% |

The objective, costs, time, number of cores and time limit of every scenario are in [results/results.csv](results/results.csv).

**Checking a solution.** `build/acuc-check` computes the exact objective of any solution file. The
[official evaluator](https://github.com/GOCompetition/C3DataUtilities) gives the same values to at least ten digits.

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
