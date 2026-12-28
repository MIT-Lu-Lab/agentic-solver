# Security-Constrained Optimal Power Flow Solver

This is a CPU solver for security-constrained optimal power flow (SCOPF), the problem of finding the cheapest plan for a power grid that still works
if any single line or generator on a list is lost. Because power flows follow the nonlinear equations of alternating current, it is a nonconvex
nonlinear program (NLP), and because every possible outage adds its own copy of the grid, it is a very large one.

The problem comes from Challenge 1 of the [Grid Optimization (GO) Competition](https://data.openei.org/submissions/6153) of the US agency ARPA-E. In
**338 of the 340 scenarios** of the final event, the solver finds a **cheaper plan than any team** of the competition did.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/go1.html) has the full comparison. Its sister solvers for power grids:
[AC optimal power flow](../acopf),
[security-constrained optimal power flow with flexible demand](../flexible-scopf) and
[security-constrained AC unit commitment](../ac-unit-commitment).

## Method

The solver is a primal-dual interior-point method that plans around the few outages that do harm, written in C++20. Including all outages in the plan
at once would be far too expensive: the largest scenario has 21,960 of them on a grid with 30,000 buses. Most outages do no harm, however, so the
solver starts without them and adds only what is needed:

1. **Plan.** The interior-point method finds a low-cost plan for normal operation. It uses the same linear algebra as our solver for AC optimal
   power flow.
2. **Check every outage.** For each one, the solver calculates how the power flows change. An outage affects only a small part of the grid, so the
   solver starts from the factorization of the plan and updates only the part that changes.
3. **Handle the hard outages.** Where a limit is still exceeded, the solver looks for the response with the lowest penalty that the rules allow.
4. **Improve the plan.** The outages that cause trouble become extra limits and prices in the plan, which is then solved again.

The solver repeats steps 2 to 4 until another round is not worth its time. At the end, it checks every outage once more, so that the reported cost
covers all of them. Most of the time, 73% over all scenarios, goes into the hard outages.

Because the problem is nonconvex, the plans are good, but not proven to be the cheapest.

## Getting started

The solver needs Linux, an x86-64 CPU with AVX2 and FMA, and GCC 13 or newer. It does not use any other solver.

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/scopf
make
```

Download a set of small scenarios of the competition (10 MB) and solve one with 793 buses and 86 outages:

```bash
wget https://data.openei.org/files/6153/Challenge_1_Original_Dataset_2_Scenarios.zip
unzip Challenge_1_Original_Dataset_2_Scenarios.zip
build/scopf Original_Dataset_Real-Time_Edition_2/Network_03R-020/scenario_15 --out=solution
```

The solver prints one line with the total cost, which should be about 1.6909e+04.

## Usage

```bash
build/scopf scenario_directory [options]
```

A scenario of the competition consists of the files `case.raw`, `case.rop`, `case.con` and `case.inl`. Files that several scenarios share may be one
level up.

| Option | Description | Default |
|:---|:---|:---|
| `--threads=n` | number of threads | all cores |
| `--time=s` | time limit in seconds; outages without any valid response are still solved after it | 240 |
| `--out=dir` | directory for the solution | not written |
| `--rounds=n` | largest number of rounds | 8 |
| `--verbose=n` | 1: one line per round, 2: more | 0 |

The solver is fastest if its threads run on cores that share a cache, for example with `OMP_PLACES=cores OMP_PROC_BIND=close`.

**Strict limits.** In the competition, some limits may be exceeded at a price. The solver can also keep every limit strictly, for a MATPOWER network
with a list of line outages:

```bash
build/scopf case.m:@lines.txt --out=solution      # one branch number per line; case.m:all takes every line
python3 tools/matcheck.py case.m solution
```

`tools/goc2mat.py` turns a scenario of the competition into such a network.

## Benchmark

**Instances.** All 340 scenarios of the final event for real-time operation: 18 grids with 500 to 30,000 buses and up to 21,960 outages.

**Setup.** We ran the solver once per scenario on 48 cores with a time limit of 240 seconds. The official evaluator of the competition computed all
costs, and we compare each one with the lowest cost that any team reached for the same scenario, within 10 or 45 minutes.

We compare only the plans, not the solve times, because the teams ran on other computers. The comparison has further limits: the final took place in
2019, and the scenarios and the teams' results were public when we built our solver.

**Quality of the plans.** The evaluator accepted all 340 plans. In 338 scenarios, our plan is cheaper than that of any team, typically by 0.095% and by
up to 3.216%. In the other 2, it is at most 0.001% more expensive.

| Buses | Outages | Cheaper than any team | Median saving | Median time |
|---:|---:|---:|---:|---:|
| 500 | 693 to 761 | 20 of 20 | 0.066% | 0.72 s |
| 793 | 85 to 100 | 18 of 20 | 0.001% | 80 ms |
| 2,000 | 2,421 to 2,535 | 20 of 20 | 0.012% | 1.54 s |
| 2,312 | 982 to 1,037 | 20 of 20 | 0.073% | 2.16 s |
| 2,742 | 2,151 to 2,163 | 20 of 20 | 0.180% | 2.62 s |
| 3,022 | 1,877 to 1,972 | 20 of 20 | 0.161% | 2.83 s |
| 3,970 | 2,491 to 2,501 | 16 of 16 | 0.041% | 2.30 s |
| 4,020 | 3,003 to 3,033 | 20 of 20 | 0.070% | 5.40 s |
| 4,601 | 2,528 | 4 of 4 | 0.061% | 5.11 s |
| 4,619 | 3,026 to 3,061 | 20 of 20 | 0.336% | 10.1 s |
| 4,837 | 3,429 to 3,435 | 20 of 20 | 0.202% | 7.86 s |
| 4,917 | 5,072 to 5,080 | 20 of 20 | 0.212% | 10.9 s |
| 8,718 | 5,001 to 5,303 | 20 of 20 | 0.095% | 16.5 s |
| 10,000 | 8,893 to 9,677 | 20 of 20 | 0.257% | 46.8 s |
| 10,480 | 8,553 to 8,566 | 20 of 20 | 0.095% | 36.8 s |
| 19,399 | 13,157 to 13,392 | 20 of 20 | 0.021% | 15.4 s |
| 24,464 | 3,699 to 3,703 | 20 of 20 | 0.113% | 207 s |
| 30,000 | 10,810 to 21,960 | 20 of 20 | 0.212% | 105 s |

The cost, penalties and time of every scenario are in [results/results.csv](results/results.csv).

**Checking a solution.** `tools/evaluate.py` runs the [official evaluator](https://github.com/GOCompetition/Evaluation), which has to be downloaded
separately and needs NumPy:

```bash
git clone https://github.com/GOCompetition/Evaluation.git
python3 tools/evaluate.py Evaluation scenario_directory solution
```

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
