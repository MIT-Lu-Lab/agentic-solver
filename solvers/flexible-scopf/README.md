# Security-Constrained Optimal Power Flow Solver with Flexible Demand

This is a CPU solver for security-constrained optimal power flow with flexible demand. A power grid has to keep working if any single line or
generator on a list is lost, and in this version of the problem, customers can help by using less power for a price. The solver decides how much
every generator produces and every customer uses, which generators and lines are in service, and how the grid responds to each outage. Because power
flows follow the nonlinear equations of alternating current, this is a nonconvex mixed-integer nonlinear program (MINLP).

The problem comes from Challenge 2 of the [Grid Optimization (GO) Competition](https://data.openei.org/submissions/6197) of the US agency ARPA-E. In
**79 of the 84 public scenarios** of the final event, the solver finds a **better plan than any team** of the competition did.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/go2.html) has the full comparison. Its sister solvers for power grids:
[AC optimal power flow](../acopf),
[security-constrained optimal power flow](../scopf) and
[security-constrained AC unit commitment](../ac-unit-commitment).

## Method

The solver is a primal-dual interior-point method combined with a parallel search over the on/off decisions, written in C++20. The interior-point
method solves the full equations of the grid with all on/off decisions fixed. Its solution also gives prices, which show what a generator or a line
would earn or cost if it were switched, so the search only has to try the promising changes:

1. **First plan.** Solve the equations for normal operation, with the generators that run now.
2. **Start and stop generators.** Try the changes that look best at the current prices, one per processor core, and keep the best plan.
3. **Look ahead.** Continue the search for two states together: normal operation and the grid after an average outage. The plan then keeps the room
   that generators and customers need to respond.
4. **Switch lines.** Sometimes a grid works better without a line, because power then takes another path. Lines therefore join the same search. The
   grid always stays connected.
5. **Choose steps.** Some equipment, such as transformers, has only fixed settings. The solver rounds to them in several ways, keeps the best and
   uses the remaining time to improve single settings.
6. **Solve every outage** on its own core. Starting from the average outage, this typically takes 10 to 20 iterations.

The plans are good, but not proven to be the best.

## Getting started

The solver needs Linux, an x86-64 CPU with AVX2 and FMA, and GCC 13 or newer. It does not use any other solver.

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/flexible-scopf
make
```

Download ten small scenarios of the competition (0.7 MB) and solve the first one, a grid with 617 buses and 814 outages:

```bash
wget https://data.openei.org/files/6197/Challenge_2_Sandbox_Data_C2S6N00617_Scenarios.zip
unzip Challenge_2_Sandbox_Data_C2S6N00617_Scenarios.zip
build/flex C2S6N00617/scenario_001 solution 3
```

The objective should be about 4.544e+05, and the solver needs about 25 seconds with 4 threads.

## Usage

```bash
build/flex scenario_directory solution_directory [division] [threads] [seconds for normal operation] [seconds for all outages]
```

A scenario consists of the files `case.raw`, `case.con` and `case.json`. The solver writes one file for normal operation and one per outage in the
format of the competition, or nothing if the solution directory is `-`.

| Argument | Description | Default |
|:---|:---|:---|
| `division` | rules of the competition; lines may be switched only in divisions 3 and 4 | 1 |
| `threads` | number of threads | all cores |
| `seconds for normal operation` | time limit for the plan | 270 |
| `seconds for all outages` | time limit for the responses to all outages together | 1800 |

The last line of the output has the objective in dollars, its two parts, the largest violation of a limit and the time.

The solver is fastest if its threads run on cores that share a cache, for example with `OMP_PLACES=cores OMP_PROC_BIND=close`.

## Benchmark

**Instances.** All 84 public scenarios of the final event: 16 grids with 617 to 31,777 buses and up to 6,693 outages.

**Setup.** The solver ran on all 48 cores of an AMD EPYC 9474F and followed the rules of Division 3: at most five minutes for normal operation, and
lines may be switched. The official evaluator computed all objectives, and we compare each one with the best that any team reached for the same
scenario in any of the four divisions.

We compare only the plans, not the solve times, because the teams ran on other computers. There were two versions of the solver, and each ran once on
every scenario. The first one was finished before we downloaded the scenarios, and could not switch lines. The second one, in this folder, was
developed on the same earlier data, but we knew the results of the first one by then. One scenario, 02020/260, was also in the earlier data.

**Quality of the plans.** The evaluator accepted all 84 solutions. The plan is better than that of any team in 79 scenarios (first version: 71),
typically by 0.059% and by up to 2.985%. In the other 5, it is at most 0.283% behind. These are all on the grid with 12,209 buses: the competition
accepted small violations of the limits, which some teams used for every generator and customer, while our plans keep all limits exactly.

| Buses | Outages | Better than any team | Median gain | Median time |
|---:|---:|---:|---:|---:|
| 617 | 103 to 107 | 5 of 5 | +0.145% | 2.5 s |
| 2,020 | 292 to 300 | 5 of 5 | +0.003% | 42.4 s |
| 2,312 | 491 to 509 | 5 of 5 | +0.079% | 168 s |
| 3,288 | 2,225 to 2,326 | 5 of 5 | +0.011% | 170 s |
| 3,970 | 1,250 | 2 of 2 | +0.113% | 173 s |
| 4,224 | 455 | 7 of 7 | +0.038% | 169 s |
| 4,601 | 3,538 to 3,542 | 3 of 3 | +0.025% | 180 s |
| 6,049 | 160 to 333 | 5 of 5 | +0.012% | 170 s |
| 6,889 | 390 | 7 of 7 | +0.121% | 195 s |
| 8,316 | 603 to 607 | 7 of 7 | +0.100% | 184 s |
| 8,718 | 2,501 | 5 of 5 | +0.219% | 246 s |
| 10,480 | 4,281 to 4,283 | 5 of 5 | +0.480% | 378 s |
| 12,209 | 1,708 to 2,632 | 0 of 5 | -0.211% | 192 s |
| 16,789 | 238 | 8 of 8 | +0.035% | 199 s |
| 19,402 | 6,579 to 6,693 | 5 of 5 | +0.225% | 629 s |
| 31,777 | 2,000 | 5 of 5 | +0.016% | 293 s |

The time covers normal operation and all outages. The value, costs and time of every scenario are in [results/results.csv](results/results.csv).

**Checking a solution.** `tools/evaluate.py` runs the [official evaluator](https://github.com/GOCompetition/C2DataUtilities), which has to be
downloaded separately and needs NumPy and pandas. The last two arguments are the number of processes and the division:

```bash
git clone https://github.com/GOCompetition/C2DataUtilities.git
python3 tools/evaluate.py C2DataUtilities C2S6N00617/scenario_001 solution 4 3
```

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
