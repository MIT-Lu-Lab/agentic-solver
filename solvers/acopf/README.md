# AC Optimal Power Flow Solver

This is a CPU solver for AC optimal power flow (ACOPF), the problem of deciding how much electricity each generator should produce to meet
demand at the lowest cost while keeping voltages and power flows within limits. Because power flows follow the
nonlinear equations of alternating current, it is a nonconvex nonlinear program (NLP).

On the 198 instances of PGLib-OPF, which have up to 78,484 buses, the solver is on average **47 times faster than MadNLP** on the same CPU model.
MadNLP is the fastest of the other solvers we tested.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/acopf.html) has the full comparison. Its sister solvers for power grids:
[security-constrained optimal power flow](../scopf),
[the same with flexible demand](../flexible-scopf) and
[security-constrained AC unit commitment](../ac-unit-commitment).

## Method

The solver is a primal-dual interior-point method, written in C++20 specifically for ACOPF. Starting from a rough guess, it improves all voltages
and generator outputs together, one step at a time. To find each step, it has to solve a large system of linear equations, and this is where most
of the time goes. For a power grid, however, this system has a lot of structure, which the solver uses in three ways:

- **A smaller system.** Each line touches only the two buses at its ends, and each generator only its own bus. The solver can therefore eliminate
  all lines and generators exactly, which leaves just four unknowns per bus: the angle and magnitude of the voltage, and the prices of real and
  reactive power.
- **A matrix shaped like the grid.** These four unknowns stay together as one dense 4x4 block, so the matrix has the same sparsity pattern as the
  grid itself. The order of the factorization is computed only once.
- **Less data to move.** On large networks, the factors are stored in single precision, which halves their size. An iterative method then brings
  the result back to double precision.

Once the matrix is factorized, it costs little to correct a step, so the solver does this a few times before it takes the step. On average, it
needs 28 iterations, compared with 57 for MadNLP.

Because the problem is nonconvex, the solver finds a local optimum and does not prove that no better solution exists.

## Getting started

The solver needs Linux, an x86-64 CPU with AVX2 and FMA, and GCC 13 or newer. It does not use any other solver.

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/acopf
make
```

Solve a network with 118 buses and check the solution against the case file:

```bash
wget https://raw.githubusercontent.com/power-grid-lib/pglib-opf/v23.07/pglib_opf_case118_ieee.m
build/acopf --sol=solution.txt pglib_opf_case118_ieee.m
python3 tools/verify.py pglib_opf_case118_ieee.m solution.txt
```

The objective should be 9.7214e+04.

## Usage

```bash
build/acopf [options] case.m [case2.m ...]
```

The input is one or more MATPOWER case files with quadratic generation costs. The solver prints one line per case, with
status 0 if the case was solved.

| Option | Description | Default |
|:---|:---|:---|
| `--threads=n` | number of threads | 4 |
| `--tol=x` | tolerance of the primal and dual residuals and of complementarity | 1e-6 |
| `--gaptol=x` | tolerance of the gap relative to the objective | 1e-5 |
| `--max_iter=n` | iteration limit | 300 |
| `--sol=file` | write the solution | |
| `--save=file`, `--start=file` | save the state of a solve, start from a saved state | |
| `--verbose=n` | 1: summary, 2: iterations | 0 |

**Warm start.** After a change of loads, limits, lines or generators, the solver can start from an earlier solve of the same network:

```bash
build/acopf --save=base.state base.m
build/acopf --start=base.state changed.m
```

`tools/perturb.py` creates such a changed case at random. Here every load moves by up to 1%, and the last number is the random seed:

```bash
python3 tools/perturb.py base.m changed.m 1 --load 0.01
```

## Benchmark

**Instances.** All 198 instances of [PGLib-OPF](https://github.com/power-grid-lib/pglib-opf) v23.07: 66 networks from 3 to 78,484 buses, each under
three operating conditions (typical, heavily loaded, small angle differences).

**Setup.** All solvers ran on an AMD EPYC 9654, with a time limit of ten minutes. Our solver used 8 threads, the others the number of threads that
is fastest for them, up to 8. Times are medians of at least three runs, without reading the case file.

**Speed.** Geometric means over all instances. An instance that was not solved counts as ten minutes.

| Solver | Time, 1e-6 | Our speedup | Solved | Time, 1e-8 | Our speedup | Solved |
|:---|---:|---:|---:|---:|---:|---:|
| **Our solver** | **13.9 ms** | | **198** | **15.1 ms** | | **198** |
| MadNLP (MA27) | 0.66 s | 47× | 198 | 0.70 s | 47× | 198 |
| Ipopt (MA27) | 0.73 s | 52× | 198 | 0.75 s | 49× | 198 |
| MadNLP (MUMPS) | 1.19 s | 86× | 198 | 1.39 s | 92× | 198 |
| Gurobi 14 | 1.39 s | 100× | 193 | 1.52 s | 101× | 193 |
| Ipopt (MUMPS) | 1.84 s | 133× | 195 | 1.99 s | 132× | 192 |

The speedup over MadNLP (MA27) grows with the size of the network:

| Buses | Instances | Our solver | MadNLP (MA27) | Speedup |
|:---|---:|---:|---:|---:|
| Under 100 | 33 | 1.15 ms | 4.65 ms | 4.0× |
| 100 to 1,000 | 30 | 2.95 ms | 73.9 ms | 25× |
| 1,000 to 3,000 | 48 | 12.9 ms | 1.13 s | 87× |
| 3,000 to 10,000 | 63 | 36.4 ms | 4.15 s | 114× |
| Over 10,000 | 24 | 270 ms | 25 s | 92× |

**Accuracy.** `tools/verify.py`, which shares no code with the solver, checked every solution against the case file.

| | Tolerance 1e-6 | Tolerance 1e-8 |
|:---|---:|---:|
| Largest violation of any constraint | 4.7e-7 | 2.9e-9 |
| Largest difference from the published cost | 0.0047% | 0.0047% |
| Longest solve time | 2.24 s | 2.29 s |

**Warm start.** On the networks with more than 10,000 buses, with every load moved at random by up to 1%, a warm start is 3.1 times faster on
average than starting from scratch.

The cost, time and accuracy of every instance are in [results/results.csv](results/results.csv).

**Repeat the comparison.** `bench/run.sh` runs our solver or one of the others with the settings above and adds a line per instance to a CSV file.
It needs Julia 1.12 for MadNLP and Ipopt, and a license for Gurobi. Here with two instances:

```bash
git clone --depth 1 --branch v23.07 https://github.com/power-grid-lib/pglib-opf.git
cases="pglib-opf/pglib_opf_case118_ieee.m pglib-opf/api/pglib_opf_case1354_pegase__api.m"   # all: pglib-opf/*.m pglib-opf/{api,sad}/*.m

julia --project=bench -e 'using Pkg; Pkg.instantiate()'
pip install gurobipy==14.0.0 numpy scipy
for solver in acopf madnlp-mumps ipopt-mumps gurobi-14; do bench/run.sh $solver runs.csv $cases; done
python3 bench/compare.py runs.csv pglib-opf        # speedups, and a check of all solutions
```

`TOL=1e-8 bench/run.sh ...` sets the tolerance. MA27 is part of the [HSL library](https://licences.stfc.ac.uk/products/Software/HSL/LibHSL), which
has its own license and is not included here. Once you have its Julia package HSL_jll, the solvers `madnlp-ma27` and `ipopt-ma27` work, too:

```bash
julia --project=bench -e 'using Pkg; Pkg.develop(path="HSL_jll.jl"); Pkg.add("HSL")'
```

MadNLP checks the KKT residuals only on the scaled problem, so `compare.py` may find violations above the tolerance in its solutions.

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
