# Unit Commitment Solver

This is a CPU solver for unit commitment, the problem of deciding which power plants should run in each hour of the coming days, and how much each
one should produce, to meet demand at the lowest cost. Because a plant is either on or off, it is a mixed-integer linear program (MILP).

On 199 public instances with up to 4,092 plants, the solver is on average **73 times faster than Gurobi** on the same CPU. Every plan comes with a
proof that its cost is within 0.01% of the best possible.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/uc.html) has the full comparison. For unit commitment with the full equations of
alternating current, see
[security-constrained AC unit commitment](../ac-unit-commitment).

## Method

The solver is a branch-and-bound method based on Dantzig–Wolfe decomposition, written in C++20. It uses that plants do not interact with each other
directly. They are linked only by the totals for each hour: together, they have to cover the demand and the reserve. Once there is a price for both,
every plant can find its own best schedule without knowing about the others. The solver therefore works in four steps:

1. **Set prices** for power and reserve in each hour.
2. **Plan each plant on its own.** A dynamic program finds its best schedule exactly, including start-up costs, minimum up and down times and
   ramping limits. All plants are planned in parallel.
3. **Adjust the prices** until the plants together cover the demand and the reserve. A simplex method made for problems with few linking constraints
   does this, and the result is also a lower bound on the cost.
4. **Close the gap.** The bound is usually within 0.1% of the best cost. Cutting planes, a local search and a parallel tree search take care of the
   rest.

If the instance has a power network, limits on the lines, also after the loss of any single line on a given list, are added when a plan violates
them.

The advantage grows with the number of plants, because each single plant then matters less for the total. [docs/algorithm.md](docs/algorithm.md)
describes the method in detail.

## Getting started

The solver needs Linux, an x86-64 CPU, CMake 3.20, a C++20 compiler with OpenMP and zlib. It does not use any other optimization solver.

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/unit-commitment
cmake -S . -B build && cmake --build build -j
```

Download an instance with 935 plants and 48 hours, and solve it:

```bash
bench/download.sh pglib-uc/ferc/2015-03-01_hw
build/ucsolve -o solution.json data/pglib-uc/ferc/2015-03-01_hw.json.gz
```

The solver prints its progress and a final line with the cost, the lower bound and the gap. The cost should be about 6.849e+07.

## Usage

```bash
build/ucsolve [options] instance.json.gz
```

The input is an instance in the JSON format of [UnitCommitment.jl](https://github.com/ANL-CEEESA/UnitCommitment.jl), and the solver solves the
model that this package builds by default.

| Option | Description | Default |
|:---|:---|:---|
| `-t N` | number of threads | 8 |
| `-g GAP` | relative gap at which the solver stops | 1e-4 |
| `-l S` | time limit in seconds | 3600 |
| `-o FILE` | write the solution in the format of UnitCommitment.jl | |
| `-q` | print only the final line | |
| `--no-pin` | do not bind threads to cores, for several runs on one machine | |

The exit code is 0 if a solution was found, 1 if not, 2 for wrong options and 3 if the instance is infeasible. If the time limit ends a run, the
final line still has a valid bound and the gap reached.

**Not supported.** Storage, price-sensitive demand, profiled units, interfaces, several scenarios, more than one kind of reserve, flexiramp,
reserve shortfall at a penalty, and outages other than the loss of one line. The solver stops with an error if an instance has one of these.

## Benchmark

**Instances.** 199 instances from the collection of UnitCommitment.jl, with 5 to 4,092 plants and 24 to 168 hours. The 52 instances with a power
network also have to survive the loss of any single line on a list of up to 13,932.

**Setup.** Both solvers ran with 8 threads on an AMD EPYC 9474F and had one hour per instance. An instance is solved when the gap is at most
0.01%. We used Gurobi 13.0.2 through UnitCommitment.jl with its default method. The times leave out reading the file and, for Gurobi, building the
model. Ours are medians of three runs.

**Speed.** Geometric means. An instance that was not solved counts as one hour.

| Instances | Number | Plants | Our solver | Gurobi | Speedup | Solved, our solver | Solved, Gurobi |
|:---|---:|---:|---:|---:|---:|---:|---:|
| FERC | 24 | 935 to 979 | 0.37 s | 121 s | 327× | 23 | 24 |
| California | 20 | 610 to 611 | 0.20 s | 23.5 s | 119× | 20 | 20 |
| Tejada-Arango | 49 | 36 to 1,888 | 14.8 ms | 6.09 s | 411× | 49 | 49 |
| RTS-GMLC | 12 | 154 | 0.72 s | 16 s | 22× | 12 | 12 |
| Power networks | 52 | 5 to 4,092 | 1.74 s | 43.7 s | 25× | 46 | 46 |
| OR-Library | 42 | 10 to 200 | 0.75 s | 13.2 s | 18× | 42 | 42 |
| **All** | **199** | **5 to 4,092** | **0.28 s** | **20.9 s** | **73×** | **192** | **193** |

Gurobi was faster on 9 of the 199 instances. Most of these have fewer than 25 plants, cover a whole week with fewer than 60 plants, or have a large
network with congested lines. The solver does not take the same path every time: the slowest of three runs took 1.5 times as long as the fastest on
average, and 23 times in the worst case.

**Accuracy.** All 199 plans pass the checker of UnitCommitment.jl. The largest violation of any limit is 1.7e-9, and our costs and bounds never
contradict those of Gurobi.

The time and gap of every instance are in [results/results.csv](results/results.csv). To repeat the benchmark:

```bash
bench/download.sh                              # all instances
bench/run.sh results/runs/1.txt 3600           # our solver, one instance after the other

mkdir -p results/gurobi_9474F                  # Gurobi, needs Julia and a license
julia --project=bench/julia -e 'using Pkg; Pkg.instantiate()'
julia -t 8 --project=bench/julia bench/julia/baseline.jl results/gurobi_9474F/all.jsonl 8 3600 \
    $(grep -hv '^#' bench/lists/{orlib,tejada19,rts_gmlc,ferc,ca,matpower}.txt)

python3 bench/compare.py results/runs/1.txt    # speedups
```

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
