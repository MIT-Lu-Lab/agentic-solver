# Portfolio Optimization Solver

This is a CPU solver for portfolio optimization, the problem of deciding how much of each stock to hold by weighing expected returns against
risk and trading costs. It solves two models: a single-period model for building a portfolio, and a multi-period model for spreading the trades
over several periods. Both are convex conic programs.

On 21 instances with about 4,000 U.S. stocks each, the solver is on average **2,729 times faster than MOSEK** on the multi-period model with
ten periods and **1,367 times faster** on the single-period model, on the same CPU. Every solution comes with a proof of how close it is to
the optimum.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/portfolio.html) has the full comparison.

## Model

The solver chooses the holdings $w_t$ at the end of each period $t = 1, \dots, T$, starting from the current holdings $w_0$:

```math
\begin{aligned}
\max_{w} \quad & \sum_{t=1}^{T} \Big[ \alpha^\top w_t - \kappa\, w_t^\top (X \Sigma X^\top + D)\, w_t
- \sum_i \big( s_{it} |w_{it} - w_{i,t-1}| + c_{it} |w_{it} - w_{i,t-1}|^{b} \big) \Big] \\
\text{s.t.} \quad & \lVert w_t \rVert_1 \le g, \qquad l \le \begin{bmatrix} \mathbf{1} & X \end{bmatrix}^\top w_t \le u .
\end{aligned}
```

The objective is the expected return, minus a risk penalty from a factor model, the bid–ask spread and the market impact. The constraints limit
the gross exposure, the net exposure and the exposure to each factor. The final holdings $w_T$ can be fixed, for example to sell everything by
the end of the day.

## Method

The solver uses a primal-dual interior-point method for the multi-period model and Newton's method on the dual problem for the single-period
model. It is written in C++17. Both methods build on the same observation: stocks do not interact with each other directly. They are linked
only by the 6 risk factors, the budget and the limit on gross exposure, which makes 8 numbers per period, whether there are 100 stocks or
4,000.

- **Multi-period.** In each step, the interior-point method has to solve a large system of linear equations for all stocks and periods. The
  solver first eliminates each stock on its own, which is cheap because its periods form a chain, and processes thousands of stocks in parallel.
  What remains is a small dense system with 8 unknowns per period, or 80 for ten periods.
- **Single period.** Here the solver searches over the 8 shared numbers directly. Once they are known, the best trade of each stock follows from a
  formula. Near the solution, only about 15 of the 4,000 stocks need this formula, because all others are either kept as they are or sold
  completely.

At the end, the solver computes a bound that no portfolio can beat, and it stops only when the solution is close enough to this bound.
[docs/algorithm.md](docs/algorithm.md) describes both methods in detail.

## Getting started

The solver needs Linux, an x86-64 CPU, CMake and a C++17 compiler. It has no other dependencies.

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/portfolio
cmake -S . -B build && cmake --build build -j
ctest --test-dir build
```

The Julia scripts create a made-up instance with 4,000 stocks and solve both models, the multi-period one with ten periods:

```bash
julia --project=@portfolio -e 'using Pkg; Pkg.add(["ArgParse", "CSV", "DataFrames", "Parquet"])'
julia --project=@portfolio data/synthetic.jl
julia --project=@portfolio julia/run_aps.jl --dates synthetic --csv_result_path results/single/results.csv
julia --project=@portfolio julia/run_aps.jl --dates synthetic --T 10 --csv_result_path results/multi/results.csv
```

## Usage

The solver is a library with a C interface, documented in [include/aps.h](include/aps.h). `julia/run_aps.jl` calls it for instances stored as
Parquet files, in the format described in [data/README.md](data/README.md):

| Option | Description | Default |
|:---|:---|:---|
| `--dates` | names of the instances | all 21 dates of the benchmark |
| `--T` | number of periods | single-period model |
| `--lambda_risk`, `--lambda_bo`, `--lambda_impact` | weights of risk, spread and market impact | 1e-7, 1, 1 |
| `--b` | exponent of the market impact, above 1 and at most 2 | 1.5 |
| `--tol` | relative tolerance of the gap | 1e-8 |
| `--threads` | number of threads | chosen from the size |
| `--csv_result_path` | file for the results | |

**Warm start.** In a sequence of similar single-period problems, each solve can start from the previous one, with `aps_solve_warm` in C or in
Julia:

```julia
dual = zeros(8)                  # zeros mean a cold start
for p in problems
    W, info = solve(p; dual)     # reads and updates dual
end
```

## Benchmark

**Instances.** The U.S. stock market on 21 dates: the first trading day of each month from January 2022 through August 2023, plus August 31, 2023.
Each date is one instance with 3,700 to 4,300 stocks.

**Data.** Stock prices, bid–ask spreads and trading volumes come from the Center for Research in Security Prices (CRSP) and the implied
volatilities from OptionMetrics, both through Wharton Research Data Services (WRDS). The factor returns for the risk model come from the
Fama–French dataset, and the return forecasts are simulated. CRSP and OptionMetrics require a subscription, so we cannot share their data. Readers
with a subscription can get them from WRDS.

**Setup.** All solvers ran on one AMD EPYC 9474F. Our solver used 16 threads for the multi-period model and 1 thread for the single-period
model, the others the number of threads that suits them best. All of them got a rescaled model, which they solve more reliably than the
original one. An instance counts as solved if its objective is within 1e-6 of a proven bound.

**Speed.** Geometric means over the 21 instances. The multi-period model has ten periods.

| Solver | Multi-period | Our speedup | Solved | Single period | Our speedup | Solved |
|:---|---:|---:|---:|---:|---:|---:|
| **Our solver** | **4.1 ms** | | **21** | **425 µs** | | **21** |
| Clarabel | 10.1 s | 2,455× | 21 | 0.65 s | 1,540× | 21 |
| MOSEK | 11.2 s | 2,729× | 21 | 0.58 s | 1,367× | 21 |
| Gurobi | 13.6 s | 3,312× | 21 | 1.11 s | 2,603× | 21 |
| SCS | 29.4 s | 7,166× | 17 | 1.05 s | 2,480× | 21 |

**Accuracy.** The largest gap between a solution and the proven bound is 8.6e-9 for the multi-period model. No constraint is violated for the
multi-period model, and by at most 1.8e-9 for the single-period model.

**Warm start.** Mean time per solve in a sequence of single-period problems, on one thread:

| What changes | From scratch | Warm start | Speedup |
|:---|---:|---:|---:|
| Risk aversion, 41 values | 470 µs | 270 µs | 1.7× |
| Trading costs, 21 values | 418 µs | 193 µs | 2.2× |
| Forecasts, 21 steps | 449 µs | 209 µs | 2.1× |
| Forecasts and current holdings, 21 steps | 803 µs | 433 µs | 1.9× |

The runs of our solver and of MOSEK are in [results](results). With the data and a MOSEK license, `bench/run.sh` repeats them,
after adding these packages:

```bash
julia --project=@portfolio -e 'using Pkg; Pkg.add(["Clarabel", "Ipopt", "JuMP", "Mosek", "MosekTools", "NamedArrays", "SCS"])'
```

The comparison with the other solvers is in [bench/other_solvers](bench/other_solvers).

`bench/compare.jl` recomputes the objective and the constraint violation of both solutions from the data. Here for the made-up instance, with four
threads for MOSEK (needs the Julia packages JuMP and MosekTools):

```bash
julia --project=@portfolio bench/mosek_rescaled.jl results/multi/mosek.csv 4 --soc --T 10 synthetic
julia --project=@portfolio bench/compare.jl results/multi/mosek.csv results/multi/results.csv --T 10
```

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
