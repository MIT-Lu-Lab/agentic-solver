# Model Predictive Control Solver

This is a CPU solver for model predictive control (MPC). A controller, for example of a landing rocket, measures the current state many times per
second, plans the next moves within the limits of the system, carries out the first move and then plans again. Each plan is a small convex
quadratic program (QP), or a second-order cone program if the direction of the thrust is limited.

On 9 simulated rocket landings, the solver is on average **49 times faster** than the fastest of the other solvers on each instance, and on all 53
test simulations **11 times faster**, always on one core of the same CPU. In a landing, one plan takes 2 µs on average.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/mpc.html) has the full comparison.

## Method

The solver is an active-set method, written as a header-only C++17 library. It uses that most of the previous plan is still right at the next
update. If the best plan reached the maximum thrust angle a moment ago, the next one probably does so again. The solver therefore predicts which
limits the new plan will reach and works from there:

1. **Predict** which limits matter, starting from the previous plan.
2. **Compute the plan** for these limits with one pass backward and one pass forward in time (a Riccati recursion).
3. **Check the prediction.** If it was wrong, adjust the set of limits and compute the plan again. This takes 1.9 rounds on average.

Each round is also cheap, because the solver examines the model once, when it is set up, and picks the variant that fits its structure:

- **Everything is connected.** The solver prepares both passes in advance, so that a new plan only takes a few matrix-vector products and a small
  system for the active limits.
- **Independent axes.** If each input moves only its own axis, the solver handles several axes at once with vector instructions.
- **Three axes linked by a cone.** In a rocket landing, the axes meet only in the thrust, which may tilt by a limited angle. The solver connects
  them only at the time steps where this limit is active.

If the set of active limits does not settle, the last two variants switch to an interior-point method.

## Getting started

The solver needs an x86-64 CPU and GCC. It is header-only and has no dependencies, so there is nothing to build:

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/mpc
```

The program [examples/cart.cpp](examples/cart.cpp) moves a cart to the origin:

```cpp
#include <cstdio>
#include "ampc/solver.hpp"

int main() {
  constexpr int NX = 2, NU = 1, N = 20;          // states, inputs, and states x_0, ..., x_{N-1} of the horizon
  const double dt = 0.05;
  ampc::Problem<NX, NU, N> p;                    // a cart that moves along a line
  p.A = {1, dt, 0, 1};                           // position and velocity, row by row
  p.B = {dt * dt / 2, dt};                       // the input is the acceleration
  p.Q = p.Qref = {10, 1};                        // weights of the tracking error
  p.R = p.Rref = {0.1};
  p.P = p.Pref = {100, 0, 0, 10};                // weights of the last state
  p.umin = {-2}, p.umax = {2};

  ampc::Solver<NX, NU, N> solver;
  solver.setup(p, ampc::Options{});              // once

  float x0[NX] = {1, 0}, xref[N * NX] = {}, uref[(N - 1) * NU] = {}, x[N * NX], u[(N - 1) * NU];
  for (int step = 0; step < 100; ++step) {       // the control loop: every solve starts from the previous plan
    ampc::Info info = solver.solve(x0, xref, uref, x, u);
    if (info.status != ampc::Status::kSolved) return 1;
    x0[0] += dt * x0[1] + dt * dt / 2 * u[0], x0[1] += dt * u[0];
  }
  std::printf("position %.4f, velocity %.4f\n", x0[0], x0[1]);
}
```

```bash
g++ -std=c++17 -O3 -march=native -I include examples/cart.cpp -o cart && ./cart
```

## Usage

`ampc/problem.hpp` documents the model: linear dynamics that stay the same over time, a quadratic tracking cost, limits on the inputs and,
optionally, on the states, and a cone for the thrust. The sizes are template parameters.

| Call | What it does |
|:---|:---|
| `setup(problem, options)` | examines the model and prepares everything that does not depend on the current state |
| `solve(x0, xref, uref, x, u)` | computes the plan `x`, `u` from the state `x0`, starting from the previous plan |
| `prepare(x0, xref, uref)` | optional: computes a first plan before the control loop starts, so that the first real update is fast, too |
| `reset()` | forgets the previous plan |

`options` has the tolerances of the constraints and of optimality (both 1e-3) and the limit on the number of rounds (100). `solve` returns the
status and the number of rounds. If no plan can satisfy all limits, the status is `kInfeasible`, and the plan is the one that violates them least.

**Limitations.**

- The model must stay the same from step to step, and the weights must be diagonal, except for the last state.
- The cone needs three independent axes and no limits on the states.
- For fully connected models, `setup` takes 0.05 to 10 ms, much longer than a solve, and the memory grows with the square of the horizon. Close to
  infeasibility, the solver may reach its limit on the number of rounds.

## Benchmark

**Instances.** 53 simulations of three kinds, based on the
[benchmark of the TinyMPC project](https://github.com/RoboticExplorationLab/mcu-solver-benchmarks): 24 with random systems that track a path, 20
safety filters that keep position and speed within limits, and 9 rocket landings. We developed the solver on the original simulations and
tested it on 53 new ones, with 10,979 steps in total.

**Setup.** All solvers ran on one core of an AMD EPYC 9474F and got the same sequence of problems. The times are averages over the steps of a
simulation, and then geometric means over the simulations. The limit on the thrust angle in the rocket landing is a cone, which DAQP, HPIPM, OSQP,
PIQP and qpOASES cannot handle. We ran ECOS, QOCO and SCS only for the rocket landing.

**Speed.** Average time for one plan:

| Solver | Random tracking | Our speedup | Safety filter | Our speedup |
|:---|---:|---:|---:|---:|
| **Our solver** | **0.239 µs** | | **1.46 µs** | |
| DAQP | 2.98 µs | 12× | 7.48 µs | 5.1× |
| qpOASES | 9.22 µs | 39× | 35.3 µs | 24× |
| HPIPM | 19.5 µs | 82× | 49.1 µs | 34× |
| TinyMPC | 57.6 µs | 241× | 532 µs | 364× |
| PIQP | 100 µs | 419× | 178 µs | 122× |
| OSQP | 120 µs | 502× | 209 µs | 143× |
| Clarabel | 274 µs | 1,149× | 320 µs | 219× |

| Solver | Rocket landing | Our speedup |
|:---|---:|---:|
| **Our solver** | **2.05 µs** | |
| QOCO | 107 µs | 52× |
| TinyMPC | 137 µs | 67× |
| Clarabel | 335 µs | 163× |
| SCS | 486 µs | 237× |
| ECOS | 2.61 ms | 1,271× |

The best alternative differs from instance to instance. Compared with the fastest one on each, our solver is 12 times faster on random tracking, 5.1
times on the safety filter and 49 times on the rocket landing.

**Accuracy.** A step counts as solved if the plan meets the tolerance and its cost is within 1% of the best one. Our solver solved every step of the
random tracking and the rocket landings, and all but 22 of the 2,650 steps of the safety filter that have a solution.

This folder has the runs of our solver and of TinyMPC: [results/steps.csv](results/steps.csv) with every step and
[results/benchmark.csv](results/benchmark.csv) with one row per simulation. [bench/README.md](bench/README.md) explains how they were
measured. To repeat them:

```bash
bench/fetch_benchmarks.sh                      # TinyMPC and its benchmark
cmake -S . -B build -DAMPC_BUILD_BENCH=ON -DAMPC_HELDOUT_SEED=20261224 && cmake --build build -j
ctest --test-dir build
python3 bench/run_benchmarks.py --jobs 4 --out build     # a few minutes, writes build/results/
```

This needs Python 3 with NumPy, SciPy and Clarabel.

The code, settings and results of the comparison with the other solvers are in [bench/other_solvers](bench/other_solvers).

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
