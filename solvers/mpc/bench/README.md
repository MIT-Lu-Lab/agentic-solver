# Benchmark against TinyMPC

The benchmark runs the experiments of the [TinyMPC project](https://github.com/RoboticExplorationLab/mcu-solver-benchmarks) on a desktop or server CPU,
with our solver (`ampc`) and with the unchanged sources of TinyMPC:

| Family | Sizes | Constraints | Tolerance |
|:---|:---|:---|:---|
| random tracking (`icra_*`), 24 | nx 4 to 32, nu 4 to 32, N 4 to 50 | input box | 1e-4 |
| safety filter (`sf_*`), 20 | nx 2 to 32, nu = nx/2, N 4 to 100 | input and state box | 1e-2 |
| rocket landing (`rocket_*`), 9 | nx 6, nu 3, N 2 to 256 | input box, thrust cone | 1e-2 |

## Run it

```bash
bench/fetch_benchmarks.sh                        # TinyMPC and its benchmark, at a fixed commit
cmake -S . -B build -DAMPC_BUILD_BENCH=ON -DAMPC_HELDOUT_SEED=20261224 && cmake --build build -j
python3 bench/run_benchmarks.py --jobs 4 --out build         # writes build/results/
python3 bench/run_benchmarks.py --summarize --out build      # prints the speedups

build/bin/bench_rocket_Nh_16 --reps 11           # one simulation
build/bin/bench_rocket_Nh_16 --reps 0 --dump r16 # its solutions
python3 bench/verify.py r16                      # checks them, needs numpy, scipy and clarabel
```

`AMPC_HELDOUT_SEED` adds a new simulation for each of the 53 original ones (`-new` in the tables, `heldout` in `results/steps.csv`). The random
problems get new dynamics, weights and references from the distribution of the original generator, the safety filter a new initial state, and the
rocket a new initial state and other noise. The seed was fixed before the first run, and the solver was not changed afterwards.

## Settings

- **Sequence.** TinyMPC controls the system, and the problems it meets are recorded. Both solvers then solve this same sequence, each starting from
  its own previous solution (`trace` in the results). In `closed`, every solver controls the system itself. `trace_solved` counts only the steps on
  which TinyMPC reaches its tolerance.
- **Time.** Medians over five repetitions and three copies of the program, on one pinned core. The time to prepare the solver is left out for both.
  For our solver, it is in the column `setup_us` of `results/benchmark.csv`.
- **TinyMPC** is compiled with `-O3`, `-O3 -march=native` and `-Ofast -march=native`, and every simulation is compared with the fastest of the three.
  As in the original benchmark, it stops after 4,000 iterations on random tracking and after 500 on the other two. No solver has a time limit.
- **Hardware.** AMD EPYC 9474F and GCC 12.2, with the whole CPU to ourselves and four simulations at a time on cores with separate L3 caches.

## Same problem, same tolerance

TinyMPC adds its penalty `rho` to the weights when it prepares its matrices, and its terminal cost is the infinite-horizon cost of that modified
problem. Our solver gets the problem whose optimum is the fixed point of TinyMPC's iteration. Let `Q1, R1, Pinf` be the weights and the terminal cost
that contain `rho`, and `Qw, Rw` the weights that TinyMPC applies to the references. That problem has

    stage cost     1/2 x'(Q1 - rho I)x - (Qw xref)'x + 1/2 u'(R1 - s rho I)u - (Rw uref)'u
    terminal cost  1/2 x'(Pinf - rho I)x - (Pinf xref)'x

where `s` is the number of slack copies of the input (2 for the rocket: box and cone). For the random problems, `Qw = Q1 - rho I`, for the other two
families `Qw = Q1`.

TinyMPC stops when `|w - z|` and `rho |z - z_prev|` are below the tolerance in the maximum norm. Our solver uses the same tolerance for the
corresponding residuals: constraint violation and complementarity, and stationarity.

## Check of the solutions

`bench/verify.py` recomputes the residuals from the solutions, without any code of the solvers, and compares every step with an accurate solution of
Clarabel. The residuals are in [results/verification.csv](../results/verification.csv). The status in [results/steps.csv](../results/steps.csv) is

- `solved` if the solver says so, the constraints are violated by at most the tolerance, and the cost is within 1% of the optimum,
- `failed` if the solver claims success but the check disagrees, or if our solver reports a feasible problem as infeasible,
- `infeasible` if our solver and Clarabel agree that there is no solution,
- `iteration_limit` if the solver gave up.

## Reading the results

- **Infeasible steps.** About 30% of the original steps of the safety filter (1,149 of 3,800) have no feasible point. TinyMPC spends all its iterations on
  all but one of them, and also on 1,456 of the 2,651 feasible ones. Much of the speedup for this family comes from there, and `trace_solved` leaves
  these steps out.
- **Failed steps.** On 20 feasible steps next to the infeasible ones, our solver uses up the tolerance, and its cost is more than 1% (at most 15%)
  below the optimum. They count as `failed`. TinyMPC solves none of the 20.
- **Slowest step.** The speedup of the slowest step is smaller, for the rocket only 4.5 to 16 times, because the first step has no earlier solution
  to start from. Without the first step, it is at least 8.5 times in every simulation.
- **Cone projection.** TinyMPC's `project_soc` is the Euclidean projection only for `mu = 1`, and the benchmark uses 0.25. Its solution is then feasible
  but not optimal when the cone is active. `bench_rocket_Nh_*_euclid` runs TinyMPC with the correct projection, which takes about as long.
- **Other hardware.** The original benchmark is made for microcontrollers. Our solver relies on SIMD and double precision, so the speedups do not
  carry over to them.
