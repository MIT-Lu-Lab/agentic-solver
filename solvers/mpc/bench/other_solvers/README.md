# More solvers on the control steps of the MPC benchmark

ampc and TinyMPC against nine more public solvers. All of them solve the same recorded control steps (protocol `trace`
in [the benchmark](../README.md)), one after the other, on one core of an AMD EPYC 9474F. Results on the new sequences, which
were not used to choose settings:

| | Solver | Time per step, µs | Speedup of ampc | Smallest, largest | On the steps TinyMPC solves | Solved |
|---|---|---:|---:|---:|---:|---:|
| Random tracking | ampc | 0.228 |  |  |  | 100.00 % |
|  | daqp-0.12.1 | 2.98 | 13.1x | 5.41x, 27.6x | 13.1x | 100.00 % |
|  | qpoases-3.2.2 | 9.22 | 40.5x | 9.57x, 290x | 40.5x | 100.00 % |
|  | hpipm-0.1.4 | 19.5 | 85.6x | 14.0x, 1535x | 85.7x | 100.00 % |
|  | TinyMPC, fastest build | 57.6 | 253x | 29.0x, 3960x | 251x | 99.78 % |
|  | piqp-0.8.2 | 100 | 439x | 228x, 1017x | 439x | 100.00 % |
|  | osqp-1.0.0 | 120 | 526x | 47.0x, 10170x | 526x | 100.00 % |
|  | clarabel-0.11.1-pypi-wheel | 274 | 1204x | 725x, 2229x | 1204x | 99.98 % |
| Safety filter | ampc | 1.45 |  |  |  | 99.17 % |
|  | daqp-0.12.1-split | 7.48 | 5.17x | 1.88x, 10.0x | 7.66x | 99.77 % |
|  | qpoases-3.2.2-split | 35.3 | 24.4x | 10.5x, 136x | 28.1x | 100.00 % |
|  | hpipm-0.1.4-split | 49.1 | 34.0x | 16.2x, 125x | 39.7x | 99.92 % |
|  | piqp-0.8.2-split | 178 | 123x | 56.9x, 190x | 178x | 99.62 % |
|  | osqp-1.0.0-split | 209 | 144x | 30.4x, 2091x | 213x | 99.85 % |
|  | clarabel-0.11.1-pypi-wheel-split | 320 | 221x | 108x, 348x | 319x | 99.89 % |
|  | TinyMPC, fastest build | 532 | 368x | 71.2x, 1038x | 182x | 44.34 % |
| Landing | ampc | 2.00 |  |  |  | 100.00 % |
|  | qoco-0.3.2 | 107 | 53.4x | 35.8x, 82.4x | 58.3x | 99.85 % |
|  | TinyMPC, fastest build | 137 | 68.5x | 33.4x, 151x | 64.0x | 85.35 % |
|  | clarabel-0.11.1-pypi-wheel | 335 | 168x | 129x, 316x | 186x | 100.00 % |
|  | scs-3.4.0 | 486 | 243x | 169x, 433x | 256x | 100.00 % |
|  | ecos-2.0.10 | 2610 | 1306x | 1150x, 1487x | 1484x | 99.82 % |

Time per step: update plus solve, mean over all steps of a sequence, geometric mean over the sequences. Solved: share of
the steps with a feasible point whose solution passes the check.

## Safety filter: whole or axis by axis

The safety filter falls apart into one independent problem per axis. ampc finds that out by itself. The other solvers,
except for TinyMPC, got the problem in three ways, and the table above shows the fastest one on the benchmark sequences:

* as a whole;
* `-split`: one axis after the other, up to the first one without a solution. The step then has none either, so the axes
  behind it are not touched;
* `-split-all`: one axis after the other, all of them at every step.

| Solver | As a whole | `-split` | `-split-all` |
|---|---:|---:|---:|
| daqp-0.12.1 | 25.7 µs, 17.8x | **7.48 µs, 5.17x** | 8.55 µs, 5.91x |
| qpoases-3.2.2 | 281 µs, 194x | **35.3 µs, 24.4x** | 59.0 µs, 40.8x |
| hpipm-0.1.4 | 131 µs, 90.3x | **49.1 µs, 34.0x** | 88.7 µs, 61.3x |
| piqp-0.8.2 | 240 µs, 166x | **178 µs, 123x** | 253 µs, 175x |
| osqp-1.0.0 | 318 µs, 219x | **209 µs, 144x** | 260 µs, 179x |
| clarabel-0.11.1-pypi-wheel | 431 µs, 298x | **320 µs, 221x** | 468 µs, 324x |

Over DAQP, the strongest of them, the speedup of ampc is 5.17x with the stop and 5.91x without.

On the 30 % of the steps without a feasible point, the two do not deliver the same thing: a solver that stops only knows
that there is no solution, while ampc always works on all axes and returns the plan that violates the constraints the least.
On these steps **DAQP with the stop is faster than ampc**: it takes 0.88 times as long and is faster on 690 of 1150. On
the steps with a feasible point, ampc is 7.6x faster.

## How it was measured

* **Steps.** Every solver gets the instances that TinyMPC met. The model is set up once per sequence, outside of the
  clock. Each solver starts from its own previous solution if that makes it faster; the first step is a cold start.
* **Clock.** Two parts, `mean_us_*` and `update_us`: the solve, including the condensed linear term for solvers that get
  the condensed problem (inputs only), and writing the new state and references into the solver. `total_*` is their
  sum, step by step; `total_us_feasible` is its mean over the steps with a feasible point. Axis by axis, the work for all axes is on the clock, including cutting the vectors to pieces;
  `-split` has one clock for all of it, so its update is 0. Only Clarabel, which runs from Python, keeps both parts there,
  and preparing its vectors is not timed. ampc does all of this within its clock. TinyMPC's clock covers `tiny_solve`
  only.
* **Check.** [verify.py](../verify.py) rolls out the states from the inputs in double precision, with
  the whole model. A claimed solution counts if it violates no constraint by more than the tolerance of the family (1e-4
  for random tracking, 1e-2 for the others) and its objective is within 1 % of the optimum. The optimum comes from Clarabel
  with a tolerance of 1e-10. Failed steps stay in the tables and in the times.
* **Settings.** One per solver, family and way, chosen on the benchmark sequences: the smallest geometric mean of the time
  per step (update plus solve, all steps) among the settings that solve at least 99.5 % of the feasible steps and of
  which the check rejects at most 0.5 % of all steps. The same two limits hold on the new sequences. They struck out two
  settings there, and the next one was used: the fastest one of ECOS (98.71 % solved) and the fastest one of DAQP with the
  stop (`tol=3e-3`, 99.43 % solved). 622 combinations of solver, family and options were tried, many of them only on
  another CPU or on a part of the sequences. Absolute tolerances are those of the family or tighter, relative ones at
  most 1 %, like the gap in the check.
* **Repetitions.** Three fresh copies of the program with five passes each; a step takes the median over the copies of
  the median over the passes. Four programs run at a time on a CPU of their own, on cores that share no cache.
* **Precision.** The solvers run in double precision, as they come. DAQP was also tried in single precision, which is
  faster only for the safety filter as a whole. ampc uses single precision for random tracking and double precision for the
  others, TinyMPC always single precision.
* **Compiler.** GCC 12.2 with `-O3 -march=native`. Clarabel is the exception: the binary from PyPI, not compiled for this
  CPU, because building it needs Rust. HPIPM, PIQP and DAQP's multistage solver were tried with BLASFEO's kernels for
  Haswell and for Skylake-X. TinyMPC is the fastest of three builds, one of them with `-Ofast`; on another CPU that flag
  made the best rivals at most 6 % faster.

## Settings

| Solver | Method | Chosen settings (driver, options) |
|---|---|---|
| daqp-0.12.1 | dual active set | tracking: `daqp_multistage target=HASWELL shift=0`<br>safety filter, `-split`: `daqp tol=1e-3`<br>safety filter, `-split-all`: `daqp tol=1e-2`<br>safety filter: `daqp_single tol=1e-2` |
| qpoases-3.2.2 | parametric active set | tracking; safety filter, `-split`; safety filter, `-split-all`; safety filter: `qpoases options=mpc` |
| hpipm-0.1.4 | interior point, on BLASFEO 0.1.4.3 | tracking: `hpipm target=HASWELL merge=0 mode=speed_abs mu0=0.3`<br>safety filter, `-split`; safety filter, `-split-all`: `hpipm target=HASWELL merge=0 mode=speed_abs warm=2 pred_corr=1 split_step=0 mu0=300`<br>safety filter: `hpipm target=HASWELL merge=2 mode=speed_abs warm=2 pred_corr=1 split_step=0 mu0=30` |
| piqp-0.8.2 | proximal interior point | tracking: `piqp target=HASWELL kkt=multistage gap_rel=1e-2 tau=0.995`<br>safety filter, `-split`; safety filter, `-split-all`: `piqp target=HASWELL kkt=ldlt_eq gap_rel=1e-3 delta=1e-6`<br>safety filter: `piqp target=HASWELL kkt=ldlt_cond gap_rel=1e-3 delta=1e-6` |
| osqp-1.0.0 | operator splitting | tracking: `osqp form=condensed check=10 shift=1 gap=0`<br>safety filter, `-split`; safety filter, `-split-all`: `osqp form=condensed check=10 gap=0 rho=0.01 shift=1 alpha=1.8 infeasible=1e-2 max_iter=20000`<br>safety filter: `osqp form=condensed check=10 gap=0 rho=0.01 infeasible=1e-3 max_iter=20000` |
| clarabel-0.11.1-pypi-wheel | interior point | tracking; landing: `clarabel gap_rel=1e-2 refine=0 equilibrate=0`<br>safety filter, `-split`; safety filter; safety filter, `-split-all`: `clarabel gap_rel=1e-2 refine=0 equilibrate=1` |
| qoco-0.3.2 | interior point | landing: `qoco reltol=1e-2 warm=1 refine=0 condense=16` |
| ecos-2.0.10 | interior point | landing: `ecos cost=stage center=0 feastol=1e-6 gap_rel=1e-3 scale=1e-2` |
| scs-3.4.0 | operator splitting | landing: `scs lookback=0 tol=5e-3 reltol=1e-5 max_iter=20000` |

The options are explained at the top of each driver. HPIPM, OSQP, PIQP, DAQP and qpOASES do not take the thrust cone of
the landing.

## What to keep in mind

* **ampc has failures of its own.** On the new safety filters it claims 22 of 3800 steps as solved that the check
  rejects (20 on the benchmark sequences). All of them are next to steps without a feasible point: ampc violates the
  constraints by up to 0.004, which is allowed, but that puts its objective 1 to 14 % below the optimum. It solves 99.17 %
  of the feasible steps, which would not be enough under the rule for the settings of the other solvers. With the limits
  that ampc meets itself, only DAQP would get another setting (`tol=3e-3`), and the speedup over it would be 5.12x instead
  of 5.17x.
* **Steps without a feasible point** count in all times. HPIPM and TinyMPC have no test for them: HPIPM iterates until its
  steps get too short (61 % of its time on the problem as a whole), TinyMPC up to its limit of 500 iterations. No other
  solver ran into its limit of iterations on a feasible step. The order of the axes hardly matters for the stop: on
  1143 of the 1150 steps, the first axis already has no solution.
* **DAQP on random tracking** is faster than ampc on 4 of 4470 steps, and in one sequence its slowest step is the faster
  one (4.5 against 5.2 µs, the cold first step of icra_nx_24-new).
* **One setting per family.** With the best setting for every single sequence, the speedup over DAQP would be 12.0x for
  random tracking and 5.1x for the safety filter.
* **Several jobs.** ECOS and the runs axis by axis come from later jobs on the same CPU model. ampc and TinyMPC ran again
  in those of the safety filter; their times agree within 0.2 % (geometric mean; single sequences within 2 %).
* **Workarounds.** HPIPM 0.1.4 reads a flag that it never sets (dense problems, mode `speed_abs`), so the driver clears
  the memory first; it also renews the solver after a failure, off the clock. ECOS declares feasible problems infeasible
  unless `feastol` is tight. Clarabel's update is timed from Python with all its overhead, 7 to 10 % of its time.
* **Not measured:** the setup and generated code. ampc needs 0.05 to 10 ms for its setup on random tracking, so it is not
  made for models that change at every step.

## Run it again

```bash
export EIGEN=... OPENBLAS=...                                # directories, see build.sh
bash build.sh fetch DIR                                      # sources and Clarabel's binary, pinned versions
python3 bench.py reference WORK --ampc AMPC --fetched DIR    # optimum of every step, once
bash build.sh build DIR BUILD
python3 bench.py run WORK final candidates.txt --ampc AMPC --fetched DIR --build BUILD    # one hour on 48 cores
python3 bench.py table WORK final candidates.csv candidates_summary.csv --ampc AMPC
python3 bench.py table WORK final results.csv summary.csv --ampc AMPC --only settings.txt
```

`AMPC` is the folder of our solver, `solvers/mpc`, with its `build` from [the benchmark](../README.md#run-it) (recorded
steps, ampc and TinyMPC). The sweep is the same with `sweep.txt` and `--reps 1 --jobs 8 --filter '^[^-]*$'`. Finished
runs are not repeated, so a job can be continued.

| File | Content |
|---|---|
| `results.csv`, `summary.csv` | Chosen settings (`settings.txt`), per sequence and per family |
| `candidates.csv`, `candidates_summary.csv` | All settings of the final runs (`candidates.txt`), the same columns |
| `sweep.csv` | All settings of the sweep (`sweep.txt`) on the benchmark sequences, per family; qpOASES with `options=reliable` was stopped on `sf_Nh_100`, where one run took 15 minutes |
| `bench.py`, `build.sh` | Runs, check and tables; sources and builds |
| `driver.hpp`, `*.cpp`, `clarabel_replay.py` | Replay of the recorded steps, one adapter per solver |
