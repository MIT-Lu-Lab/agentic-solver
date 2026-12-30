# Radiation Therapy Planning Solver

This is a GPU and CPU solver for radiation therapy planning, the problem of choosing how to shape and aim each beam so that a tumor receives the
prescribed dose while nearby organs receive as little radiation as possible. It solves the convex quadratic programs (QPs) of
[RadOptLIB](https://github.com/Radiotherapy-Optimization/RadOptLIB), a collection of planning problems for volumetric modulated arc therapy (VMAT)
drawn from real patient cases.

On all 142 instances of RadOptLIB, the GPU version is on average **108 times faster than CuClarabel** on the same GPU model, and the CPU version
**79 times faster than Clarabel** on the same CPU model. These are the fastest of the other solvers we tested. Both versions solve every instance to
a tolerance of 1e-8.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/cancer.html) has the full comparison.

## Method

The solver is a first-order method that is built on one observation: only a few of the unknowns are real decisions. In the largest instance, just
12,865 of the 264,034 unknowns describe the beams. Almost all of the others measure how far the dose at a point in the body is from its goal. All of
them follow directly once the beams are known. The solver uses this in three steps:

1. **Find the structure.** The files do not say what an unknown means. The solver recognizes the unknowns that only measure a penalty from the
   matrices alone, and eliminates them without any approximation.
2. **Solve the small problem.** What remains is a problem for the beams alone, with one dense matrix that fits into the memory of a single GPU. The
   first-order method uses this matrix in every step. It tells the method how all goals react to a change of the beams, so that 100 to 830 steps are
   enough. Dense matrices are also what GPUs are best at.
3. **Put everything back.** The solver computes the solution of the original problem, together with a bound that shows how close it is to the best
   one.

On a CPU, reading the large dose matrix from memory is what costs most. The CPU version therefore first sums the weights of all goals at a point in
the body, so that it needs only one matrix product with the dose matrix, and later updates it only for the points whose weight has changed.

## Getting started

The GPU and the CPU version are separate packages that are called the same way, so you only need to install the one you want. The computations run in
compiled code, which is CUDA in the GPU version and C and C++ in the CPU version, and Python controls them. Both need Linux and Python 3.10 or newer.

| | GPU version | CPU version |
|:---|:---|:---|
| Package | `radopt_gpu` | `radopt_cpu` |
| Hardware | NVIDIA GPU | x86-64 CPU |
| Memory | 1 GB of GPU memory for the smallest instances, 37 GB for the largest | 22 GB for the largest |
| Software | CUDA toolkit with `nvcc` on the `PATH` | `gcc` and `g++`; Intel MKL is recommended |

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/radiotherapy
python -m venv venv && source venv/bin/activate
pip install git+https://github.com/Radiotherapy-Optimization/RadOptLIB.git
pip install cupy-cuda13x ./gpu           # GPU version; cupy-cuda12x for CUDA 12
pip install "./cpu[mkl]"                 # CPU version
```

The package `nvidia-libnvcomp-cu13` (nvCOMP 6; `-cu12` for CUDA 12) is optional for the GPU version. With it, files of more than 200 MB are read straight
into GPU memory, which is faster. We had it installed for the benchmark below.

Solve a small instance, which is downloaded when it is first used:

```bash
python -m radopt_gpu rt-qp-0062          # or: python -m radopt_cpu rt-qp-0062
```

The solver prints its progress and a summary, which says whether RadOptLIB accepts the solution. The first run takes some seconds longer, because the
native code is compiled.

## Usage

```bash
python -m radopt_gpu rt-qp-0091 --tol 1e-6 --output solution.npz
```

`--help` lists all options. The same in Python:

```python
from radopt_gpu import Instance, solve           # or: from radopt_cpu import Instance, solve

r = solve('rt-qp-0091', tol=1e-6)
print(r.status, r.objective, r.iterations, r.solve_time)
r.x, r.y, r.z_l, r.z_u                           # solution and multipliers of the original problem
```

An instance is a name from RadOptLIB, the path of an `.h5` file, or any object with the attributes `Q, q, c, G, h, l, u` of the problem

```math
\min_x \ \tfrac12 x^\top Q x + q^\top x + c \quad \text{subject to} \quad G x \le h, \quad l \le x \le u .
```

To use instances that you have already downloaded, set `RADOPTLIB_DATA` to their folder. The default tolerance is 1e-8.

**Threads.** The CPU version uses all physical cores of one processor. `--threads` or `OMP_NUM_THREADS` changes this. The cores of a second processor
hardly help, and make small instances slower.

**Warm start.** When a planner changes a dose limit or the weight of a goal, the solver can start from the previous solution:

```python
inst = Instance('rt-qp-0058', reuse=True)        # keeps the setup
r = solve(inst)
inst.update(q=new_q, h=new_h)                    # new weights and limits
r = solve(inst, warm_start=r)
```

The folders `gpu/examples` and `cpu/examples` have complete programs, for example to solve many instances in one run. To run the tests, install
`pytest` and call `pytest -m "not library"` in the folder `gpu` or `cpu`.

**Limitations.** The solver is made for problems in which most of the unknowns can be eliminated. For others, it is not faster than a general solver.
If the GPU runs out of memory, the program ends with a message that says how much memory was free.

## Benchmark

**Instances.** All 142 instances of RadOptLIB. We developed the solver on this benchmark.

**Setup.** The GPU solvers ran on an NVIDIA H100 with 80 GB of memory, the CPU solvers on an AMD EPYC 7513 processor with 32 cores, all with a
tolerance of 1e-8 and a time limit of one hour. Every run on a CPU had a whole processor to itself. Our solver used the same settings for every
instance. Our times include finding the structure and all setup, but not reading the file. They are medians of three runs. The other solvers ran once,
and their times include their setup, except for HPR-QP and PDHCG, which do not report it.

**Speed.** Geometric means over all instances. An instance that was not solved counts as one hour.

| GPU solver | Time | Our speedup | Solved |
|:---|---:|---:|---:|
| **Our solver** | **0.53 s** | | **142** |
| CuClarabel | 57.4 s | 108× | 142 |
| SCS | 111 s | 209× | 122 |
| HPR-QP | 174 s | 326× | 123 |
| PDHCG | 302 s | 567× | 109 |

| CPU solver | Time | Our speedup | Solved |
|:---|---:|---:|---:|
| **Our solver** | **4.12 s** | | **142** |
| Clarabel | 324 s | 79× | 141 |
| SCS | 387 s | 94× | 92 |
| Gurobi | 698 s | 170× | 60 |
| Warm-IP | 1,258 s | 306× | 50 |

The largest instance takes 4.25 s on the GPU and 66.7 s on the CPU.

**Accuracy.** RadOptLIB checks a solution of the original problem itself: the violation of the limits, the gap, and two errors of the bound. All four
are at most 1e-8 for all our solutions, on the GPU and on the CPU.

**Warm start.** On 12 instances, with weights changed by up to 5% and limits by up to 0.5%, a warm start on the GPU was 1.7 to 3.5 times faster than
starting from scratch. Three examples, each the median over three changes:

| Instance | From scratch | Warm start |
|:---|---:|---:|
| rt-qp-0062 | 0.076 s | 0.043 s |
| rt-qp-0112 | 1.19 s | 0.60 s |
| rt-qp-0091 | 4.53 s | 1.63 s |

The time and objective of every instance are in [results/results.csv](results/results.csv).

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
