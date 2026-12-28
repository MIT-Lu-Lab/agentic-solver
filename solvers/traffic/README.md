# Traffic Assignment Solver

This is a CPU solver for static traffic assignment, the problem of predicting how the drivers of a city spread over its roads. Every driver looks for
the fastest route, but a road gets slower as more drivers use it, so traffic settles when nobody can save time by switching. Finding this
equilibrium is a convex optimization problem.

On three large city networks that we set aside until the solver was finished, the solver is on average **71 times faster than open-TNM** on one core
of the same CPU. open-TNM is the fastest of the nine alternatives on average.

This solver is part of [Agentic Solver](https://mit-lu-lab.github.io/agentic-solver/). The
[project page](https://mit-lu-lab.github.io/agentic-solver/traffic.html) has the full comparison.

## Method

The solver belongs to the TAPAS family (traffic assignment by paired alternative segments) and is written in C++20. It looks for places where
drivers can choose between two roads that split at one junction and meet again at another, and moves drivers from the slower road to the faster one
until both take equally long. As in every method for this problem, the time goes into two things: finding the fastest routes from every zone, and
moving drivers to them. The structure of road networks makes both of them cheaper:

- **One search for eight zones.** Rivers, railways and highways divide a city into parts with only a few roads in between. This lets the solver sort
  the network once, from side streets to main roads (a contraction hierarchy), and then find the fastest routes from eight zones at the same time in
  a single pass. On the Chicago network, this takes 28 µs per zone, compared with 931 µs for Dijkstra's algorithm.
- **One decision for all zones.** Drivers from many zones face the same choice between two roads, and only the total traffic decides which one is
  faster. The solver therefore balances each pair of roads once for all zones, and then divides the result among them. We did not find this step in
  any of the solvers we compared with.
- **Compact flows.** The routes from one zone form almost a tree. Storing them as a tree with a few extra links takes about five times less memory
  than storing every path.

The solver repeats these steps until the drivers could save almost nothing by switching. This saving, as a share of the total travel time, is called
the relative gap, and it also bounds the distance to the optimum.

There is no proof yet that balancing the roads for all zones at once always converges. It did on all nine networks of the benchmark and on 600
random ones.

## Getting started

The solver needs Linux, an x86-64 CPU with AVX2, and GCC 10 or newer. The checker needs Python 3 with NumPy and SciPy.

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/traffic
make
data/fetch.sh data               # downloads the networks, 110 MB
```

Solve the network with the main roads of Chicago, and check the result against the original files:

```bash
net=third_party/TransportationNetworks/Chicago-Sketch/ChicagoSketch
bin/tap ${net}_net.tntp ${net}_trips.tntp --toll 0.02 --dist 0.04 --out flows.bin
python3 checker/check.py ${net}_net.tntp ${net}_trips.tntp flows.bin --toll 0.02 --dist 0.04 --rg 1e-6
```

The objective should be 1.7313e+07.

## Usage

```bash
bin/tap network.tntp trips.tntp [options]
```

The input is a network and its table of trips in the TNTP format of
[TransportationNetworks](https://github.com/bstabler/TransportationNetworks).

| Option | Description | Default |
|:---|:---|:---|
| `--toll x`, `--dist x` | cost of a unit of toll and of distance, in units of travel time | 0, 0 |
| `--rg x` | relative gap at which the solver stops | 1e-6 |
| `--threads n` | number of threads | 1 |
| `--time-limit s` | time limit in seconds | none |
| `--out file` | write the flow of every zone, in the format described in [checker/README.md](checker/README.md) | |
| `-v` | print the progress | |

The solver prints one line of JSON with the time, the relative gap and the number of iterations.

**Limitations.** The number of trips is fixed, all vehicles are alike, and the travel time of a road depends only on the traffic on this road, with
the standard BPR formula. The speed depends on the structure of road networks, so we do not expect the same lead on other kinds of networks.

## Benchmark

**Instances.** Nine networks from TransportationNetworks. We developed the solver on six of them. Philadelphia, Berlin and Sydney were set aside
from the start: we first opened their files when the solver was finished, and changed nothing afterwards.

**Setup.** All solvers ran on the same cores of an AMD EPYC 7513 until they reached a relative gap of 1e-6, with a time limit of 15 minutes on the
large networks. The times leave out reading the files and are medians of five runs, but the slowest solvers ran only once. We compared with nine
methods from three public codes: [open-TNM](https://github.com/junxie016/open-TNM), [tap-b](https://github.com/spartalab/tap-b) and
[TAsK](https://github.com/olga-perederieieva/TAsK). They ran with the settings of their authors and the same compiler options as ours. Where a code
had a bug or a limit that got in the way, we fixed it, and in two methods of open-TNM we replaced a slow calculation with a faster one
([bench/baselines/patches](bench/baselines/patches)). The times of the other solvers leave out their checks of the relative gap, while ours include them.

**Speed on the three new networks.** Geometric means with one thread. A network that was not solved counts as 15 minutes.

| Solver | Time | Our speedup | Solved |
|:---|---:|---:|---:|
| **Our solver** | **1.51 s** | | **3 of 3** |
| open-TNM (iGP) | 107 s | 71× | 3 of 3 |
| tap-b (thread pool) | 108 s | 71× | 3 of 3 |
| tap-b | 118 s | 78× | 3 of 3 |
| open-TNM (iTAPAS) | 146 s | 97× | 2 of 3 |
| open-TNM (Greedy) | 163 s | 108× | 3 of 3 |
| TAsK (TAPAS) | 273 s | 181× | 1 of 3 |
| TAsK (Algorithm B) | 324 s | 215× | 1 of 3 |
| TAsK (Frank–Wolfe) | 506 s | 336× | 1 of 3 |
| tap-b (Frank–Wolfe) | 900 s | 597× | 0 of 3 |

**Speed on every network.** The fastest alternative differs from network to network. With eight threads, it may use up to eight.

| Network | Links | Our solver, 1 thread | Fastest alternative | Speedup | Our solver, 8 threads | Fastest alternative | Speedup |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Sydney (new) | 75,379 | 3.3 s | 399 s, tap-b (thread pool) | 121× | 0.81 s | 110 s, tap-b (thread pool) | 135× |
| Philadelphia (new) | 40,003 | 3.04 s | 116 s, tap-b (thread pool) | 38× | 0.74 s | 30.3 s, tap-b (thread pool) | 41× |
| Berlin (new) | 28,376 | 0.34 s | 9.72 s, open-TNM (iGP) | 28× | 94.4 ms | 9.72 s, open-TNM (iGP) | 103× |
| Chicago | 39,018 | 3.36 s | 164 s, tap-b | 49× | 0.78 s | 37.6 s, tap-b (thread pool) | 48× |
| Chicago, main roads | 2,950 | 28.5 ms | 0.67 s, tap-b | 24× | 15.4 ms | 0.26 s, tap-b (thread pool) | 17× |
| Winnipeg | 2,836 | 32.8 ms | 0.40 s, open-TNM (iGP) | 12× | 17.1 ms | 0.20 s, tap-b | 11× |
| Barcelona | 2,522 | 21.4 ms | 0.22 s, open-TNM (iGP) | 10× | 13.5 ms | 0.14 s, tap-b | 10× |
| Anaheim | 914 | 1.84 ms | 7.77 ms, open-TNM (Greedy) | 4.2× | 2.21 ms | 7.77 ms, open-TNM (Greedy) | 3.5× |
| Sioux Falls | 76 | 0.72 ms | 2.08 ms, tap-b | 2.9× | 1.05 ms | 2.08 ms, tap-b | 2.0× |

**Accuracy.** A separate program, [checker/check.py](checker/check.py), accepted all 1,372 results of all solvers. At a relative gap of 1e-10, our
objectives agree with the published optimal values to 5.3e-13, and on the new networks, which have no published values, all solvers agree to 3.7e-10.

The results of every run are in [results/results.csv](results/results.csv) (one thread, 1e-6) and [results/extra.csv](results/extra.csv) (also eight
threads, other gaps, and versions of our solver without one of its ideas). Runs marked `@first-attempt` failed for a technical reason, such as a
memory limit, and were repeated. To repeat the benchmark:

```bash
tests/run.sh                        # tests of the solver and the checker
QUICK=1 bench/reproduce.sh          # our solver and tap-b on the six development networks, about 20 minutes
bench/reproduce.sh                  # everything, about two days
```

The other solvers need the Boost headers (`BOOST_INC=/path/to/boost/include`), and open-TNM (iTAPAS) needs 111 GB of memory on Sydney.

## Citation and license

If you use this solver, please cite [Agentic Solver](../../README.md#citation).

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. Licensed under the [Apache License 2.0](../../LICENSE).
The licenses of the solvers and data that the scripts download are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
