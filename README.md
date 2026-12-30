# Agentic Solver

**What if every problem had its own solver?** General-purpose solvers have to work for every model. A solver built around the structure of
one problem can be orders of magnitude faster. In this project, we work with a frontier AI model to find that structure and turn it into
solvers.

Website: **https://mit-lu-lab.github.io/agentic-solver/**

This repository holds the code of all nine solvers and the website. Every solver has its own folder, with a README that explains the method, how to
use it and how we tested it.

## Solvers

Average speedups are geometric means. Each web page describes the problem, the benchmark, the hardware and the limits, and lists every instance.

| Problem | Result | Code | Web page |
|---|---|---|---|
| Portfolio optimization | 2,729× faster than MOSEK for ten periods | [portfolio](solvers/portfolio) | [results](https://mit-lu-lab.github.io/agentic-solver/portfolio.html) |
| Radiation therapy planning | 108× faster than CuClarabel, both on one H100 GPU | [radiotherapy](solvers/radiotherapy) | [results](https://mit-lu-lab.github.io/agentic-solver/cancer.html) |
| Traffic assignment | 71× faster than open-TNM, the fastest of nine alternatives on average | [traffic](solvers/traffic) | [results](https://mit-lu-lab.github.io/agentic-solver/traffic.html) |
| Unit commitment | 73× faster than Gurobi | [unit-commitment](solvers/unit-commitment) | [results](https://mit-lu-lab.github.io/agentic-solver/uc.html) |
| AC optimal power flow | 47× faster than MadNLP | [acopf](solvers/acopf) | [results](https://mit-lu-lab.github.io/agentic-solver/acopf.html) |
| Model predictive control | 49× faster than the best of five alternatives on rocket landings, 11× over all 53 instances | [mpc](solvers/mpc) | [results](https://mit-lu-lab.github.io/agentic-solver/mpc.html) |

We also solved the three challenges of ARPA-E's Grid Optimization Competition. The best plans of the teams show how good ours are. We compare
the plans, not the solve times, because the computers and conditions were different:

| Problem | Better than every team in | Code | Web page |
|---|---|---|---|
| Challenge 1: security-constrained optimal power flow | 338 of 340 scenarios | [scopf](solvers/scopf) | [results](https://mit-lu-lab.github.io/agentic-solver/go1.html) |
| Challenge 2: the same with flexible demand | 79 of 84 scenarios | [flexible-scopf](solvers/flexible-scopf) | [results](https://mit-lu-lab.github.io/agentic-solver/go2.html) |
| Challenge 3: security-constrained AC unit commitment | 570 of 590 scenarios | [ac-unit-commitment](solvers/ac-unit-commitment) | [results](https://mit-lu-lab.github.io/agentic-solver/go3.html) |

## Get started

Download the repository and go to the folder of a solver. Its README lists what it needs and shows how to run it. For AC optimal power flow:

```bash
git clone https://github.com/MIT-Lu-Lab/agentic-solver.git
cd agentic-solver/solvers/acopf
make
```

Every solver is built on its own. The four solvers for power grids share one file, the linear solver in
[solvers/power-grid-common](solvers/power-grid-common), so they need that folder next to theirs. The source of the website is in [website](website).

## Citation

```bibtex
@misc{lu2026agentic,
  title        = {{Agentic Solver}: What If Every Problem Had Its Own Solver?},
  author       = {Lu, Haihao and Peng, Zedong and Yang, Jinwen},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://mit-lu-lab.github.io/agentic-solver/}}
}
```

## License

Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang. The code and text are licensed under the [Apache License 2.0](LICENSE). Data from other
sources stay under their own terms, which the README of the solver and the web pages name.
