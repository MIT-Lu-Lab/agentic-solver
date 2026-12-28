# Third-party code, solvers, and data

| Name | Type (code, solver, data) | Version | License | Source | How it is used | Included in this repo |
|---|---|---|---|---|---|---|
| TransportationNetworks | data | d1639b4 | "for academic research purposes only", source must be named | https://github.com/bstabler/TransportationNetworks | downloaded by `data/fetch.sh` | no |
| tap-b (Algorithm B, bi-conjugate Frank-Wolfe) | solver | 040135a | MIT | https://github.com/spartalab/tap-b | called as baseline | no, only our patch in `bench/baselines/patches/` |
| tap-b, branch with the thread pool | solver | 757ed5e | MIT (README; the branch has no license file) | https://github.com/spartalab/tap-b | called as baseline | no, only our patch |
| open-TNM (Greedy, iTAPAS, iGP) | solver | a1d4be7 | custom permissive license in its README: keep the notice, name the software | https://github.com/junxie016/open-TNM | called as baseline | no, only our driver, stand-in headers and patches (notices in `bench/baselines/patches/NOTICE.md`) |
| TAsK (TAPAS, Algorithm B, LUCE, PE, GP, Frank-Wolfe) | solver | f739cc3 | MIT | https://github.com/olga-perederieieva/TAsK | called as baseline | no, only our patch |
| NumPy, SciPy | code | see `results/env.json` | BSD-3-Clause | https://numpy.org, https://scipy.org | dependency of the checker | no |
| GCC libgomp | code | see `results/env.json` | GPL-3.0 with the GCC Runtime Library Exception | https://gcc.gnu.org | dependency (OpenMP) | no |

Published methods the solver builds on (no code taken): TAPAS (Bar-Gera, 2010) and iTAPAS (Xie and Xie, 2016) for paired
alternative segments, customizable contraction hierarchies (Dibbelt, Strasser and Wagner, 2016) for the shortest paths.
