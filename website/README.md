# Website

The source of **https://mit-lu-lab.github.io/agentic-solver/**: the text, the data behind every number and chart, and the script that builds
the pages.

## Build the website

It needs Python 3.10 or newer and nothing else.

```bash
python3 scripts/build.py        # writes site/, then open site/index.html
python3 scripts/serve.py        # http://localhost:8000/, rebuilds and reloads when a file changes
python3 scripts/cards.py        # draws static/cards/ again after a change of a headline, a color or a drawing
```

| Path | Content |
|---|---|
| `scripts/` | `build.py` computes the speedups, tables and charts and writes the pages, `serve.py` is the local preview, `cards.py` draws the pictures for link previews (needs Firefox) |
| `articles/` | Text of every problem page. `{{...}}` is filled in from the data, and an unknown name stops the build |
| `templates/`, `static/` | Page frames, style sheet and scripts |
| `problems.json` | Title, color, comparisons and references of every problem |
| `references.json` | Sources of data, solvers and methods |
| `data/` | Results per instance: `ID.csv` for our solver, `ID_others.csv` for the solvers we compare with, `ID_details.csv` for sizes and other measurements |
| `art/` | Drawings, and the scripts that make them |

## How a speedup is computed

1. Use the `heldout` rows if there are any, otherwise the `dev` rows. The page says which.
2. Leave out `infeasible` rows. A run that is not `solved` counts as `time_limit_s`. For MPC there is no such limit, a step without a solution counts with the time until the solver stopped.
3. Per instance: median over `run`, then mean over `step`.
4. Over instances: geometric mean. The shift, `shift_s` in `problems.json`, is 0 for every problem. Divide the baseline mean by our solver’s mean. Portfolio optimization uses rescaled MOSEK for both time horizons. The detailed results also report the speedup against the fastest alternative on each instance. MPC uses the fastest eligible alternative for each individual instance.

For unit commitment, both solvers had one hour per instance.

Traffic assignment has three held-out networks, so they alone make the headline. The page shows the six development networks separately. With eight threads, the comparison is with the fastest other solver that uses up to eight.

The GO Competition is compared by objective, not by time: the share of cases in which our result is better than the best one of any team. In Challenge 1 that is the better of its two time limits. Case 16 of the 617-bus grid (D1) is left out, because the final did not use it.

For ACOPF, the other solvers had ten minutes per problem, and an unsolved one counts as that. Their times leave out building the model, ours include it.

## Publish the website

GitHub builds the pages and publishes them after every push to `main` that changes this folder. The steps are in
[.github/workflows/website.yml](../.github/workflows/website.yml).

## License

The code and text are licensed under the [Apache License 2.0](../LICENSE). Data from other sources stay under their own terms, which the pages name.
The road networks behind `data/traffic_map.json` come from [TransportationNetworks](https://github.com/bstabler/TransportationNetworks) and are for
academic research only.
