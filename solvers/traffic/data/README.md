# Data

All networks come from [TransportationNetworks](https://github.com/bstabler/TransportationNetworks) (Transportation Networks
for Research Core Team), pinned to commit `d1639b4ef218c17928ba573e806ddf8ba5e7ae6d`. Its README says that all data is
donated, "for academic research purposes only", and that publications must name the source of every dataset. No data is
stored here.

```
data/fetch.sh data           # into third_party/TransportationNetworks
```

`instances.tsv` lists the networks: split, files, toll and distance factors, reference objective, published flow file.

- Factors: ChicagoSketch 0.02 / 0.04, ChicagoRegional 0.1 / 0.25, Philadelphia 0.055 / 0, all others 0 / 0.
- Reference objectives are the published optimal values after scaling. SiouxFalls is published as 42.31335287107440 and
  belongs to flows and costs scaled by 1e5. Anaheim has no published value: the number is computed by our checker from the
  published flow file.
- `split`: the six `dev` networks were used during development. The held-out networks were chosen by a rule before any
  result existed (Philadelphia and the two largest other networks) and were run once the solver was finished.
- There is no preprocessing outside the solver. The baselines read converted files (`bench/baselines/convert.py`); the checker
  always reads the original files.
