# Checker

`python3 checker/check.py NET TRIPS FLOWS --toll F --dist F --rg TOL [--ref-obj V --obj-tol V] [--json]`

Reads the original TNTP files and a flow file. It shares no code with `src/` (own parser, own cost function,
SciPy shortest paths). `tests/run.sh` compares its SHA-256 with `checker/SHA256`, so that a change does not go unnoticed.

Checks, all recomputed from the exported flows:

- conservation at every node for every origin: `primal_res = sum |imbalance| / total demand <= 1e-9`,
  and the cost of the imbalance must be below 10% of the requested RG
- nonnegativity: total negative flow / total demand `<= 1e-12`
- no flow through centroids numbered below `FIRST THRU NODE`
- `RG = (TSTT - SPTT) / TSTT` at the summed link flows, cross-checked against
  `sum_o sum_a x_oa * (d_o(tail) + c_a - d_o(head)) / TSTT`
- Beckmann objective, optionally against a reference value

Intrazonal demand is excluded. Path files are also checked for contiguity, end points and OD totals.
Link-flow files are accepted, but reported with `od_conservation_verified = false`.

## Flow file (little endian)

`"TAPFLOW1"`, `int32 kind`, `int32 number_of_links`, then until end of file:

- kind 0: `float64 v[links]`, links in net file order
- kind 1, per origin: `int32 origin`, `int32 n`, `int32 link[n]` (0-based), `float64 flow[n]`
- kind 2, per origin: `int32 origin`, `int32 paths`, `int32 total`, `int32 dest[paths]`, `int32 length[paths]`,
  `float64 flow[paths]`, `int32 link[total]` (0-based, from origin to destination)

Zones are numbered from 1 as in the TNTP files.

## Tests

`python3 checker/test_checker.py DATA_DIR` builds true equilibria with a small Python solver of its own and shows that
corrupted versions are rejected. `python3 checker/check_references.py DATA_DIR` evaluates the published flows.
