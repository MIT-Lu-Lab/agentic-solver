#!/bin/bash
# Runs one solver on some cases of PGLib-OPF with the settings of the benchmark and adds one line per case to OUT.csv.
#
#   bench/run.sh SOLVER OUT.csv CASE.m...
#
# SOLVER is acopf (ours), madnlp-ma27, ipopt-ma27, madnlp-mumps, ipopt-mumps or gurobi-14. The solutions go to the folder OUT.
# The time is the median of RUNS runs. It leaves out reading the case file, and for the other solvers building the model, too.
# Environment: TOL (1e-6), LIMIT in seconds for the other solvers (600), RUNS (3).
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
solver=$1 out=$2; shift 2
export TOL=${TOL:-1e-6} LIMIT=${LIMIT:-600} RUNS=${RUNS:-3}
case $solver in  # the fastest number of threads for each solver
  madnlp-ma27 | ipopt-ma27) threads=1 ;;
  ipopt-mumps) threads=2 ;;
  acopf | madnlp-mumps | gurobi-14) threads=8 ;;
  *) echo "unknown solver $solver" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
mkdir -p "${out%.csv}"
[ -s "$out" ] || echo "case,solver,tolerance,result,status,iterations,time_s,runs" > "$out"
case $solver in
  acopf)
    for file in "$@"; do
      name=$(basename "$file" .m); name=${name#pglib_opf_case}
      again=(); for ((k = 0; k < RUNS; k++)); do again+=("$file"); done
      "$here/../build/acopf" --threads=$threads --tol="$TOL" --sol="${out%.csv}/$name.acopf.$TOL.txt" "${again[@]}" |
        awk -v name="$name" -v tol="$TOL" 'NR > 1 { split($0, half, "|"); split(half[1], a, " "); split(half[2], b, " ")
            print b[1], a[3], a[4] }' | sort -g |
        awk -v name="$name" -v tol="$TOL" '{ t[NR] = $1; if ($2 != 0) bad = 1; it = $3 }
            END { printf "%s,acopf,%s,%s,%s,%d,%s,%d\n", name, tol, bad ? "failed" : "solved", bad + 0, it, t[int((NR + 1) / 2)], NR }' | tee -a "$out"
    done ;;
  gurobi-14) python3 "$here/gurobi.py" "$out" "$@" ;;
  *) julia --project="$here" "$here/madnlp_ipopt.jl" "$solver" "$out" "$@" ;;
esac
