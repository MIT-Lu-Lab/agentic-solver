#!/bin/bash
# Measures the other solvers, like the runs of MOSEK and of our solver:
#   ./run.sh PORTFOLIO PYTHON OUT_DIR
# PORTFOLIO is the folder of the portfolio solver with the data, in which bench/run.sh has written results/new.
# Sweeps the settings of every solver on the first and the last date, then runs the best ones on all 21 dates.
# With a settings.txt in OUT_DIR there is no sweep. The one next to this file has all settings that we ran on all dates: the best
# ones of the sweep, some that came close, and stricter tolerances for SCS, whose solutions violated constraints on other dates.
# choose.py keeps the fastest ones for each solver and kind of problem.
# PYTHON needs numpy, scipy, pandas, pyarrow, mosek, gurobipy, clarabel and scs, and licenses for the first two solvers.
set -eo pipefail
REPO=$1 PY=$2 OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
export MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-$HOME/mosek.lic}
mkdir -p "$OUT"
allowed=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)
cores=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, -v a="$allowed" '
    BEGIN { n = split(a, r, ","); for (i = 1; i <= n; i++) { m = split(r[i], x, "-"); for (c = x[1]; c <= x[m]; c++) ok[c] = 1 } }
    ($1 in ok) && !($2 in s) { s[$2] = 1; print $1 }')
echo "$(date): $(hostname), $(lscpu | sed -n 's/^Model name: *//p'), $(echo "$cores" | wc -l) cores" | tee -a "$OUT/node.txt"
run() { taskset -c "$(echo "$cores" | paste -sd,)" "$PY" "$HERE/run.py" "$REPO/data" "$@"; }  # one hardware thread per core

if [ ! -s "$OUT/settings.txt" ]; then
    S="$OUT/sweep.csv"; two="20220103 20230831" one="--limit 60" ten="--limit 150"
    for unit in 1 n; do
        for th in 1 2 4 8; do
            for tol in 1e-6 1e-7 1e-8; do run "$S" gurobi single $one --unit $unit --tol $tol --threads $th $two; done
            for cones in power soc; do run "$S" mosek single $one --cones $cones --unit $unit --threads $th $two; done
            run "$S" clarabel single $one --unit $unit --threads $th --set direct_solve_method=faer $two
        done
        run "$S" clarabel single $one --unit $unit --set direct_solve_method=qdldl $two
        for tol in 1e-5 1e-6 1e-7; do
            run "$S" scs single $one --cones power --unit $unit --tol $tol --set linear_solver=qdldl $two  # with quadratic cones it takes five times as long
            for th in 1 4 8; do run "$S" scs single $one --cones power --unit $unit --tol $tol --threads $th --set linear_solver=mkl $two; done
        done
        for th in 8 16 32; do
            for tol in 1e-6 1e-7; do run "$S" gurobi multi $ten --unit $unit --tol $tol --threads $th $two; done
            run "$S" mosek multi $ten --cones power --unit $unit --threads $th $two  # with quadratic cones it takes eight times as long
            run "$S" clarabel multi $ten --unit $unit --threads $th --set direct_solve_method=faer $two
        done
        run "$S" clarabel multi $ten --unit $unit --set direct_solve_method=qdldl $two
        for tol in 1e-6 1e-7; do
            run "$S" scs multi $ten --cones power --unit $unit --tol $tol --set linear_solver=qdldl $two
            for th in 8 16; do run "$S" scs multi $ten --cones power --unit $unit --tol $tol --threads $th --set linear_solver=mkl $two; done
        done
    done
    "$PY" "$HERE/choose.py" "$REPO/results/new" "$S" "$OUT/settings.txt"
fi
while read -r line; do
    set -- $line
    run "$OUT/runs.csv" "$@" < /dev/null
done < "$OUT/settings.txt"
"$PY" "$HERE/choose.py" "$REPO/results/new" "$OUT/runs.csv" "$OUT/results.csv"
echo "finished $(date)"
