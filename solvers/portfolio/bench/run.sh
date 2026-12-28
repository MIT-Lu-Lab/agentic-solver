#!/bin/bash
# Repeats the runs of our solver and of MOSEK in results/. Needs the data (see data/README.md), Julia and a MOSEK license.
#
#   bench/run.sh [STEP...]       default: ours sweep rescaled original variants warm, one after the other
#
#   ours       our solver, both models, several thread counts
#   sweep      MOSEK with two cone formulations and several thread counts on two dates; the next steps use the fastest
#   rescaled   MOSEK on the rescaled models
#   original   MOSEK on the original models
#   variants   other horizons and risk aversions, both solvers, two dates
#   warm       warm starts of our solver
#
# Environment: OUT (folder for the results, default results/new), DATES (default: all; the instance of data/synthetic.jl is "synthetic").
set -eo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/new}
TWO=${DATES:-20220103 20230831}
mkdir -p "$OUT"

# One hardware thread per core, for both solvers.
allowed=$(sed -n 's/^Cpus_allowed_list:\s*//p' /proc/self/status)
cpus=$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, -v a="$allowed" '
    BEGIN { n = split(a, r, ","); for (i = 1; i <= n; i++) { m = split(r[i], x, "-"); for (c = x[1]; c <= x[m]; c++) ok[c] = 1 } }
    ($1 in ok) && !($2 in seen) { seen[$2] = 1; print $1 }')
cores=$(wc -w <<< "$cpus")
jl() { echo "== $*"; taskset -c "$(paste -sd, <<< "$cpus")" julia --project=@portfolio "$@"; }
upto() { for t in "$@"; do [ "$t" -gt "$cores" ] || echo "$t"; done | paste -sd,; }  # the thread counts that this machine has
best() { # cones and threads with the lowest mean time in a sweep and only optimal runs; optional filter on the cones
    awk -F, -v f="${2:-.}" 'NR > 1 && $2 ~ f { k = $2 " " $3; s[k] += $5; c[k]++; if ($7 != "OPTIMAL") bad[k] = 1 }
        END { for (k in s) if (!(k in bad)) print s[k] / c[k], k }' "$OUT/sweep_mosek_$1.csv" | sort -g | head -1
}
form() { [ "$1" = soc ] && echo --soc || true; }
rescaled() { # result, period of the sweep, cones, options
    local cones th; read -r _ cones th < <(best "$2" "$3")
    mkdir -p "$OUT/$1"; jl bench/mosek_rescaled.jl "$OUT/$1/results.csv" "$th" $(form "$cones") "${@:4}"
    mv "$OUT/$1/results.csv" "$OUT/$1.csv"
}
original() { # result, script, period of the sweep, options
    local th; read -r _ _ th < <(best "$3" power)
    mkdir -p "$OUT/$1"; jl "$2" --lambda_bo 1 --lambda_impact 1 --lambda_risk 1e-7 --b 1.5 --solver mosek --threads "$th" \
        --csv_result_path "$OUT/$1/results.csv" "${@:4}" ${DATES:+--dates $DATES}
    mv "$OUT/$1/results.csv" "$OUT/$1.csv"
}
OURS=$(upto 1 2 4 6 8 12 16 24 32 48)

[ $# -gt 0 ] || set -- ours sweep rescaled original variants warm
for step in "$@"; do
    case $step in
    ours)
        jl bench/times.jl "$OUT/aps_multi.csv" "$OURS" 5 --T 10 $DATES
        jl bench/times.jl "$OUT/aps_single.csv" 1 5 $DATES
        jl bench/times.jl "$OUT/aps_single_ipm.csv" "$OURS" 5 --ipm $DATES ;;
    sweep)
        jl bench/mosek_sweep.jl "$OUT/sweep_mosek_single.csv" "$(upto 1 2 4 8 16 32 48)" 3 $TWO
        jl bench/mosek_sweep.jl "$OUT/sweep_mosek_multi.csv" "$(upto 2 4 8 16 32 48)" 1 --T 10 $TWO ;;
    rescaled)
        rescaled mosek_rescaled_single single . $DATES
        rescaled mosek_rescaled_multi multi . --T 10 $DATES ;;
    original)
        original mosek_original_single bench/jump_model_single_period.jl single
        original mosek_original_multi bench/jump_model_multi_period.jl multi --T 10 ;;
    variants)
        for v in "T3 --T 3" "T10_risk1e5 --T 10 --lambda_risk 1e-5" "T10_risk1e3 --T 10 --lambda_risk 1e-3" "T20 --T 20"; do
            read -r tag options <<< "$v"
            jl bench/times.jl "$OUT/aps_$tag.csv" "$OURS" 5 $options $TWO
            for cones in soc power; do rescaled "mosek_rescaled_${tag}_$cones" multi $cones $options $TWO; done  # either can fail
        done ;;
    warm) jl bench/warm.jl "$OUT/aps_warm.csv" 5 $DATES ;;
    *) echo "unknown step $step" >&2; exit 2 ;;
    esac
done
