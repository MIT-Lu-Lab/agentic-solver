#!/usr/bin/env bash
# Reproduces the main table: downloads, builds, tests, runs all solvers one at a time, checks every output, writes results/.
# Usage: bench/reproduce.sh              all networks, 1 thread and all cores (about two days: slow baselines run up to LIMIT)
#        QUICK=1 bench/reproduce.sh    our solver and tap-b, development networks, 1 repeat (about 20 minutes)
# Environment: BOOST_INC (Boost headers for the TAsK baseline), REPS (5), LIMIT (900 s; the five small networks always 60 s), RAM_GB, EXCLUSIVE_NODE=true.
# Results of an interrupted run are kept in out/bench/repro_*.jsonl and are not run again.
set -euo pipefail
cd "$(dirname "$0")/.."
cpus=$(taskset -cp $$ | sed 's/.*: //')
last=$(python3 -c "import os; print(max(os.sched_getaffinity(0)))")
n=$(nproc)
data/fetch.sh all
make
bench/baselines/build.sh
tests/run.sh
mkdir -p out/bench
raw1=out/bench/repro_1.jsonl rawn=out/bench/repro_n.jsonl
if [ -n "${QUICK:-}" ]; then
  nets=SiouxFalls,Anaheim,Barcelona,Winnipeg,ChicagoSketch,ChicagoRegional one=tap,tap-b many=tap,tap-b reps=1
else
  nets=$(tail -n +2 data/instances.tsv | cut -f1 | paste -sd,) reps=${REPS:-5}
  one=tap,tap-b,tap-b-pool,opentnm-greedy-ipow,opentnm-itapas,opentnm-igp-ipow,task-tapas,task-bstep,bfw-task,bfw-tapb
  many=tap,tap-b,tap-b-pool,bfw-tapb
fi
small=SiouxFalls,Anaheim,Barcelona,Winnipeg,ChicagoSketch large=${nets#"$small,"}
for set in "$small 60" "$large ${LIMIT:-900}"; do
  read -r names limit <<< "$set"
  python3 bench/bench.py --out $raw1 --cpus "$last" --threads 1 --instances "$names" --solvers $one --reps "$reps" --limit "$limit"
  python3 bench/bench.py --out $rawn --cpus "$cpus" --threads "$n" --instances "$names" --solvers $many --reps "$reps" --limit "$limit"
done
python3 bench/collect.py --table $raw1 $rawn
if [ -z "${QUICK:-}" ]; then
  python3 bench/collect.py $raw1 $rawn
  python3 bench/summarize.py .
fi
