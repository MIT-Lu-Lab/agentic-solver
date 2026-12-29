#!/bin/bash
# Solves instances one after the other on the cores this shell may use and appends one RESULT line each.
#   bench/run.sh OUTPUT TIME_LIMIT [LIST...]        lists from bench/lists, default: all
# Environment: PROG (default build/ucsolve), SOLUTIONS (a folder: also writes the solutions).
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 limit=$2; shift 2
prog=${PROG:-build/ucsolve}
[[ $# -gt 0 ]] || set -- orlib tejada19 rts_gmlc ferc ca matpower
mkdir -p "$(dirname "$out")"
[[ -z ${SOLUTIONS:-} ]] || mkdir -p "$SOLUTIONS"
for list in "$@"; do
  while read -r name; do
    save=()
    [[ -z ${SOLUTIONS:-} ]] || save=(-o "$SOLUTIONS/${name//\//_}.json")
    line=$("$prog" -t 8 -l "$limit" -q "${save[@]}" "data/$name.json.gz" | grep '^RESULT') || true  # a run without a plan ends with an error, too
    echo "${line:-FAIL data/$name.json.gz}" >> "$out"
  done < "bench/lists/$list.txt"
done
