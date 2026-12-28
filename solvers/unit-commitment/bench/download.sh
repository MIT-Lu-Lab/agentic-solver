#!/usr/bin/env bash
# Download UnitCommitment.jl benchmark instances into data/ (skips files already present).
# Usage: bench/download.sh            # everything used by the benchmark lists
#        bench/download.sh NAME...    # specific instances, e.g. matpower/case118/2017-01-01
set -u
cd "$(dirname "$0")/.."
BASE=https://axavier.org/UnitCommitment.jl/0.4/instances
if [ $# -gt 0 ]; then names=("$@"); else mapfile -t names < <(grep -hv '^#' bench/lists/*.txt | sort -u); fi
fetch() { f=data/$1.json.gz; [ -s "$f" ] && exit 0; mkdir -p "$(dirname "$f")"
  curl -fsS --retry 3 -m 300 -o "$f.tmp" "$BASE/$1.json.gz" && mv "$f.tmp" "$f" || { rm -f "$f.tmp"; echo "FAILED $1" >&2; }; }
export -f fetch; export BASE
printf '%s\n' "${names[@]}" | grep . | xargs -P 6 -I{} bash -c 'fetch {}'
