#!/usr/bin/env bash
# Downloads datasets and baseline sources at pinned commits into third_party/ (not committed).
# Usage: data/fetch.sh [data|baselines|all]. Set TNTP_STORE to keep the files on another disk.
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:-all}
if [ ! -e third_party ]; then
  if [ -n "${TNTP_STORE:-}" ]; then mkdir -p "$TNTP_STORE/third_party" && ln -s "$TNTP_STORE/third_party" third_party
  else mkdir -p third_party; fi
fi
get() {   # name url commit [sparse patterns...]
  local dir=third_party/$1 url=$2 rev=$3; shift 3
  if [ ! -d "$dir/.git" ]; then
    git init -q "$dir" && git -C "$dir" remote add origin "$url"
    if [ $# -gt 0 ]; then git -C "$dir" sparse-checkout set --no-cone "$@"; fi
    git -C "$dir" fetch -q --depth 1 --filter=blob:none origin "$rev"
    git -C "$dir" checkout -q FETCH_HEAD
  fi
  [ "$(git -C "$dir" rev-parse HEAD)" = "$rev" ] || { echo "$dir is not at $rev" >&2; exit 1; }
  echo "$dir $rev"
}
if [ "$what" != baselines ]; then
  get TransportationNetworks https://github.com/bstabler/TransportationNetworks d1639b4ef218c17928ba573e806ddf8ba5e7ae6d
  sydney=third_party/TransportationNetworks/Sydney
  [ -e $sydney/Sydney_trips.tntp ] || python3 -m zipfile -e $sydney/Sydney_trips.tntp.zip $sydney
fi
if [ "$what" != data ]; then
  get tap-b https://github.com/spartalab/tap-b 040135a20c771fbb84766df6a97cff981fa5df4b
  get tap-b-pool https://github.com/spartalab/tap-b 757ed5e8b8c4d4e305947b48fd981e1e86e671a9 "/src/" "/include/" "/Makefile" "/README.md"
  get open-TNM https://github.com/junxie016/open-TNM a1d4be79c2c79636b32867d3b3cf2220c1c31029 \
    '/README.md' '/iTAPAS/README*' '/iTAPAS/Source/**/*.cpp' '/iTAPAS/Source/**/*.h' \
    '/Greedy/README*' '/Greedy/Source/**/*.cpp' '/Greedy/Source/**/*.h' '/CBCP/README*' '/CBCP/Source/**/*.cpp' '/CBCP/Source/**/*.h'
  get TAsK https://github.com/olga-perederieieva/TAsK f739cc3c9ae20b2b04ac2b715bd206bed43acfcf '/*' '!/vendor/Docs'
fi
