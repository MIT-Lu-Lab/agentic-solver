#!/usr/bin/env bash
# Fetch the benchmark suite (contains the TinyMPC sources used as baseline) at a pinned commit.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=https://github.com/RoboticExplorationLab/mcu-solver-benchmarks.git
COMMIT=dfa77a5c86e4c86226b928f02732f625b16e263b
DIR=third_party/mcu-solver-benchmarks
if [ ! -d "$DIR/.git" ]; then
  mkdir -p third_party
  git clone "$REPO" "$DIR"
fi
git -C "$DIR" checkout -q "$COMMIT"
echo "benchmark suite at $(git -C "$DIR" rev-parse HEAD)"
