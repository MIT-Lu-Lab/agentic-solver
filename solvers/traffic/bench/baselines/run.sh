#!/bin/bash
# run.sh SOLVER INSTANCE THREADS TIME_LIMIT_S OUTDIR   -> one JSON line per target (see run.py)
exec python3 "$(dirname "$(readlink -f "$0")")/run.py" "$@"
