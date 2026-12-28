#!/usr/bin/env bash
# Solve the development networks and verify every solution with the independent checker.
# Usage: tests/check_dev.sh RG THREADS [NAME...]
set -uo pipefail
cd "$(dirname "$0")/.."
rg=${1:-1e-10} thr=${2:-1}; shift 2 || true
data=third_party/TransportationNetworks tmp=${TAP_TMP:-out}; mkdir -p "$tmp"; bad=0
sha256sum --quiet -c checker/SHA256 || exit 1
while IFS=$'\t' read -r name split net trips toll dist ref _; do
  [ "$split" = dev ] || continue
  [ $# -eq 0 ] || [[ " $* " == *" $name "* ]] || continue
  f=$tmp/$name.$$.bin
  line=$("${TAP:-bin/tap}" "$data/$net" "$data/$trips" --toll "$toll" --dist "$dist" --rg "$rg" --threads "$thr" --out "$f")
  out=$(python3 checker/check.py "$data/$net" "$data/$trips" "$f" --toll "$toll" --dist "$dist" --rg "$rg" ${ref:+--ref-obj $ref --obj-tol 1e-8} --json) || bad=1
  python3 - "$name" "$line" "$out" <<'PY'
import json, sys
n, r, c = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
print(f"{n:16} {'PASS' if c['pass'] else 'FAIL'}  time {r['time_s']:.4f}s it {r['iterations']}  RG solver {r['rg']:.2e} checker {c.get('rg', float('nan')):.2e}"
      f"  objective {c.get('objective', float('nan')):.8f} rel.diff {c.get('obj_rel_diff', float('nan')):+.1e}  conservation {c.get('primal_res', float('nan')):.1e}"
      f"  {'; '.join(c['reasons'])}")
PY
  rm -f "$f"
done < data/instances.tsv
exit $bad
