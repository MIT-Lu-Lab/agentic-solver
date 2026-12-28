#!/usr/bin/env bash
# All tests: checker, solver on random networks, solver on the development networks at RG 1e-10 (1 and 2 threads).
# The groups are independent and run at the same time on up to 4 cores. Needs `make` and `data/fetch.sh data`.
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-$PWD/out} OMP_NUM_THREADS=1
mkdir -p out/test
data=third_party/TransportationNetworks
group() { local name=$1; shift; "$@" > "out/test/$name.log" 2>&1; echo $? > "out/test/$name.exit"; }
sha256sum --quiet -c checker/SHA256 || { echo "checker/check.py was changed"; exit 1; }
group checker python3 checker/test_checker.py $data &
group random env JOBS=2 python3 tests/random_networks.py 1 "${RANDOM_NETWORKS:-60}" &
group dev1 env TAP_TMP=out/test/a tests/check_dev.sh 1e-10 1 &
group dev2 env TAP_TMP=out/test/b tests/check_dev.sh 1e-10 2 &
wait
bad=0
for g in checker random dev1 dev2; do
  e=$(cat out/test/$g.exit); echo "== $g: $([ "$e" = 0 ] && echo ok || echo FAILED)"; tail -n "$([ "$e" = 0 ] && echo 7 || echo 40)" out/test/$g.log
  [ "$e" = 0 ] || bad=1
done
[ $bad = 0 ] && echo "ALL TESTS PASS" || echo "SOME TESTS FAILED"
exit $bad
