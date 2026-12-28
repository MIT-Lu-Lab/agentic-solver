#!/bin/bash
# build.sh: builds every baseline from scratch. Reads third_party/ (never modifies it), writes only to
# out/baselines/{build,bin}. Needs gcc/g++, patch and the Boost headers (tokenizer, foreach; for TAsK only).
# Environment: BOOST_INC = Boost include directory if the headers are not in /usr/include, CPUS = CPU list for compiling, FLAGS / SUFFIX = other
# optimisation flags and the binary suffix to use for them (run.sh picks them with BENCH_BUILD=SUFFIX).
set -euo pipefail
R=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
H=$R/bench/baselines
SRC=$R/third_party
OUT=$R/out/baselines
# Default flags: the faster of the authors' flags and -O3 -march=native on ChicagoSketch / ChicagoRegional.
TASK_FLAGS=${TASK_FLAGS:-${FLAGS:--O3}}   # TAsK: the author's -O3 is 2-6 % faster than -O3 -march=native
FLAGS=${FLAGS:--O3 -march=native}         # tap-b: 6 % faster than the authors' -O2; open-TNM: no authors' flags
SUFFIX=${SUFFIX:-}
export BOOST_INC=${BOOST_INC:-/usr/include}
W=${OUT:?}/build$SUFFIX
BIN=$OUT/bin
rm -rf -- "${W:?}"
mkdir -p "$W" "$BIN"
[ -n "${CPUS:-}" ] && taskset -cp "$CPUS" $$ > /dev/null

copy() { # copy NAME: sources and headers, CRLF -> LF
  mkdir -p "$W/$1/src" "$W/$1/include"
  for f in "$SRC/$1"/src/*.c "$SRC/$1"/include/*.h; do tr -d '\r' < "$f" > "$W/$1/${f#"$SRC/$1/"}"; done
}
apply() { patch -s -p1 -d "$1" < "$H/patches/$2.patch"; }

# tap-b (Algorithm B, master) and its parallel-pool branch. PARALLELISM is the authors' switch.
# -fcommon: the pool branch defines globals in headers, which gcc >= 10 rejects by default.
tapb() { # tapb SOURCE OUTPUT EXTRA_FLAGS [replacement for main.c]
  local files
  files=$(ls "$W/$1"/src/*.c)
  [ -n "${4:-}" ] && files="$(ls "$W/$1"/src/*.c | grep -v '/main\.c$') $4"
  # shellcheck disable=SC2086
  gcc -std=gnu99 -fcommon -w -pthread $FLAGS $3 -I"$W/$1/include" -I"$H/common" $files "$H/common/bench.c" -lm -o "$BIN/$2$SUFFIX"
}
for s in tap-b tap-b-pool; do
  copy $s
  apply "$W/$s" $s
  tapb $s $s-serial -UPARALLELISM
  tapb $s $s-par -DPARALLELISM=1
done
tapb tap-b tap-b-bfw-serial -UPARALLELISM "$H/bfw_tapb.c"
tapb tap-b tap-b-bfw-par -DPARALLELISM=1 "$H/bfw_tapb.c"

# open-TNM (written for Visual C++ on Windows). gnu++98: old functional adapters; "or" is used as a name.
gcc $FLAGS -c "$H/common/bench.c" -I"$H/common" -o "$W/bench.o"
# -ipow variants: integer powers in the link cost by multiplication, see open-tnm/bpr_pow.h
for x in "Greedy greedy ALG_GREEDY" "Greedy greedy-ipow ALG_GREEDY -DINT_POWER" "iTAPAS itapas ALG_ITAPAS" \
         "CBCP igp ALG_IGP" "CBCP igp-ipow ALG_IGP -DINT_POWER"; do
  read -r dir name alg def <<< "$x"
  D=$W/open-TNM/$dir
  rm -rf -- "${D:?}"
  bash "$H/open-tnm/normalise.sh" "$SRC/open-TNM/$dir/Source/TNA/TNA" "$D"
  apply "$D" "open-tnm-$dir"
  g++ -std=gnu++98 -fno-operator-names -w $FLAGS -D"$alg" $def -I"$H/open-tnm" -I"$H/open-tnm/compat" -I"$H/common" -I"$D/header" \
    "$D"/TNM_{Algorithm,Net,utility}.cpp "$H"/open-tnm/{driver,enum_io}.cpp "$W/bench.o" -o "$BIN/opentnm-$name$SUFFIX"
done

# TAsK, double precision (USE_EXTENDED_PRECISION off)
if [ -f "$BOOST_INC/boost/tokenizer.hpp" ]; then
  D=$W/TAsK
  mkdir -p "$D/obj"
  cp "$SRC"/TAsK/src/*.cpp "$SRC"/TAsK/src/*.h "$D/"
  apply "$D" task
  export D H TASK_FLAGS
  (cd "$D" && ls -- *.cpp) | xargs -P "$(nproc)" -I{} sh -c \
    'g++ -std=gnu++98 -w $TASK_FLAGS -idirafter "$BOOST_INC" -I"$H/common" -c "$D/{}" -o "$D/obj/{}.o"'
  g++ $TASK_FLAGS "$D"/obj/*.o "$W/bench.o" -o "$BIN/task$SUFFIX"
else
  echo "TAsK skipped: no Boost headers in BOOST_INC=$BOOST_INC" >&2
fi
echo "baselines built in $BIN (flags: $FLAGS; TAsK: $TASK_FLAGS)"
