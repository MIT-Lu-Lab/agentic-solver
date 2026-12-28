#!/bin/bash
# Fetches the solvers at pinned versions and builds them together with the drivers.
#
#   build.sh fetch DIR          sources into DIR/src, Clarabel's wheel into DIR/wheel (needs the network)
#   build.sh build DIR BUILD    everything for the CPU of this machine into BUILD (no network needed)
#
# Needs git, CMake, GCC, Eigen 3.4 and OpenBLAS (for the acceleration of SCS):
#   EIGEN      directory that contains Eigen/Core (default: from pkg-config)
#   OPENBLAS   directory that contains libopenblas (default: from pkg-config)
#   TARGETS    kernels of BLASFEO, a build of its own for each (default: both of the list below that
#              this CPU can run); BLASFEO is used by HPIPM, PIQP and the multistage solver of DAQP
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

sources() {  # directory, tag, commit, repository
  cat <<'LIST'
osqp      v1.0.0          236713ce9a56c182ac3230d52108f952afce1523  https://github.com/osqp/osqp
qdldl     v0.1.8          138fdac58b9cd1c4137ff1b99152c8108a6cff5b  https://github.com/osqp/qdldl
blasfeo   0.1.4.3         5cb0a065895479e7dc54c1771fec48548aec0746  https://github.com/giaf/blasfeo
hpipm     0.1.4           d4b267ba322aed8343a446d552cf048a2f8cf624  https://github.com/giaf/hpipm
piqp      v0.8.2          27bfe3a9aa98c6a281ccd43f8745cc7c7bdfb442  https://github.com/PREDICT-EPFL/piqp
daqp      v0.12.1         08b456a40387969999c977dc51a6b4cbf4569deb  https://github.com/darnstrom/daqp
qpOASES   releases/3.2.2  680f18c8ef0018a120e1604b769f056e8368df97  https://github.com/coin-or/qpOASES
ecos      v2.0.10         5d3aa62ef437e41c0314b4a16427d5d06a90b7e6  https://github.com/embotech/ecos
scs       3.4.0           14a55d068a2a08f8cc78e8c5949c6f0805ef3846  https://github.com/cvxgrp/scs
qoco      v0.3.2          598de4e1aeaa9c522b3bc5bb1a56f3d7287dc14f  https://github.com/qoco-org/qoco
LIST
}
WHEEL=clarabel-0.11.1-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
WHEEL_SHA=c8c41aaa6f3f8c0f3bd9d86c3e568dcaee079562c075bd2ec9fb3a80287380ef

fetch() {
  mkdir -p "$1/src" "$1/wheel"
  sources | while read -r name tag commit url; do
    [ -d "$1/src/$name" ] || git clone -q --depth 1 --branch "$tag" "$url" "$1/src/$name"
    [ "$(git -C "$1/src/$name" rev-parse HEAD)" = "$commit" ] || { echo "$name: wrong commit"; exit 1; }
  done
  [ -f "$1/wheel/$WHEEL" ] || pip download -q --no-deps --only-binary :all: --python-version 3.9 \
    --platform manylinux2014_x86_64 -d "$1/wheel" clarabel==0.11.1
  echo "$WHEEL_SHA  $1/wheel/$WHEEL" | sha256sum -c --quiet
  python3 -m zipfile -e "$1/wheel/$WHEEL" "$1/wheel/py"
}

build() {
  local src=$1/src b=$2 flags="-O3 -march=native -DNDEBUG" jobs=${JOBS:-$(nproc)}
  local eigen=${EIGEN:-$(pkg-config --variable=includedir eigen3)}
  local openblas=${OPENBLAS:-$(pkg-config --variable=libdir openblas)}
  mkdir -p "$b/bin" "$b/src"
  exec 3>&1 > "$b/build.log" 2>&1
  tar -C "$src" -c --exclude=.git . | tar -C "$b/src" -x  # some builds write headers into their sources
  b=$(cd "$b" && pwd) src=$b/src
  lib() {  # directory of the build, sources, options: installs into $b/NAME/install
    local name=$1 from=$2; shift 2
    cmake -S "$src/$from" -B "$b/$name" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$b/$name/install" \
      -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_VERBOSE_MAKEFILE=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_C_FLAGS_RELEASE="$flags" -DCMAKE_CXX_FLAGS_RELEASE="$flags" "$@"
    cmake --build "$b/$name" -j "$jobs"
    cmake --install "$b/$name"
    echo "$name: done" >&3
  }
  plain() {  # name, options and sources relative to $src: without the solver's own makefile
    local name=$1; shift
    mkdir -p "$b/$name"
    (cd "$src" && printf '%s\n' "$@" | grep '\.c$' | xargs -P "$jobs" -I{} sh -xc \
      'gcc '"$flags $(printf '%s ' "$@" | sed 's/[^ ]*\.c //g')"' -c {} -o "$0/$(basename {} .c).o"' "$b/$name")
    ar rcs "$b/$name/lib$name.a" "$b/$name"/*.o
    echo "$name: done" >&3
  }
  driver() {  # name, source without .cpp, options
    local name=$1 from=$2; shift 2
    (set -x; g++ -std=c++17 $flags -Wall -o "$b/bin/$name" "$HERE/$from.cpp" "$@" -lm)
    echo "$name: done" >&3
  }

  # No clock, no signal handler and no printing inside of the solvers.
  lib osqp osqp -DOSQP_ENABLE_PRINTING=OFF -DOSQP_ENABLE_PROFILING=OFF -DOSQP_ENABLE_INTERRUPT=OFF \
    -DOSQP_USE_LONG=OFF -DOSQP_BUILD_SHARED_LIB=OFF -DOSQP_BUILD_DEMO_EXE=OFF \
    -DFETCHCONTENT_SOURCE_DIR_QDLDL="$src/qdldl"
  lib qpoases qpOASES -DQPOASES_BUILD_EXAMPLES=OFF -DCMAKE_CXX_FLAGS="$flags"  # it replaces the release flags
  lib qoco qoco -DENABLE_TESTING=OFF
  lib daqp daqp -DPROFILING=OFF
  lib daqp_single daqp -DPROFILING=OFF -DCMAKE_C_FLAGS=-DDAQP_SINGLE_PRECISION
  plain ecos -DCTRLC=0 -Iecos/include -Iecos/external/{amd/include,ldl/include,SuiteSparse_config} \
    $(cd "$src" && ls ecos/src/*.c ecos/external/{amd,ldl}/src/*.c)
  plain scs -DNO_TIMER -DNO_PRINTING -DCTRLC=0 -DUSE_LAPACK -fno-math-errno -Iscs/include -Iscs/linsys \
    -Iscs/linsys/external/{amd,qdldl} $(cd "$src" && ls scs/src/*.c scs/linsys/{scs_matrix,csparse,eigcg}.c \
    scs/linsys/cpu/direct/private.c scs/linsys/external/{amd,qdldl}/*.c)
  for t in $TARGETS; do
    lib blasfeo_$t blasfeo -DTARGET=X64_INTEL_$t -DBLAS_API=OFF -DBLASFEO_EXAMPLES=OFF
    lib hpipm_$t hpipm -DTARGET=AVX -DBLASFEO_PATH="$b/blasfeo_$t/install" -DHPIPM_TESTING=OFF
    lib daqp_multistage_$t daqp -DPROFILING=OFF -DDAQP_MULTISTAGE=ON \
      -DCMAKE_PREFIX_PATH="$b/blasfeo_$t/install"
  done

  driver osqp osqp -I"$b/osqp/install/include" "$b/osqp/install/lib/libosqpstatic.a"
  driver qpoases qpoases -I"$b/qpoases/install/include" "$b/qpoases/install/lib/libqpOASES.a"
  driver ecos ecos -I"$src"/ecos/include -I"$src"/ecos/external/{SuiteSparse_config,amd/include,ldl/include} \
    "$b/ecos/libecos.a"
  driver scs scs -I"$src/scs/include" "$b/scs/libscs.a" "$openblas/libopenblas.a" -lgfortran -lpthread
  driver qoco qoco -DQOCO_ALGEBRA_BACKEND_BUILTIN -I"$src"/qoco/{include,algebra,algebra/builtin} \
    -I"$src"/qoco/lib/{amd,qdldl/include} -I"$b/qoco/lib/qdldl/include" "$b/qoco/install/lib/libqocostatic.a" -ldl
  driver daqp daqp -I"$b/daqp/install/include" "$b/daqp/install/lib/libdaqpstat.a"
  driver daqp_single daqp -DDAQP_SINGLE_PRECISION -I"$b/daqp_single/install/include" \
    "$b/daqp_single/install/lib/libdaqpstat.a"
  for t in $TARGETS; do
    local blasfeo=(-I"$b/blasfeo_$t/install/include" "$b/blasfeo_$t/install/lib/libblasfeo.a")
    driver hpipm_$t hpipm -I"$b/hpipm_$t/install/include" "$b/hpipm_$t/install/lib/libhpipm.a" "${blasfeo[@]}"
    driver daqp_multistage_$t daqp_multistage -I"$b/daqp_multistage_$t/install/include" \
      "$b/daqp_multistage_$t/install/lib/libdaqpstat.a" "${blasfeo[@]}"
    driver piqp_$t piqp -DPIQP_HAS_BLASFEO -I"$src/piqp/include" -I"$eigen" "${blasfeo[@]}"
  done
  touch "$b/complete"
}

case $1 in
  fetch) fetch "$2" ;;
  build)
    if [ -z "$TARGETS" ]; then
      TARGETS=HASWELL
      grep -qm1 avx512vl /proc/cpuinfo && TARGETS="HASWELL SKYLAKE_X"
    fi
    build "$2" "$3" ;;
  *) sed -n '2,12s/^# \{0,1\}//p' "$0"; exit 1 ;;
esac
