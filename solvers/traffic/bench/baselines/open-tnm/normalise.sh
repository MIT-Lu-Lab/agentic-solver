#!/bin/bash
# normalise.sh SRC DST: mechanical, content-neutral conversion of one open-TNM solution to Linux/GCC:
#   - CRLF -> LF, backslashes in #include paths -> slashes
#   - "long double" -> "double": on the authors' compiler (MSVC) long double IS a 64-bit double;
#     on x86 Linux it would be 80-bit x87 arithmetic, much slower than what the authors ran.
# TNM.cpp (DllMain) and TNM_EnumIO.cpp (needs tnm_enum.io, which is not in the repository) are not used.
set -euo pipefail
src=$1; dst=$2
mkdir -p "$dst/header"
for f in TNM_Algorithm.cpp TNM_Net.cpp TNM_utility.cpp header/*.h; do
  for g in "$src"/$f; do
    rel=${g#"$src"/}
    tr -d '\r' < "$g" | sed -E '/^[[:space:]]*#[[:space:]]*include/ s#\\#/#g; s/long double/double/g' > "$dst/$rel"
  done
done
