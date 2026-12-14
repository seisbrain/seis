#!/usr/bin/env bash
# Build the original Fortran/C programs (the reference implementations that
# the Rust rewrites are tested against) into build/reference/aseis/bin.
#
# Needs cmake, gfortran and a C compiler. HypoDD is downloaded from its
# upstream repository at build time and is never redistributed.
#
#   scripts/build_reference.sh
#   export ASEIS_BIN_DIR="$PWD/build/reference/aseis/bin"
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cmake -S "$root" -B "$root/build/reference/cmake" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DASEIS_HYPODD="${ASEIS_HYPODD:-ON}" \
  -DCMAKE_INSTALL_PREFIX="$root/build/reference"
cmake --build "$root/build/reference/cmake" --parallel
cmake --install "$root/build/reference/cmake"
echo "export ASEIS_BIN_DIR=$root/build/reference/aseis/bin"
