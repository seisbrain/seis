#!/usr/bin/env bash
# Build the original Fortran/C programs (the reference implementations that
# the Rust rewrites are tested against) into build/reference/seis/bin.
#
# Needs cmake, gfortran and a C compiler. HypoDD is downloaded from its
# upstream repository at build time and is never redistributed; ISOLA's
# Fortran release is downloaded from Zenodo (MD5 checked).
#
#   scripts/build_reference.sh
#   export SEIS_BIN_DIR="$PWD/build/reference/seis/bin"
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cmake -S "$root" -B "$root/build/reference/cmake" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSEIS_HYPODD="${SEIS_HYPODD:-ON}" \
  -DSEIS_ISOLA="${SEIS_ISOLA:-ON}" \
  -DCMAKE_INSTALL_PREFIX="$root/build/reference"
cmake --build "$root/build/reference/cmake" --parallel
cmake --install "$root/build/reference/cmake"
# Optional: the original PyOcto (from PyPI, compiled locally) for the oracle tests
# (pytest --oracle, which also needs filterpicker==1.1.0).
if [ "${SEIS_PYOCTO:-0}" = 1 ]; then python -m pip install "pyocto==0.2.2"; fi
echo "export SEIS_BIN_DIR=$root/build/reference/seis/bin"
