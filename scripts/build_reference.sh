#!/usr/bin/env bash
# Build the original Fortran/C programs (the reference implementations that
# the Rust rewrites are tested against) into build/reference/seis/bin.
#
# Needs cmake, Ninja, make, gfortran and a C compiler. HypoDD is downloaded from its
# upstream repository at build time and is never redistributed; ISOLA's
# Fortran release is downloaded from Zenodo (MD5 checked), CLUSTER2000
# from the USGS, VELEST from ETH Zurich and SPECFEM2D from GitHub (SHA-256
# checked).
#
#   scripts/build_reference.sh
#   export SEIS_BIN_DIR="$PWD/build/reference/seis/bin"
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cmake -S "$root" -B "$root/build/reference/cmake" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSEIS_HYPODD="${SEIS_HYPODD:-ON}" \
  -DSEIS_QSEIS="${SEIS_QSEIS:-ON}" \
  -DSEIS_ISOLA="${SEIS_ISOLA:-ON}" \
  -DSEIS_CLUSTER2000="${SEIS_CLUSTER2000:-ON}" \
  -DSEIS_VELEST="${SEIS_VELEST:-ON}" \
  -DSEIS_SPECFEM2D="${SEIS_SPECFEM2D:-ON}" \
  -DCMAKE_INSTALL_PREFIX="$root/build/reference"
cmake --build "$root/build/reference/cmake" --parallel
cmake --install "$root/build/reference/cmake"
# REAL's demo picks (central Italy, 2016-10-14), pinned by commit and
# sha256, for the REAL oracle tests: not vendored (4.7 MB of data).
real_demo="$root/build/reference/real-demo"
real_url="https://raw.githubusercontent.com/Dal-mzhang/REAL/6435ace552d1efe72e633e8f82a5f9d8467f1049/demo_real"
mkdir -p "$real_demo"
while read -r sum path; do
  out="$real_demo/$(basename "$path")"
  if ! echo "$sum  $out" | sha256sum --check --status 2>/dev/null; then
    curl -fsSL "$real_url/$path" -o "$out.part"
    echo "$sum  $out.part" | sha256sum --check --quiet
    mv "$out.part" "$out"
  fi
done <<'PINS'
5e57e33fb9fa34eb168940dafd191e11b56082ade6905d35c67912e8142f3c6f Pick/20161014.zip
42d3239e9a3c8163e9cf6f429ab2a1b9e357011ab2fbd4f3f0b236a7cabf55b4 Pick_PhaseNet/results/picks.csv
PINS
# Optional: the original PyOcto (from PyPI, compiled locally) for the oracle tests
# (pytest --oracle, which also needs filterpicker==1.1.0).
if [ "${SEIS_PYOCTO:-0}" = 1 ]; then python -m pip install "pyocto==0.2.2"; fi
echo "export SEIS_BIN_DIR=$root/build/reference/seis/bin"
