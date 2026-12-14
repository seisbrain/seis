#!/usr/bin/env bash
# Create the Julia project that runs the vendored GrowClust3D.jl as a test
# oracle, with the package versions pinned by the Project.toml and
# Manifest.toml next to this script (Julia 1.10). The project lives outside
# the source tree (default: build/growclust3d-julia at the repository root);
# packages go to the Julia depot, nothing is installed into the repository.
#
#   crates/aseis-growclust/tests/data/growclust3d/setup_julia.sh [project-dir]
#
# Point the tests at another directory with ASEIS_GROWCLUST3D_PROJECT and at
# another Julia with ASEIS_JULIA.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../../../.." && pwd)"
project="${1:-${ASEIS_GROWCLUST3D_PROJECT:-$root/build/growclust3d-julia}}"
julia="${ASEIS_JULIA:-$(command -v julia || echo "$HOME/.juliaup/bin/julia")}"
mkdir -p "$project"
cp "$here/Project.toml" "$project/Project.toml"
# The pinned manifest names the vendored package by a relative path; point
# it at this checkout.
sed "s|^path = \".*growclust3d\"$|path = \"$root/vendor/growclust3d\"|" \
    "$here/Manifest.toml" > "$project/Manifest.toml"
"$julia" --project="$project" --startup-file=no -e "
using Pkg
VERSION >= v\"1.10\" && VERSION < v\"1.11\" ||
    @warn \"the manifest was resolved with Julia 1.10; this is \$VERSION\"
Pkg.instantiate()
Pkg.precompile()
using GrowClust3D
println(\"GrowClust3D ready in $project\")
"
