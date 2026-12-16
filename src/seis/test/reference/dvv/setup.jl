# Makes the pinned Julia project of SeisDvv.jl that seis.test.reference.dvv
# runs: SeisDvv.jl and SeisNoise.jl at the commits seis was tested with,
# their dependencies, and NPZ.jl.
#
# Usage: julia setup.jl <project directory>
# then set SEIS_SEISDVV_PROJECT to that directory.

using Pkg
Pkg.activate(ARGS[1])
Pkg.add([
    PackageSpec(url="https://github.com/tclements/SeisNoise.jl",
                rev="a8c5aa1b8d86f738fd13c0591ef15e660e23bdb0"),
    PackageSpec(url="https://github.com/tclements/SeisDvv.jl",
                rev="0f8fa8fb79e4c82f81de94305fa327bc79470a97"),
    PackageSpec(name="NPZ"),
])
Pkg.precompile()
