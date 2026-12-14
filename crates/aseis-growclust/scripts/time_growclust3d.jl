# usage: julia --project=P -t N time_growclust3d.jl driver.jl run.inp reps
# Runs the GrowClust3D driver `reps` times in one session, each in a fresh
# module, and prints the wall time of each run (run 1 includes compilation).
driver, inp, reps = ARGS[1], ARGS[2], parse(Int, ARGS[3])
empty!(ARGS); push!(ARGS, inp)
for r in 1:reps
    m = Module(Symbol("Run$r"))
    t = @elapsed Base.include(m, driver)
    println(stderr, "JLRUN $r $t")
    GC.gc()
end
