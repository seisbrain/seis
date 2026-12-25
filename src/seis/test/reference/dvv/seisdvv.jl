# Runs SeisDvv.jl on the jobs that seis.test.reference.dvv writes: one
# directory per job holding method.txt, params.txt ("name value" lines),
# input_reference.npy, input_current.npy (rows: current traces),
# input_lag.npy (the lag of each sample) and input_segments.npy (rows:
# first sample, 0-based, and length). Writes the outputs of each current
# trace as <name>.npy into the job's directory.
#
# Usage: julia --project=<SeisDvv project> seisdvv.jl <jobs directory> [repeat]
# With repeat > 0, each job first runs on its first current trace (which
# compiles it), then `repeat` times in full; elapsed.npy holds the mean wall
# time (s) of the full runs, without compilation.

using SeisDvv
using SeisDvv: GLM, DataFrames
using NPZ
using Statistics

function read_params(path)
    p = Dict{String,String}()
    for line in eachline(path)
        isempty(strip(line)) && continue
        k, v = split(line, limit=2)
        p[k] = strip(v)
    end
    return p
end

num(p, k) = parse(Float64, p[k])
int(p, k) = parse(Int, p[k])

# The 1-based sample indices of each segment.
ranges(seg) = [(seg[k, 1] + 1):(seg[k, 1] + seg[k, 2]) for k in 1:size(seg, 1)]

function stretching_job(ref, cur, lag, seg, p)
    window = reduce(vcat, collect.(ranges(seg)))
    dvv, cc, cdp, eps, err, allC = SeisDvv.stretching(ref, cur, lag, window,
        num(p, "frequency_min"), num(p, "frequency_max"); dvmin=-num(p, "max_dvv"),
        dvmax=num(p, "max_dvv"), ntrial=int(p, "n_stretch"))
    return Dict("dvv" => dvv / 100, "dvv_error" => err / 100, "cc" => cc)
end

# MWCS on each segment (with one sample more at its end, so that SeisDvv
# places its windows as seis does), then the regression over all.
function mwcs_job(ref, cur, lag, seg, p)
    fs = num(p, "sampling_rate")
    t, d, e, c = Float64[], Float64[], Float64[], Float64[]
    for r in ranges(seg)
        rr = first(r):(last(r) + 1)
        ta, dt, err, coh = SeisDvv.mwcs(ref[rr], cur[rr], num(p, "frequency_min"),
            num(p, "frequency_max"), fs, lag[first(r)], num(p, "window_length"),
            num(p, "window_step"), int(p, "smoothing_half_window"))
        append!(t, ta); append!(d, dt); append!(e, err); append!(c, coh)
    end
    lo, hi = num(p, "min_lag"), num(p, "max_lag")
    sides = Dict("causal" => "right", "acausal" => "left", "both" => "both")[p["side"]]
    m, em, a, ea, m0, em0 = SeisDvv.mwcs_dvv(t, d, e, c, "static", 0.0, 1.0, lo,
        hi - lo, sides; min_coh=0.0, max_err=1e300, max_dt=1e300)
    return Dict("dvv" => -m, "dvv_error" => em, "intercept" => a,
        "window_lag" => t, "delay" => d, "delay_error" => e, "window_coherence" => c)
end

# WCC delays on each segment (one sample more at its end, as for MWCS),
# then the regression over all.
function wcc_job(ref, cur, lag, seg, p)
    fs = num(p, "sampling_rate")
    t, d, c = Float64[], Float64[], Float64[]
    for r in ranges(seg)
        window = collect(first(r):(last(r) + 1))
        ta, dt, ccmax = SeisDvv.wcc_dt(ref, cur, lag, window, fs,
            num(p, "window_length"), num(p, "window_step"))
        append!(t, ta); append!(d, vec(dt)); append!(c, vec(ccmax))
    end
    dvv, err, a, ea, dvv0, err0 = SeisDvv.dvv_lstsq(t, d)
    return Dict("dvv" => dvv / 100, "dvv_error" => err / 100, "intercept" => -a / 100,
        "window_lag" => t, "delay" => d)
end

# DTW on each segment, then the regression of every sample's shift.
function dtw_job(ref, cur, lag, seg, p)
    fs = num(p, "sampling_rate")
    t, s = Float64[], Float64[]
    for r in ranges(seg)
        window = collect(r)
        st, stbar, dist, err = SeisDvv.dtwdt(ref, cur, lag, window, fs;
            maxLag=int(p, "max_shift"), b=int(p, "b"), direction=1)
        append!(t, lag[window]); append!(s, st)
    end
    dvv, err, a, ea, dvv0, err0 = SeisDvv.dvv_lstsq(t, s)
    return Dict("dvv" => dvv / 100, "dvv_error" => err / 100, "intercept" => -a / 100,
        "lag" => t, "shift" => s)
end

const METHODS = Dict("stretching" => stretching_job, "mwcs" => mwcs_job,
    "wcc" => wcc_job, "dtw" => dtw_job)

# Every current trace of a job: outputs stacked by row (hcat makes a matrix
# of one trace's scalar too, where reduce(hcat, ...) would return the scalar).
function run_job(f, ref, cur, lag, seg, p)
    outs = [f(ref, cur[k, :], lag, seg, p) for k in 1:size(cur, 1)]
    return Dict(k => permutedims(hcat([o[k] for o in outs]...)) for k in keys(outs[1]))
end

function main()
    root = ARGS[1]
    repeat = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 0
    for job in sort(readdir(root))
        dir = joinpath(root, job)
        isdir(dir) || continue
        method = strip(read(joinpath(dir, "method.txt"), String))
        p = read_params(joinpath(dir, "params.txt"))
        ref = Vector{Float64}(npzread(joinpath(dir, "input_reference.npy")))
        cur = Matrix{Float64}(npzread(joinpath(dir, "input_current.npy")))
        lag = Vector{Float64}(npzread(joinpath(dir, "input_lag.npy")))
        seg = Matrix{Int}(npzread(joinpath(dir, "input_segments.npy")))
        f = METHODS[method]
        if repeat > 0
            # Compile on the first trace, then time the whole job.
            run_job(f, ref, cur[1:1, :], lag, seg, p)
            out = nothing
            elapsed = @elapsed for _ in 1:repeat
                out = run_job(f, ref, cur, lag, seg, p)
            end
            npzwrite(joinpath(dir, "elapsed.npy"), [elapsed / repeat])
        else
            out = run_job(f, ref, cur, lag, seg, p)
        end
        for (k, v) in out
            npzwrite(joinpath(dir, "$k.npy"), Matrix{Float64}(v))
        end
    end
end

main()
