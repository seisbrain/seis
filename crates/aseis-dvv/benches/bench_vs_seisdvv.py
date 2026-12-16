"""
Wall time of the dv/v measurements of aseis against SeisDvv.jl, on 1000
current traces of 4000 samples (a coda of 200 s at 20 Hz, measured from 20
to 180 s).

SeisDvv.jl runs through `aseis.reference.dvv` (set ``ASEIS_SEISDVV_PROJECT``
and ``ASEIS_JULIA``) on one Julia thread, its loop over current traces
being serial: each job first runs on one current trace, which compiles it,
and the time is the mean of full runs after that, so compilation and Julia's
start are excluded. aseis is timed in a fresh interpreter with
``RAYON_NUM_THREADS=1`` and with all threads, best of 3, the call only (no
data preparation).

Usage: python crates/aseis-dvv/benches/bench_vs_seisdvv.py [n_traces]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

import aseis.reference.dvv as ref
from aseis import testing

N = 1000
FS = 20.0

CASES = {
    "stretching": dict(freqmin=0.5, freqmax=2.0, max_dvv=0.02, n_stretch=101),
    "mwcs": dict(
        window_length=10.0,
        window_step=5.0,
        freqmin=0.5,
        freqmax=2.0,
        min_coherence=0.0,
        max_delay_error=np.inf,
        max_dvv=np.inf,
    ),
    "wcc": dict(window_length=10.0, window_step=5.0),
    "dtw": dict(max_dvv=0.02),
}

TIMER = """
import json, sys, time
import numpy as np
import aseis.waveform as wf
from aseis import testing
n, method, params = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
params = {k: (np.inf if v == "inf" else v) for k, v in params.items()}
ref, cur = testing.make_dvv_pair(dvv=np.linspace(-0.01, 0.01, n), noise=0.2,
                                 duration=199.95, seed=1)
r, c = ref.data, np.array([t.data for t in cur])
f = getattr(wf, method + "_arrays")
best = np.inf
for _ in range(3):
    t0 = time.perf_counter()
    f(r, c, 20.0, lag_window=(20.0, 180.0), **params)
    best = min(best, time.perf_counter() - t0)
print(best)
"""


def aseis_time(method, params, threads):
    env = dict(os.environ)
    env.pop("RAYON_NUM_THREADS", None)
    if threads:
        env["RAYON_NUM_THREADS"] = str(threads)
    text = json.dumps({k: ("inf" if v == np.inf else v) for k, v in params.items()})
    out = subprocess.run(
        [sys.executable, "-c", TIMER, str(N), method, text],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout)


def main():
    global N
    if len(sys.argv) > 1:
        N = int(sys.argv[1])
    reference, current = testing.make_dvv_pair(
        dvv=np.linspace(-0.01, 0.01, N), noise=0.2, duration=199.95, seed=1
    )
    r = reference.data
    c = np.array([t.data for t in current])
    assert c.shape == (N, 4000), c.shape
    jobs = [
        dict(
            method=m,
            reference=r,
            current=c,
            sampling_rate=FS,
            start_lag=0.0,
            params=dict(lag_window=(20.0, 180.0), **p),
        )
        for m, p in CASES.items()
    ]
    julia = ref.run(jobs, repeat=1)
    print(f"{N} current traces of {c.shape[1]} samples, {os.cpu_count()} CPUs\n")
    print("| Method | SeisDvv.jl (s) | aseis, 1 thread (s) | aseis, all threads (s) |")
    print("|---|---|---|---|")
    for (method, params), theirs in zip(CASES.items(), julia, strict=True):
        one = aseis_time(method, params, 1)
        every = aseis_time(method, params, None)
        print(
            f"| {method} | {theirs['elapsed']:.2f} | {one:.3f} | {every:.3f} |"
        )


if __name__ == "__main__":
    main()
