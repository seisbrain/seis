"""
Wall time of the dv/v measurements of seis against SeisDvv.jl, on 1000
current traces of 4000 samples (200 s at 20 Hz, measured from 20 to 180 s).

SeisDvv.jl runs through `seis.test.reference.dvv` (set ``SEIS_SEISDVV_PROJECT``
and ``SEIS_JULIA``) on one Julia thread, its loop over current traces
being serial: each job first runs on one current trace, which compiles it,
and the time is the mean of full runs after that, so compilation and Julia's
start are excluded. seis is timed in a fresh interpreter with
``RAYON_NUM_THREADS=1`` and with all threads, best of 3, the call only (no
data preparation).

Usage: python crates/seis-dvv/benches/bench_vs_seisdvv.py [n_traces]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

import seis.test.reference.dvv as ref
from seis import examples

# The parameters of `seis benchmark --program dvv`.
from seis.benchmark._programs.dvv import PARAMS as CASES

N = 1000
FS = 20.0

TIMER = """
import json, sys, time
import numpy as np
from seis import dvv, examples
n, method, params = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
params = {k: (np.inf if v == "inf" else v) for k, v in params.items()}
ref, cur = examples.make_dvv_pair(dvv=np.linspace(-0.01, 0.01, n), noise_level=0.2,
                                 duration=199.95, seed=1)
ref, cur = (w.select(lag_time=(0, None)) for w in (ref, cur))
settings = {k: params.pop(k) for k in list(params) if k in dvv.SETTINGS}
f = getattr(dvv, method)
best = np.inf
for _ in range(3):
    t0 = time.perf_counter()
    f(ref, cur, lag_min=20.0, lag_max=180.0, **params, settings=settings)
    best = min(best, time.perf_counter() - t0)
print(best)
"""


def seis_time(method, params, threads):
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
    reference, current = examples.make_dvv_pair(
        dvv=np.linspace(-0.01, 0.01, N), noise_level=0.2, duration=199.95, seed=1
    )
    after = (0, None)  # the positive lags
    r = reference.select(lag_time=after).data[0]
    c = np.concatenate([p.data for p in current.select(lag_time=after)])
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
    print("| Method | SeisDvv.jl (s) | seis, 1 thread (s) | seis, all threads (s) |")
    print("|---|---|---|---|")
    for (method, params), theirs in zip(CASES.items(), julia, strict=True):
        one = seis_time(method, params, 1)
        every = seis_time(method, params, None)
        print(f"| {method} | {theirs['elapsed']:.2f} | {one:.3f} | {every:.3f} |")


if __name__ == "__main__":
    main()
