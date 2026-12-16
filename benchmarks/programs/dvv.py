"""Velocity changes (dv/v): the four methods of `seis.waveform` against
SeisDvv.jl (Julia, through ``seis.test.reference.dvv``) on the same synthetic
codas (the cases of ``crates/seis-dvv/benches/bench_vs_seisdvv.py``: 200 s
at 20 Hz, measured from 20 to 180 s).

SeisDvv.jl runs on one Julia thread (its loop over current traces is
serial). Each repetition is one job of a single Julia process; every job
first runs on one current trace, which compiles it, and the time is that
of the full run after it, measured inside Julia: Julia's start and
compilation are excluded. The first job is a further warm-up, not
recorded."""

from __future__ import annotations

import numpy as np

import seis.test.reference.dvv as reference
import seis.waveform as wf
from benchmarks.harness import Case, load_script
from seis import examples

TITLE = "dv/v"
SHORT = "SeisDvv.jl"
ORIGINAL = "SeisDvv.jl (Julia, one thread)"
RATE = 20.0
LAG_WINDOW = (20.0, 180.0)
CASES = {
    method: Case(
        "current traces", (10, 100, 1000), quick=(10,), realistic=1000, label=label
    )
    for method, label in (
        ("stretching", "stretching"),
        ("mwcs", "MWCS"),
        ("wcc", "WCC"),
        ("dtw", "DTW"),
    )
}


def _params(case):
    script = load_script("crates/seis-dvv/benches/bench_vs_seisdvv.py", "dvv_bench")
    return script.CASES[case]


def missing() -> str | None:
    if reference.julia() is None or reference.project() is None:
        return (
            f"SeisDvv.jl is not set up ({reference.PROJECT_VARIABLE}, "
            f"{reference.JULIA_VARIABLE})"
        )
    return None


def setup(case, size):
    ref, cur = examples.make_dvv_pair(
        dvv=np.linspace(-0.01, 0.01, size), noise=0.2, duration=199.95, seed=1
    )
    return ref.data, np.array([t.data for t in cur]), _params(case)


def run_seis(case, inputs, threads):
    reference_trace, current, params = inputs
    func = getattr(wf, f"{case}_arrays")
    func(reference_trace, current, RATE, lag_window=LAG_WINDOW, **params)


def run_original_batch(case, inputs, threads, reps):
    reference_trace, current, params = inputs
    job = dict(
        method=case,
        reference=reference_trace,
        current=current,
        sampling_rate=RATE,
        start_lag=0.0,
        params=dict(lag_window=LAG_WINDOW, **params),
    )
    results = reference.run([job] * (reps + 1), repeat=1)
    return [{"native": r["elapsed"]} for r in results[1:]]
