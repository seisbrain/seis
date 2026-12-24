"""Velocity changes (dv/v): the four methods of `seis.dvv` against
SeisDvv.jl (Julia, through ``seis.test.reference.dvv``) on the same synthetic
codas (200 s at 20 Hz, measured from 20 to 180 s, with the parameters
`PARAMS`, which ``crates/seis-dvv/benches/bench_vs_seisdvv.py`` uses too).

SeisDvv.jl runs on one Julia thread (its loop over current traces is
serial). Each repetition is one job of a single Julia process; every job
first runs on one current trace, which compiles it, and the time is that
of the full run after it, measured inside Julia: Julia's start and
compilation are excluded. The first job is a further warm-up, not
recorded."""

from __future__ import annotations

import numpy as np

import seis.test.reference.dvv as reference
from seis import dvv, examples
from seis.benchmark._harness import Case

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


#: The options and settings of each method.
PARAMS = {
    "stretching": dict(
        frequency_min=0.5, frequency_max=2.0, max_dvv=0.02, n_stretch=101
    ),
    "mwcs": dict(
        window_length=10.0,
        window_step=5.0,
        frequency_min=0.5,
        frequency_max=2.0,
        min_coherence=0.0,
        max_delay_error=np.inf,
        max_dvv=np.inf,
    ),
    "wcc": dict(window_length=10.0, window_step=5.0, max_dvv=0.02),
    "dtw": dict(max_dvv=0.02, b=1),
}


def missing() -> str | None:
    if reference.julia() is None or reference.project() is None:
        return (
            f"SeisDvv.jl is not set up ({reference.PROJECT_VARIABLE}, "
            f"{reference.JULIA_VARIABLE})"
        )
    return None


def setup(case, size):
    ref, cur = examples.make_dvv_pair(
        dvv=np.linspace(-0.01, 0.01, size), noise_level=0.2, duration=199.95, seed=1
    )
    after = (0, None)  # the positive lags
    return ref.select(lag_time=after), cur.select(lag_time=after), PARAMS[case]


def run_seis(case, inputs, threads):
    ref, cur, params = inputs
    settings = {name: v for name, v in params.items() if name in dvv.SETTINGS}
    options = {name: v for name, v in params.items() if name not in settings}
    function = getattr(dvv, case)
    first, last = LAG_WINDOW
    function(ref, cur, lag_min=first, lag_max=last, **options, settings=settings)


def run_original_batch(case, inputs, threads, reps):
    ref, cur, params = inputs
    job = dict(
        method=case,
        reference=ref.data[0],
        current=np.concatenate([p.data for p in cur]),
        sampling_rate=RATE,
        start_lag=0.0,
        params=dict(lag_window=LAG_WINDOW, **params),
    )
    results = reference.run([job] * (reps + 1), repeat=1)
    return [{"native": r["elapsed"]} for r in results[1:]]
