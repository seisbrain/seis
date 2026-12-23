"""First-motion polarities: the throughput of `seis.pick.polarity()` without the
search for each pick's channel. No reference implementation exists, so there is
no comparison."""

from __future__ import annotations

import numpy as np

from seis._seis import pick as _pick
from seis.benchmark._harness import Case

TITLE = "Polarity"
ORIGINAL = None
CASES = {
    "polarity": Case("picks", (1000, 10000, 100000), quick=(1000,), realistic=10000),
}
RATE = 100.0
NPTS = 1000  # 10 s around each pick
PICK = 500.0


def setup(case, size):
    """One trace per pick: noise, then an onset of random sign at the
    pick."""
    rng = np.random.default_rng(0)
    data = 0.1 * rng.standard_normal((size, NPTS))
    t = np.arange(NPTS - int(PICK)) / RATE
    onset = np.sin(2 * np.pi * 3 * t) * np.exp(-t / 0.5)
    data[:, int(PICK) :] += rng.choice([-1.0, 1.0], (size, 1)) * onset
    return data, np.full(size, PICK), np.arange(size)


def run_seis(case, inputs, threads):
    data, index, trace = inputs
    _pick.polarity(data, np.full(len(data), RATE), trace, index, None)
