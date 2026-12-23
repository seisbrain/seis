"""Cross-correlation differential times: the compiled measurement of seis
against ObsPy's ``xcorr_pick_correction``, one call per pick pair, on the
same traces and picks. ObsPy correlates zero-padded windows and fits a
parabola to the peak; seis correlates the windows over the lag range and
refines with a cosine fit, so the work per pair is alike, not identical."""

from __future__ import annotations

import numpy as np
import obspy
from obspy.signal.cross_correlation import xcorr_pick_correction

from seis._seis import xcorr as _xcorr
from seis.benchmark._harness import Case

TITLE = "Cross-correlation dt"
SHORT = "ObsPy"
ORIGINAL = "ObsPy 1.5.2 xcorr_pick_correction"
CASES = {
    "pairs": Case(
        "pick pairs", (100, 1000, 10000, 30000), quick=(100, 1000), realistic=10000
    ),
}
RATE = 100.0
NPTS = 6000  # 60 s
PICK = 3000  # the pick sample of every trace
N_TRACES = 400
PRE, POST, MAX_LAG = 0.5, 0.8, 0.2


def setup(case, size):
    """`N_TRACES` traces of one wavelet, each shifted by up to 0.1 s, with
    noise; ``size`` random pairs of them."""
    rng = np.random.default_rng(0)
    t = np.arange(NPTS) / RATE
    shifts = rng.uniform(-0.1, 0.1, N_TRACES)
    data = np.empty((N_TRACES, NPTS))
    for k, s in enumerate(shifts):
        u = t - PICK / RATE - s
        data[k] = np.exp(-((u / 0.15) ** 2)) * np.sin(2 * np.pi * 4 * u)
    data += 0.05 * rng.standard_normal(data.shape)
    first = rng.integers(0, N_TRACES, size)
    second = (first + rng.integers(1, N_TRACES, size)) % N_TRACES
    t0 = obspy.UTCDateTime(0)
    traces = [
        obspy.Trace(x, header={"sampling_rate": RATE, "starttime": t0}) for x in data
    ]
    return data, first, second, traces


def run_seis(case, inputs, threads):
    data, first, second, _ = inputs
    index, rate = np.full(len(first), float(PICK)), np.full(len(data), RATE)
    windows = {"pre": PRE, "post": POST, "max_lag": MAX_LAG}
    _xcorr.measure(data, rate, first, index, second, index, **windows)


def run_original(case, inputs, threads):
    _, first, second, traces = inputs
    pick = traces[0].stats.starttime + PICK / RATE
    for i, j in zip(first, second, strict=True):
        xcorr_pick_correction(pick, traces[i], pick, traces[j], PRE, POST, 2 * MAX_LAG)
