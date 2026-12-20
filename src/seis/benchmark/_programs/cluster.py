"""Waveform clustering: `seis.waveform.cluster` against what an ObsPy user
writes for the same job: ObsPy's ``correlate`` and ``xcorr_max`` for every
pair of traces, then SciPy's ``linkage`` and ``fcluster`` on ``1 - cc``.
The original does less: it neither refines the lags between samples nor
walks the dendrogram to line the traces of a cluster up."""

from __future__ import annotations

import numpy as np
import obspy
from obspy.signal.cross_correlation import correlate, xcorr_max
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import seis
import seis.waveform as wf
from seis.benchmark._harness import Case

TITLE = "Waveform clustering"
SHORT = "ObsPy + SciPy"
ORIGINAL = "ObsPy 1.5.2 correlate and SciPy linkage"
CASES = {
    "cluster": Case("traces", (30, 100, 300, 1000), quick=(30, 100), realistic=300),
}
RATE = 100.0
NPTS = 400  # 4 s windows
MAX_LAG = 0.5
MIN_CC = 0.5


def setup(case, size):
    """``size`` traces of three wavelets (three families), each shifted by
    up to 0.2 s, with noise; as a spool and as a stream."""
    rng = np.random.default_rng(0)
    t = np.arange(NPTS) / RATE - 1.5
    family = rng.integers(0, 3, size)
    shifts = rng.uniform(-0.2, 0.2, size)
    data = np.empty((size, NPTS))
    for k in range(size):
        u = t - shifts[k]
        f = (3.0, 5.0, 8.0)[family[k]]
        data[k] = np.exp(-((u / 0.3) ** 2)) * np.sin(2 * np.pi * f * u)
    data += 0.1 * rng.standard_normal(data.shape)
    t0 = obspy.UTCDateTime(0)
    stream = obspy.Stream(
        [
            obspy.Trace(
                x,
                header={"sampling_rate": RATE, "starttime": t0, "station": f"S{k:04d}"},
            )
            for k, x in enumerate(data)
        ]
    )
    return seis.spool(stream), stream


def run_seis(case, inputs, threads):
    wf.cluster(inputs[0], max_lag=MAX_LAG, min_cc=MIN_CC)


def run_original(case, inputs, threads):
    _, stream = inputs
    n = len(stream)
    shift = int(MAX_LAG * RATE)
    cc = np.eye(n)
    lag = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            c = correlate(stream[i], stream[j], shift)
            lag[i, j], cc[i, j] = xcorr_max(c, abs_max=False)
            cc[j, i], lag[j, i] = cc[i, j], -lag[i, j]
    tree = linkage(squareform(1 - cc, checks=False), "single")
    fcluster(tree, 1 - MIN_CC, "distance")
