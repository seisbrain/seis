"""Shared data of the seis.detect tests, and EQcorrscan (LGPL-3), in an
environment and a process of its own."""

from __future__ import annotations

import dataclasses
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from seis._seis import xcorr as _xcorr

import seis
from seis import detect, examples
from seis.core.select import phase_picks
from seis.detect._law import Law

RATE = 40.0
DAY = round(86400 * RATE)
NOISE_START = np.datetime64("2024-06-01", "ns")

#: The window of the detectors.
WINDOW = {"pre": 1.0, "post": 8.0}


def filtered(waveforms):
    """The records in the band of the events, without a gap at the hours."""
    return waveforms.chunk(time=None).pass_filter(time=(1.0, 10.0)).load()


def noise(rng, kind: str, n: int) -> np.ndarray:
    """
    ``n`` samples of noise on three channels, in the band of the events:
    ``"white"`` before the filter; ``"coloured"``, which falls with the
    frequency from a peak at 2 Hz; or ``"traffic"``, white with a burst of 3 to
    20 s at 4 to 8 Hz every 90 s on average, 3 to 10 times as large.
    """
    pad = 400
    x = rng.normal(size=(3, n + 2 * pad))
    if kind == "coloured":
        spectrum = np.fft.rfft(x)
        f = np.fft.rfftfreq(x.shape[1], 1 / RATE)
        peak = 1 + 6 * np.exp(-(((f - 2) / 0.3) ** 2))
        x = np.fft.irfft(spectrum * peak / np.maximum(f, 0.05) ** 1.5, x.shape[1])
    elif kind == "traffic":
        seconds = x.shape[1] / RATE
        for _ in range(rng.poisson(seconds / 90)):
            f, length = rng.uniform(4, 8), rng.uniform(3, 20)
            size, at = rng.uniform(3, 10), rng.uniform(0, seconds)
            low, high = max(at - 2 * length, 0.0), min(at + 2 * length, seconds)
            i, j = int(low * RATE), int(high * RATE)
            sos = signal.butter(2, (0.8 * f, 1.2 * f), "band", fs=RATE, output="sos")
            burst = signal.sosfilt(sos, rng.normal(size=(3, j - i)))
            t = np.arange(i, j) / RATE - at
            x[:, i:j] += size * np.exp(-((2 * t / length) ** 2)) * burst / burst.std()
    sos = signal.butter(4, (1.0, 10.0), "band", fs=RATE, output="sos")
    return signal.sosfiltfilt(sos, x)[:, pad:-pad]


def patch(data, station: str, start=NOISE_START, *, instrument="HH", units="m/s"):
    """Three channels of a station as a patch."""
    return seis.Patch.from_timeseries(
        data,
        start=start,
        step=1 / RATE,
        units=units,
        channel=[f"XX.{station}..{instrument}{c}" for c in "ZNE"],
    )


def noise_records(rng, kind: str, stations, days: int = 1, first: int = 0):
    """Days of noise at each station."""
    return seis.spool(
        [
            patch(noise(rng, kind, DAY), code, NOISE_START + np.timedelta64(day, "D"))
            for code in stations
            for day in range(first, first + days)
        ]
    )


def make(catalog, waveforms, noise=None, **options) -> detect.Detectors:
    """Detectors of the window above. If no noise is given their thresholds and laws
    are set by hand, as of noise with 300 independent samples in a window."""
    made = detect.make_detectors(catalog, waveforms, **(WINDOW | options))
    if noise is not None:
        return detect.set_thresholds(made, noise)
    laws = tuple(Law(14.0, len(b) / 2, 150.0 - len(b) / 2, 300.0) for b in made.bases)
    table = made.table.assign(false_alarm_rate=1.0, threshold=0.1)
    return dataclasses.replace(made, table=table, _laws=laws)


def statistic(record, basis) -> np.ndarray:
    """The statistic of one detector with the window at each sample."""
    record, ends = np.atleast_2d(record), np.array([0, len(basis)])
    return _xcorr.subspace_statistic(record, basis, ends)[0]


@functools.cache
def swarm(min_cc: float = 0.5, **options) -> tuple:
    """A swarm, its records in the band of the detectors, and these with their
    thresholds: of groups, as these have all that single events have, and more."""
    ex = examples.make_swarm(**options)
    records = filtered(ex.waveforms)
    return ex, records, make(ex.catalog, records, records, min_cc=min_cc)


def arrivals(ex) -> pd.DataFrame:
    """The true arrivals of P at each station (a column), a row for each
    event: from the picks, as all events are nearly at one place."""
    picks = phase_picks(ex.catalog, ("P",))
    origin = picks["event_id"].map(ex.truth.set_index("event_id")["time"])
    travel_time = (picks["time"] - origin).groupby(picks["station"]).mean()
    return pd.DataFrame({s: ex.truth["time"] + t for s, t in travel_time.items()})


def matched(times, arrival, within: float = 0.5) -> np.ndarray:
    """The row of the nearest ``arrival`` for each of ``times``, -1 where none
    is so near (s)."""
    times, arrival = (np.asarray(x, "datetime64[ns]") for x in (times, arrival))
    if not len(times) or not len(arrival):
        return np.full(len(times), -1)
    apart = np.abs(times[:, None] - arrival) / np.timedelta64(1, "s")
    return np.where(apart.min(axis=1) <= within, apart.argmin(axis=1), -1)


def half_found(magnitude, found) -> float:
    """The magnitude at which half of the events are found, of a logistic curve
    fitted to which of them are."""
    from scipy.optimize import minimize

    magnitude, sign = np.asarray(magnitude), np.where(found, 1.0, -1.0)

    def misfit(p):
        return np.logaddexp(0.0, -sign * (magnitude - p[0]) / abs(p[1])).sum()

    start = [np.median(magnitude), 0.1]
    return float(minimize(misfit, start, method="Nelder-Mead").x[0])


#: The environment variable naming the Python that has EQcorrscan.
EQCORRSCAN_VARIABLE = "SEIS_EQCORRSCAN_PYTHON"

#: Its subspace detector is given the waveforms of one of seis's and a record
#: that `subspace.multi` has made of the three channels, and its matched filter
#: is called by the function on arrays, as the one on streams does not run with
#: the times of ObsPy 1.5.
_EQCORRSCAN = """
import logging
import sys
import time

import numpy as np
from eqcorrscan.core import subspace
from eqcorrscan.utils import correlate
from obspy import Stream, Trace, UTCDateTime

logging.disable(logging.CRITICAL)
folder, rate, threshold, apart = sys.argv[1], *map(float, sys.argv[2:])
given = np.load(folder + "/in.npz")
record, basis, templates = (given[n] for n in ("record", "basis", "templates"))


def stream(data):
    header = {"network": "XX", "station": "S", "sampling_rate": rate}
    header["starttime"] = UTCDateTime(0)
    return Stream(
        Trace(np.ascontiguousarray(x), {**header, "channel": "HH" + c})
        for x, c in zip(data, "ENZ")
    )


detector = subspace.Detector(
    name="d",
    sampling_rate=rate,
    multiplex=True,
    stachans=[("S", "HH" + c) for c in "ENZ"],
    data=[basis.transpose(2, 1, 0).reshape(-1, len(basis))],
    dimension=len(basis),
)
one = stream([subspace.multi(stream(record))])
begin = time.perf_counter()
found = detector.detect(one, threshold, apart, process=False, cores=1)
seconds = [time.perf_counter() - begin]
begin = time.perf_counter()
cc = [
    correlate.fftw_normxcorr(w.astype("f4"), x.astype("f4"), [0] * len(w))[0]
    for w, x in zip(templates.swapaxes(0, 1), record)
]
seconds.append(time.perf_counter() - begin)
np.savez(
    folder + "/out.npz",
    index=[round(d.detect_time.timestamp * rate) for d in found],
    statistic=[d.detect_val for d in found],
    cc=np.array(cc)[..., :: int(given["every"])],
    seconds=seconds,
)
"""


def eqcorrscan(record, basis, templates, *, rate, threshold, apart, every=1):
    """
    Run EQcorrscan on a ``record`` of three channels: ``index`` and
    ``statistic`` of the detections of the subspace detector with ``basis``
    (dimension, channel, sample), at least ``apart`` seconds from each other;
    ``cc``, the correlation of each channel (the first axis) with the
    ``templates`` (event, channel, sample) at one in ``every`` places; and the
    ``seconds`` that each of the two took on one thread.
    """
    with tempfile.TemporaryDirectory(prefix="seis-eqcorrscan-") as tmp:
        np.savez(
            Path(tmp) / "in.npz",
            record=record,
            basis=basis,
            templates=templates,
            every=every,
        )
        python = os.environ[EQCORRSCAN_VARIABLE]
        options = [tmp, str(rate), str(threshold), str(apart)]
        command = [python, "-c", _EQCORRSCAN, *options]
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        run = subprocess.run(command, capture_output=True, text=True, env=env)
        if run.returncode:
            raise RuntimeError(f"EQcorrscan failed:\n{run.stderr[-3000:]}")
        with np.load(Path(tmp) / "out.npz") as arrays:
            return {name: arrays[name] for name in arrays.files}
