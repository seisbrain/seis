"""
seis.detect against the formulas of Detex, written out from its text
(BSD-3-Clause; ``crates/seis-xcorr/PORTING.md`` has the routines and the
differences), and against ObsPy's detector by correlation.

Detex is Python 2 code of 2015 that no Python of today runs, and its examples
download their data, so it has no numbers of its own to compare with.
"""

from __future__ import annotations

import detect_helpers as dh
import numpy as np
import obspy
import pandas as pd
import pytest
from obspy.signal.cross_correlation import correlation_detector
from scipy import stats

from seis import detect


@pytest.fixture(scope="module")
def data():
    ex, records, _ = dh.swarm(n_hidden=60, n_stations=2, duration=6 * 3600.0)
    detectors = detect.make_detectors(ex.catalog, records, **dh.WINDOW, min_cc=0.3)
    detectors = detect.set_thresholds(detectors, records)
    return ex, records, detectors, detect.scan(records, detectors)


def detex_statistic(record, basis):
    """``SSDetex._MPXDS``: channels multiplexed, one mean for all of them, and
    the variance of pandas, of n - 1."""
    d, channels, size = basis.shape
    x = record.T.ravel()
    waves = basis.transpose(0, 2, 1).reshape(d, -1)
    windows = np.lib.stride_tricks.sliding_window_view(x, size * channels)[::channels]
    mean = windows.mean(axis=1)
    products = windows @ waves.T - np.outer(mean, waves.sum(axis=1))
    power = windows.var(axis=1, ddof=1) * size * channels
    return (products**2).sum(axis=1) / power


def test_statistic(data):
    _, records, detectors, _ = data
    n = 360
    x = records[0].select(channel=["HHE", "HHN", "HHZ"]).data[::-1]
    x = np.array(x[:, 40_000:42_000])
    ours = detect.statistic_arrays(x, detectors.bases[0])
    detex = detex_statistic(x, detectors.bases[0])
    # The means of the channels are apart by little in records without low
    # frequencies.
    np.testing.assert_allclose(detex * 3 * n / (3 * n - 1), ours, atol=2e-3)
    one = detectors.bases[0][:1, :1] / np.linalg.norm(detectors.bases[0][0, 0])
    ours = detect.statistic_arrays(x[0], one)
    np.testing.assert_allclose(
        detex_statistic(x[:1], one) * n / (n - 1), ours, atol=1e-12
    )


def test_dimensions(data):
    """``SubSpace._getFracEnergy`` and ``_getUsedBasis``: the first number of
    dimensions, 0 among them, that captures the share on average."""
    detectors = data[2]
    for windows, n in zip(
        detectors.waveforms, detectors.table["n_dimensions"], strict=True
    ):
        rows = windows.reshape(len(windows), -1)
        u = np.linalg.svd(rows.T, full_matrices=False)[0]
        shares = [
            np.cumsum(np.insert((u.T @ x / np.linalg.norm(x)) ** 2, 0, 0)) for x in rows
        ]
        average = np.average(shares, axis=0)
        average[-1] = 1.0
        assert np.argmax(average >= 0.9) == n


def test_threshold(data):
    """``fas`` fits a beta distribution to the statistic at every sample of the
    noise; ``_setThresholds`` takes the level that one of them in 1e12 exceeds.
    That is safe, and higher than any false alarm in a day asks for."""
    detectors = data[2]
    rng = np.random.default_rng(5)
    noise = dh.noise_records(rng, "white", ["S000"])
    here = detectors.table["station"] == "S000"
    with pytest.warns(UserWarning, match="thresholds of theory"):
        ready = detect.set_thresholds(detectors, noise)
    c = detect.statistic_arrays(noise[0].data[::-1], detectors.bases[0])
    a, b, _, _ = stats.beta.fit(c[::7], floc=0, fscale=1)
    detex = stats.beta.isf(1e-12, a, b)
    assert here[0]
    ours = ready.table["threshold"][0]
    assert ours < detex < 2.5 * ours
    # The distributions are the same one: of so many dimensions.
    assert 2 * a == pytest.approx(ready.table["n_dimensions"][0], rel=0.25)
    assert 2 * (a + b) == pytest.approx(ready.table["noise_dimension"][0], rel=0.35)


def detex_magnitudes(window, waveforms, basis, magnitudes):
    """``SSDetex._estMag``: ``_estPEMag``, of the energy in the subspace, and
    ``_estSTDMag``, of the standard deviations."""
    x, events = window.ravel(), waveforms.reshape(len(waveforms), -1)
    waves = basis.reshape(len(basis), -1)
    projected = waves.T @ (waves @ x)
    weight = np.array([np.corrcoef(x, event)[0, 1] ** 2 for event in events])
    of = (
        np.log10(np.sqrt(np.var(projected) / np.var(events, axis=1))),
        np.log10(np.std(x) / np.std(events, axis=1)),
    )
    return [(weight * (magnitudes + y)).sum() / weight.sum() for y in of]


def test_magnitudes_are_between_the_two_of_detex(data):
    ex, records, detectors, found = data
    record = {str(p.get_array("station")[0]): p for p in records}
    rows = []
    for row in found.itertuples():
        event = dh.matched([row.time], dh.arrivals(ex)[row.station])[0]
        if event < 0 or ex.truth["known"][event]:
            continue
        patch = record[row.station]
        at = np.argmin(np.abs(patch.get_array("time") - row.time.to_datetime64())) - 40
        window = np.array(patch.data[::-1][:, at : at + 360])
        window -= window.mean(axis=1, keepdims=True)
        i = row.detector
        of = detectors.events["detector"] == i
        projected, whole = detex_magnitudes(
            window,
            detectors.waveforms[i],
            detectors.bases[i],
            detectors.events["magnitude"][of].to_numpy(),
        )
        rows.append((ex.truth["magnitude"][event], row.magnitude, projected, whole))
    true, ours, projected, whole = np.array(rows).T
    assert len(rows) > 40
    assert (ours >= projected - 1e-6).all() and (ours <= whole + 1e-6).all()
    small = true < 0.0
    off = [np.abs((x - true)[small].mean()) for x in (ours, projected, whole)]
    assert off[0] < 0.05 and off[0] < min(off[1:])


def test_obspy_finds_the_same_with_one_template(data):
    """ObsPy's detector averages the correlations of the channels; the root of
    the statistic of one event weighs them by their energies."""
    ex, records, _, _ = data
    one = ex.catalog.select(ex.catalog.events["event_id"][:1])
    made = detect.make_detectors(one, records, **dh.WINDOW)
    made = detect.set_thresholds(made, records)
    found = detect.scan(records, made)
    found = found[found["station"] == "S000"]
    patch = records[0]
    record = patch.to_obspy()
    begin = made.events["time"][0] - pd.Timedelta(seconds=1)
    start = obspy.UTCDateTime(begin.to_pydatetime())
    template = record.slice(start, start + 9.0 - 1 / dh.RATE)
    level = float(np.sqrt(made.table["threshold"][0]))
    theirs, _ = correlation_detector(record, template, level, 2.0)
    times = [np.datetime64(str(d["time"]).rstrip("Z"), "ns") for d in theirs]
    times = np.array(times) + np.timedelta64(1, "s")
    # The strong ones are the same, at the same sample.
    strong = found[found["cc"] > 1.3 * level]
    near = dh.matched(strong["time"], times, within=0.03)
    assert len(strong) > 5 and (near >= 0).all()
    np.testing.assert_allclose(
        [theirs[i]["similarity"] for i in near], strong["cc"], atol=0.12
    )
