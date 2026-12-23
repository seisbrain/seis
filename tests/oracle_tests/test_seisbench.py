"""
seis.pick.seisbench with SeisBench 0.13.0 (PyPI ``seisbench``, CPU torch) and
its pretrained PhaseNet (``original`` weights) and EQTransformer, which
SeisBench downloads once into its cache. Run with ``pytest
tests/oracle_tests/test_seisbench.py --oracle`` after
``pip install torch --index-url https://download.pytorch.org/whl/cpu``
and ``pip install seisbench==0.13.0``.

The waveforms are `seis.examples.make_source()`'s Brune pulses
with 3% noise, a 3 Hz corner and t* of 0.08 s, where PhaseNet picks 39
of the 40 P and 39 of the 40 S arrivals at thresholds of 0.1.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from shared import requires_reference, source_example

import seis.associate.octo as octo
from seis import core
from seis.pick import seisbench

pytestmark = requires_reference("seisbench")

THRESHOLDS = {"P_threshold": 0.1, "S_threshold": 0.1}
#: Columns that differ between two tables of the same picks.
NEW = ["resource_id", "creation_time"]


@pytest.fixture(scope="module")
def phasenet():
    import seisbench.models as sbm

    return sbm.PhaseNet.from_pretrained("original")


@pytest.fixture(scope="module")
def data():
    return source_example(n_events=4, n_stations=10, noise=0.03, fc=3.0, t_star=0.08)


def assert_same_streams(a, b):
    assert [tr.id for tr in a] == [tr.id for tr in b]
    for x, y in zip(a, b, strict=True):
        assert x.stats.starttime == y.stats.starttime
        np.testing.assert_array_equal(x.data, y.data)


def test_pick(phasenet, data):
    found = phasenet.classify(data.stream.copy(), **THRESHOLDS).picks
    direct = seisbench.picks_table(found).drop(columns=NEW).assign(channel="HH")
    for waveforms in (data.waveforms, data.stream):
        picks = seisbench.pick(phasenet, waveforms, **THRESHOLDS)
        pd.testing.assert_frame_equal(picks.drop(columns=NEW), direct)


def test_picks_match_known_arrivals(phasenet, data):
    picks = seisbench.pick(phasenet, data.stream, **THRESHOLDS)
    known = core.to_tables(data.catalog).picks
    pairs = picks.merge(
        known[["resource_id", "station", "phase_hint", "time"]],
        on=["station", "phase_hint"],
        suffixes=("", "_known"),
    )
    error = (pairs["time"] - pairs["time_known"]).dt.total_seconds()
    matched = pairs[error.abs() < 0.2]
    # one pick per known arrival and one known arrival per pick
    assert matched["resource_id"].is_unique
    assert matched["resource_id_known"].is_unique
    counts = matched["phase_hint"].value_counts().to_dict()
    print(f"PhaseNet picks: {len(picks)}, matching known arrivals: {counts} of 40 each")
    assert len(matched) == len(picks)
    assert counts["P"] >= 36 and counts["S"] >= 36


def test_characteristic(phasenet, data):
    cf = seisbench.characteristic(phasenet, data.stream, overlap=1500)
    expected = phasenet.annotate(data.stream.copy(), overlap=1500)
    assert_same_streams(cf.to_obspy(), expected)
    names = {tr.stats.channel for tr in expected}
    assert names == {"PhaseNet_P", "PhaseNet_S", "PhaseNet_N"}


def test_the_stream_is_not_changed(phasenet):
    """At 200 Hz PhaseNet low-pass filters and resamples the stream that it is
    given, in place: characteristic() gives it a copy."""
    data = source_example(
        n_events=1, n_stations=3, noise=0.03, fc=3.0, t_star=0.08, sampling_rate=200.0
    )
    before = data.stream.copy()
    expected = phasenet.annotate(data.stream.copy())
    for waveforms in (data.waveforms, data.stream):
        cf = seisbench.characteristic(phasenet, waveforms)
        assert_same_streams(cf.to_obspy(), expected)
    assert data.stream == before


def test_picks_associate(phasenet, data):
    picks = seisbench.pick(phasenet, data.stream, **THRESHOLDS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        events = octo.associate(picks, data.inventory, data.model)
    assert len(events.events) == 4
    assert len(events.picks) >= 0.9 * len(picks)


def test_detections():
    import seisbench.models as sbm

    eqt = sbm.EQTransformer.from_pretrained("original")
    st = source_example(
        n_events=1, n_stations=3, noise=0.03, fc=3.0, t_star=0.08
    ).stream
    output = eqt.classify(st, detection_threshold=0.1)
    assert len(output.detections) > 0
    detections = seisbench.detections_table(output.detections)
    expected = sorted(output.detections, key=lambda d: d.start_time)
    assert [
        f"{r.network}.{r.station}.{r.location}" for r in detections.itertuples()
    ] == [d.trace_id for d in expected]
    for column, attribute in (("time", "start_time"), ("end_time", "end_time")):
        assert detections[column].tolist() == [
            pd.Timestamp(getattr(d, attribute).ns) for d in expected
        ]
    np.testing.assert_array_equal(
        detections["strength"], [float(d.peak_value) for d in expected]
    )
