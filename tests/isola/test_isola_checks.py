"""What `moment_tensors()` takes from records, stores and models that do not
fit together, and what it says of them and of its result."""

from __future__ import annotations

import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from isola_helpers import (
    DEPTHS,
    MODEL,
    RATE,
    STATIONS,
    T0,
    TRUTH,
    catalog,
    dataset,
    quick,
    records,
)
from shared import restated

from seis import greens
from seis.core import tables as T
from seis.source import isola
from seis.source.isola import core
from seis.warnings import (
    EventSkippedWarning,
    MissingWaveformWarning,
    PoorFitWarning,
    RiskySettingWarning,
)

NAMES = "ABCDE"
USE = ("use_z", "use_n", "use_e")


def run(stream, stations=STATIONS, **kw):
    """The rows of a quick inversion, and the text of its warnings by kind."""
    kw = {"store": dataset().store} | kw
    kw["settings"] = {"n_samples": 0, "n_bootstrap": 0} | kw.get("settings", {})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = isola.moment_tensors(
            event_tables(), stations, None, stream, **quick(**kw)
        )
    said: dict[type, list[str]] = {}
    for w in caught:
        said.setdefault(w.category, []).append(str(w.message))
    return out, said


def event_tables():
    return T.to_tables(catalog())


def used(out) -> str:
    """The stations of the mechanism, in order."""
    ids = out.focal_mechanisms["waveform_ids"].iloc[0]
    return "".join(dict.fromkeys(i.station_code for i in ids))


def faster(stream, names):
    """``stream`` with the records of the stations ``names`` at twice the rate."""
    out = [tr.copy() for tr in stream]
    for tr in out:
        if tr.stats.station in names:
            tr.interpolate(2 * RATE)
    return obspy.Stream(out)


def test_records_of_several_rates():
    """An error, whatever the order of the records."""
    stream = faster(dataset().stream, "AB")
    for given in (stream, stream[::-1]):
        with pytest.raises(ValueError, match=r"rates of 2 and 4 Hz: select those of"):
            run(given)
    # a record of another time does not count
    late = restated(stream[0], starttime=T0 + 1000)
    same = dataset().stream
    assert used(run(obspy.Stream([late, *same]))[0]) == NAMES
    out, said = run(same.slice(None, T0))  # nor is there one of the window
    (message,) = said[MissingWaveformWarning]
    assert not len(out.focal_mechanisms) and "do not cover the window" in message


def test_every_reason_of_a_station_left_out():
    a, b, c, d, e = (dataset().stream.select(station=n) for n in NAMES)
    holed = b[0].copy()
    holed.data = np.ma.masked_array(holed.data, np.arange(len(holed)) == 100)
    given = [*a[1:], holed, *b[1:], *c.slice(T0 - 20, T0 + 50), *d[1:]]
    out, said = run(obspy.Stream([*given, *e]))
    assert used(out) == "E"
    text = {m[: m.index(": XX.")]: m for m in said[MissingWaveformWarning]}
    for names, reason in {
        "AD": "without three components",
        "B": "with a gap or missing samples (NaN) in the window",
        "C": "do not cover the window",
    }.items():
        (message,) = (m for why, m in text.items() if reason in why)
        assert message.startswith(f"{len(names)} station(s) ")
        assert all(f"XX.{name} (" in message for name in names)
        assert names != "C" or "window_length=" in message
    assert len(text) == 3
    out, said = run(dataset().stream.select(component="[ZN]"))
    assert not len(out.focal_mechanisms)
    (message,) = said[MissingWaveformWarning]
    assert message.startswith("5 station(s) without three components")


@pytest.mark.parametrize(
    ("datum", "depths", "need", "above"),
    [
        (None, DEPTHS, "6000 to 10640", "the stations' elevations"),
        (None, None, "3000 to 13640", "the stations' elevations"),
        (500.0, DEPTHS, "6500 to 10500", "the datum"),
    ],
)
def test_a_store_that_does_not_reach_the_trial_sources(datum, depths, need, above):
    """Below the ground of a high station they are deeper than ``trial_depths``."""
    stations = STATIONS.assign(elevation=[0.0, 640.0, 0.0, 0.0, 0.0])
    settings = dict(datum=datum, receiver_depth=0.0 if datum else None)
    out, said = run(dataset().stream, stations, trial_depths=depths, settings=settings)
    assert not len(out.focal_mechanisms)
    (message,) = said[EventSkippedWarning]
    assert f"(6000 to 10000 m) do not cover the trial depths plus {above}" in message
    assert f"({need} m)" in message
    assert ("the settings datum and receiver_depth=0" in message) == (datum is None)
    out, said = run(dataset().stream, stations, settings={"receiver_depth": 0.0})
    assert len(out.focal_mechanisms) == 1 and EventSkippedWarning not in said


def test_a_given_window_that_ends_before_the_s_waves():
    (message,) = run(dataset().stream, window_length=11.5)[1][RiskySettingWarning]
    # an S wave from 8 km depth takes 10.0 s to the nearest station; the records'
    # first samples are 0.4 s after the origin time
    assert "(11.4 s; 3 of 5 stations)" in message and "window_length=" in message
    assert RiskySettingWarning not in run(dataset().stream, window_length=30.0)[1]


@pytest.mark.parametrize(("start", "said_p"), [(-5.5, None), (-6.5, "-0.")])
def test_a_source_whose_waves_begin_before_the_window(start, said_p):
    """The nearest station is 36 km away, at least 5.8 s for a P wave. A source
    earlier than that is not found as it was."""
    out, said = run(records(shift=start), time_shift_min=-8.0, time_shift_max=3.0)
    (mt,) = out.focal_mechanisms["moment_tensor"].iloc[0]
    names = ("m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp")
    found = np.array([getattr(mt.tensor, name) for name in names])
    off = np.linalg.norm(found - TRUTH) / np.linalg.norm(TRUTH)
    if said_p is None:
        assert off < 0.01 and not said
        return
    (message,) = said.pop(RiskySettingWarning)
    assert "give an earlier origin time: " in message
    assert f"(time shift {start} s, P wave at {said_p}" in message
    assert off > 0.1 and not said


def test_errors_of_the_centroid_are_not_below_its_grid():
    """A strong signal leaves the probability to one cell; its width is known."""
    out, _ = run(dataset().stream, settings=dict(n_samples=10, data_variance=1e-30))
    row = out.origins.iloc[-1]
    assert row["depth_uncertainty"] == pytest.approx(1000.0 / np.sqrt(12.0))
    assert row["time_uncertainty"] == pytest.approx(0.5 / np.sqrt(12.0))
    kw = dict(trial_depths=8000.0, time_shift_min=1.0, time_shift_max=1.0)
    out, _ = run(dataset().stream, **kw, settings={"data_variance": 1e-30})
    assert out.origins.iloc[-1][["depth_uncertainty", "time_uncertainty"]].isna().all()
    # a spread over more cells is kept, and the spacing is that at the best
    nodes = np.array([1.0, 2.0, 6.0, 2.0])
    assert core._at_least_a_cell(9.0, nodes, 1.0) == 9.0
    assert core._at_least_a_cell(0.1, nodes, 1.0) == pytest.approx(1 / np.sqrt(12.0))
    assert core._at_least_a_cell(0.1, nodes, 2.0) == pytest.approx(2.5 / np.sqrt(12.0))
    assert np.isnan(core._at_least_a_cell(np.nan, nodes, 1.0))


@pytest.mark.parametrize("variance", [None, 1e-12])
def test_no_errors_without_the_variance_of_the_noise(variance):
    settings = {"n_samples": 10, "data_variance": variance}
    out, said = run(dataset().stream, settings=settings)
    assert not said
    (mt,) = out.focal_mechanisms["moment_tensor"].iloc[0]
    assert (mt.tensor.m_rr_errors.uncertainty is None) == (variance is None)
    rows = pd.concat([out.origins.iloc[-1], out.magnitudes.iloc[-1]])
    kinds = ["depth", "time", "magnitude"]
    for name in ("uncertainty", "confidence_level"):
        errors = rows[[f"{kind}_{name}" for kind in kinds]]
        assert errors.isna().all() if variance is None else (errors > 0).all()


def noisy(stream, scale):
    """``stream`` from 120 s before `T0`, with white noise of ``scale`` of its
    largest sample."""
    rng = np.random.default_rng(3)
    stream = stream.copy().trim(T0 - 120, T0 + 200, pad=True, fill_value=0.0)
    scale *= max(np.abs(tr.data).max() for tr in stream)
    for tr in stream:
        tr.data = tr.data + scale * rng.standard_normal(tr.stats.npts)
    return stream


def test_the_stations_that_fit_worst(monkeypatch):
    """A dead one, then one of the wrong polarity."""
    stream = dataset().stream.copy()
    for tr in stream.select(station="[BD]"):
        tr.data = (0.0 if tr.stats.station == "B" else -1.0) * tr.data
    settings = pd.DataFrame({"network": "XX", "station": list(NAMES)})
    settings["use_e"] = [True, True, True, True, False]
    monkeypatch.setattr(core, "MIN_VARIANCE_REDUCTION", 0.99)
    out, said = run(stream, station_settings=settings)
    (message,) = said[PoorFitWarning]
    (comment,) = out.focal_mechanisms["comments"].iloc[0]
    worst = message[message.index("worst: ") + 7 : -1]
    assert f"; worst fits {worst}" in comment
    fits = [(x.split()[0], float(x.split()[1])) for x in worst.split(", ")]
    assert fits[0] == ("XX.B", -np.inf) and fits[1][0] == "XX.D" and fits[1][1] < 0
    assert len(fits) == 3 and fits == sorted(fits, key=lambda x: x[1])


def test_an_offset_of_the_records_is_no_signal():
    """That before the origin time is removed, from the noise too."""
    stream = noisy(dataset().stream, 0.02)
    offset = 10 * max(np.abs(tr.data).max() for tr in stream)
    moved = stream.copy()
    for k, tr in enumerate(moved):
        tr.data = tr.data + (-1) ** k * offset
    for kw in ({}, {"covariance": "noise", "settings": {"noise_length": 110.0}}):
        (a, _), (b, _) = (run(st, **kw) for st in (stream, moved))
        a, b = (
            x.focal_mechanisms["moment_tensor"].iloc[0][0].tensor.model_dump()
            for x in (a, b)
        )
        for name in ("m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"):
            assert b[name] == pytest.approx(a[name], abs=1e-9 * np.linalg.norm(TRUTH))
    # nothing before the origin time, nothing to remove
    run(dataset().stream.slice(T0))


@pytest.mark.parametrize("sensor", ["", "10"])
def test_a_record_with_missing_samples_beside_a_whole_one(sensor):
    """The whole one is used, of the channel or of another sensor, whatever their
    order."""
    clean = dataset().stream
    want, _ = run(clean)
    a = want.focal_mechanisms["moment_tensor"].iloc[0][0]
    stream = obspy.Stream([restated(tr, location=sensor) for tr in clean])
    for tr in stream:
        tr.data = tr.data.copy()
        tr.data[round((T0 + 50 - tr.stats.starttime) * RATE)] = np.nan
    for given in (stream + clean, clean + stream):
        out, said = run(given)
        assert not said
        b = out.focal_mechanisms["moment_tensor"].iloc[0][0]
        assert a.tensor == b.tensor and a.variance_reduction == b.variance_reduction


@pytest.mark.parametrize(
    ("since", "options"),
    [
        (30.0, {}),  # in the window
        (
            -5.0,
            {"covariance": "noise", "settings": {"noise_length": 10.0}},
        ),  # in the noise
    ],
)
def test_missing_samples_are_a_gap(since, options):
    """Half a second of NaN at one station, or masked: it is left out. (Before,
    the event had no moment tensor: "data must be finite", without the
    station.)"""
    options = {"window_length": 10.0 if options else 60.0} | options
    noisy = dataset().stream.copy()
    rng = np.random.default_rng(0)
    for tr in noisy:
        tr.data = tr.data + rng.normal(0.0, 1e-7, len(tr))
    outs = []
    for value in (np.nan, np.ma.masked):
        stream = noisy.copy()
        hole = stream.select(station="B")[0]
        hole.data = np.ma.masked_array(hole.data, False)
        first = round((T0 + since - hole.stats.starttime) * RATE)
        hole.data[first : first + 2] = value
        if value is np.nan:
            hole.data = hole.data.data
        outs.append(run(stream, **options))
    (nan, said), (masked, said_of_a_gap) = outs
    assert said == said_of_a_gap and EventSkippedWarning not in said
    a, b = (x.focal_mechanisms["moment_tensor"].iloc[0][0] for x in (nan, masked))
    for name in ("scalar_moment", "variance_reduction"):
        assert getattr(a, name) == pytest.approx(getattr(b, name), rel=1e-9)
    assert used(nan) == "ACDE"
    assert any("XX.B (" in message for message in said[MissingWaveformWarning])


@pytest.mark.parametrize("missing", [slice(5, 6), slice(0, 40)])
def test_missing_samples_before_the_origin_time(missing):
    """The median is of those after them, as after a gap. Without any the offset
    stays, here none, as in a record that begins at the origin time."""
    stream = dataset().stream.copy()
    want, _ = run(stream)
    assert np.ceil((T0 - stream[0].stats.starttime) * RATE) == 40
    stream[0].data[missing] = np.nan
    out, said = run(stream)
    assert not said
    a, b = (x.focal_mechanisms["moment_tensor"].iloc[0][0].tensor for x in (want, out))
    assert a == b


def test_missing_samples_and_a_gap_leave_the_same_offset():
    """A masked gap and NaN 2 s before the origin time, and a transient after
    them."""
    tensors = []
    for value in (np.nan, np.ma.masked):
        stream = dataset().stream.copy()
        for tr in stream:
            tr.data = np.ma.masked_array(tr.data, False)
            tr.data[36:38] = value
            tr.data[38:40] = 1e-5
            if value is np.nan:
                tr.data = tr.data.data
        out, _ = run(stream)
        tensors.append(out.focal_mechanisms["moment_tensor"].iloc[0][0])
    a, b = tensors
    assert a.scalar_moment == pytest.approx(b.scalar_moment, rel=1e-9)
    assert a.variance_reduction == pytest.approx(b.variance_reduction, rel=1e-9)


def test_a_transient_before_the_origin_time_is_no_offset():
    """It is not in the window, and changes nothing there."""
    stream = dataset().stream.copy()
    peak = max(np.abs(tr.data).max() for tr in stream)
    want, _ = run(stream)
    for tr in stream:
        tr.data[10:20] += 10 * peak
    out, said = run(stream)
    assert not said
    a, b = (x.focal_mechanisms["moment_tensor"].iloc[0][0].tensor for x in (want, out))
    assert a == b


@pytest.mark.parametrize("unused", [{"weight": 0.0}, dict.fromkeys(USE, False)])
def test_a_station_that_is_not_used_counts_for_nothing(monkeypatch, unused):
    """Three at another rate, the farthest and a dead one among them."""
    stream = faster(dataset().stream, "CDE")
    for tr in stream.select(station="D"):
        tr.data = 0.0 * tr.data
    settings = pd.DataFrame({"network": "XX", "station": list(NAMES)})
    settings[["weight", *USE]] = [1.0, True, True, True]
    settings.loc[2:, list(unused)] = list(unused.values())
    monkeypatch.setattr(core, "MIN_VARIANCE_REDUCTION", 1.0)
    out, said = run(stream, station_settings=settings)
    assert used(out) == "AB"
    assert MissingWaveformWarning not in said
    assert not any(f"XX.{name}" in said[PoorFitWarning][0] for name in "CDE")
    assert out.magnitudes["station_count"].iloc[-1] == 2
    # the Kagan angle of the bootstrap is not told of one station: always 0
    for stations, angle in ((2, True), (1, False)):
        kw = dict(settings={"n_bootstrap": 5})
        out, _ = run(stream, station_settings=settings[:stations], **kw)
        (comment,) = out.focal_mechanisms["comments"].iloc[0]
        assert ("Kagan" in comment) == angle


def test_the_first_sensor_by_its_codes():
    """Of several with the window, whatever their order: HH before HN, and an
    empty location code before 10."""
    a = dataset().stream.select(station="A")
    rest = [tr for tr in dataset().stream if tr.stats.station != "A"]
    sensors = [("", "HH"), ("", "HN"), ("10", "BH")]
    records = [
        restated(tr, channel=code + tr.stats.channel[-1], location=location)
        for location, code in sensors
        for tr in a
    ]
    for given in (records, records[::-1]):
        out, said = run(obspy.Stream([*given, *rest]))
        assert not said
        ids = out.focal_mechanisms["waveform_ids"].iloc[0]
        first = [i for i in ids if i.station_code == "A"]
        assert [i.channel_code for i in first] == ["HHZ", "HHN", "HHE"]
        assert {i.location_code or "" for i in first} == {""}


@pytest.mark.parametrize(("frequency_max", "coarse"), [(0.1, False), (0.45, True)])
def test_coarse_nodes_are_judged_in_the_band(frequency_max, coarse):
    """Nodes 1 km apart: a tenth of the S wavelength of 3500 m/s is 3.5 km at
    0.1 Hz, 0.8 km at 0.45 Hz and 0.7 km at the store's 0.5 Hz."""
    store = greens.wholespace.compute(
        velocity_p=6000.0,
        velocity_s=3500.0,
        density=2700.0,
        source_depths=DEPTHS,
        distances=np.arange(30e3, 62e3, 1e3),
        sampling_rate=5.0,
        duration=60.0,
    )
    _, said = run(
        records(), store=store, frequency_max=frequency_max, window_length=40.0
    )
    assert (RiskySettingWarning in said) == coarse


def test_a_store_that_does_not_reach_the_band():
    """The event is skipped, and the warning says what to compute."""
    store = greens.wholespace.compute(
        velocity_p=6000.0,
        velocity_s=3500.0,
        density=2700.0,
        source_depths=DEPTHS,
        distances=np.arange(30e3, 62e3, 1e3),
        sampling_rate=RATE,
        duration=60.0,
    )
    _, said = run(records(), store=store, frequency_max=0.45, window_length=40.0)
    (skipped,) = said[EventSkippedWarning]
    assert "hold all frequencies up to 0.45 Hz, and one holds up to 0.2 Hz" in skipped
    assert "a higher frequency_max or sampling_rate" in skipped


def test_the_band_is_checked_against_the_records():
    """Whatever the store holds: a band above their Nyquist frequency would
    become a high-pass."""
    store = greens.wholespace.compute(
        velocity_p=6000.0,
        velocity_s=3500.0,
        density=2700.0,
        source_depths=DEPTHS,
        distances=np.arange(30e3, 62e3, 1e3),
        sampling_rate=20.0,
        duration=60.0,
    )
    _, said = run(records(), store=store, frequency_max=1.2, window_length=40.0)
    (skipped,) = said[EventSkippedWarning]
    assert "at most a quarter of the sampling rate, got 1.2 Hz for" in skipped


@pytest.mark.parametrize(("duration", "enough"), [(6.0, False), (25.0, True)])
def test_a_store_that_ends_before_the_window(duration, enough):
    """It must hold the slowest S wave of its model: to the farthest station, at
    59 km, 60 km / 2900 m/s after the origin time, 11 s after P. Both end long
    before the window does."""
    store = greens.hspec96.compute(
        MODEL,
        source_depths=[8000.0],
        distances=np.arange(30e3, 62e3, 1e3),
        sampling_rate=RATE,
        frequency_max=0.2,
        duration=duration,
    )
    out, said = run(dataset().stream, store=store, trial_depths=8000.0)
    assert len(out.focal_mechanisms) == enough
    if enough:
        want, _ = run(dataset().stream, trial_depths=8000.0)
        a, b = (x.magnitudes["magnitude"].iloc[-1] for x in (out, want))
        assert a == pytest.approx(b, abs=0.002)
    else:
        (skipped,) = said[EventSkippedWarning]
        assert "end before the S waves: compute it with a duration of 11 s" in skipped


def test_a_density_in_g_cm3_is_refused():
    """(It gave Mw 1.99 instead of 3.99.)"""
    model = MODEL.assign(density=MODEL["density"] / 1000)
    with pytest.raises(ValueError, match=r"density: must be in kg/m³ .*at most 3\.3"):
        isola.moment_tensors(
            event_tables(), STATIONS, model, dataset().stream, **quick()
        )
