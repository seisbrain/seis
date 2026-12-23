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
    QUICK,
    RATE,
    STATIONS,
    T0,
    TRUTH,
    catalog,
    dataset,
    records,
)
from shared import restated

from seis import greens
from seis.core import tables as T
from seis.source import isola
from seis.source.isola import _catalog as C
from seis.source.isola import core
from seis.warnings import (
    CoarseStoreWarning,
    EventSkippedWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    PoorFitWarning,
    ShortWindowWarning,
    StationPositionWarning,
)

NAMES = "ABCDE"
USE = ("use_z", "use_n", "use_e")


def run(stream, stations=STATIONS, **kw):
    """The rows of a quick inversion, and the text of its warnings by kind."""
    kw = {"store": dataset().store, "n_samples": 0, "n_bootstrap": 0} | kw
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = isola.moment_tensors(event_tables(), stations, None, stream, **QUICK | kw)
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


@pytest.mark.parametrize(
    ("fast", "left_out"), [("AB", "AB"), ("CDE", "AB"), ("AC", "AC")]
)
def test_the_rate_of_the_most_stations(fast, left_out):
    """Whatever the order of the records; the lower of two as frequent."""
    stream = faster(dataset().stream, fast)
    if left_out == "AC":  # (two and two)
        stream = obspy.Stream([tr for tr in stream if tr.stats.station != "E"])
    names = [n for n in NAMES if stream.select(station=n)]
    want = sorted(set(names) - set(left_out))
    for order in (names, names[::-1]):
        given = obspy.Stream([tr for n in order for tr in stream.select(station=n)])
        out, said = run(given)
        assert sorted(used(out)) == want
        (message,) = said[MissingWaveformWarning]
        assert "2 station(s) at another sampling rate" in message
        assert "patch.resample()" in message
        rates = "4 Hz, not 2 Hz" if fast == left_out else "2 Hz, not 4 Hz"
        for name in left_out:
            assert f"XX.{name} (smi:local/isola-test/0: {rates})" in message


def test_stations_that_cannot_be_used_have_no_vote_on_the_rate():
    """Three at the faster rate, whose components are at two positions each or
    that have none, against two that are fine."""
    stream = faster(dataset().stream, "CDE")
    codes = [(s, tr.stats.channel) for s in NAMES for tr in stream.select(station=s)]
    channels = pd.DataFrame(codes, columns=["station", "channel"]).merge(STATIONS)
    channels = channels.assign(location="", depth=0.0)
    north = channels["station"].isin([*"CDE"]) & channels["channel"].str.endswith("N")
    split = channels.assign(latitude=channels["latitude"] + 0.01 * north)
    unknown = channels.assign(
        latitude=channels["latitude"].mask(channels["station"].isin([*"CDE"]))
    )
    alone, _ = run(obspy.Stream([tr for tr in stream if tr.stats.station in "AB"]))
    for stations, warning in (
        (split, StationPositionWarning),
        (unknown, MissingStationWarning),
    ):
        out, said = run(stream, stations)
        assert used(out) == "AB"
        assert set(said) == {warning}
        assert all(f"XX.{name} (" in said[warning][0] for name in "CDE")
        a, b = (x.focal_mechanisms["moment_tensor"].iloc[0][0] for x in (alone, out))
        assert a.tensor == b.tensor


def test_every_reason_of_a_station_left_out():
    a, b, c, d, e = (dataset().stream.select(station=n) for n in NAMES)
    holed = b[0].copy()
    holed.data = np.ma.masked_array(holed.data, np.arange(len(holed)) == 100)
    other = [restated(tr, channel=f"HN{tr.stats.channel[-1]}") for tr in e]
    given = [*a[1:], holed, *b[1:], *c.slice(T0 - 20, T0 + 50), *faster(d, "D")]
    out, said = run(obspy.Stream([*given, *e, *other]))
    assert used(out) == "E"
    text = {m[: m.index(": XX.")]: m for m in said[MissingWaveformWarning]}
    for name, reason in {
        "A": "without three components",
        "B": "with a gap or missing samples (NaN) in the window",
        "C": "do not cover the window",
        "D": "at another sampling rate",
        "E": "with several sensors",
    }.items():
        (message,) = (m for why, m in text.items() if reason in why)
        assert message.startswith("1 station(s) ") and f"XX.{name} (" in message
        assert name != "E" or "XX.E..HNZ" in message
        assert name != "C" or ("0: 100 s)" in message and "window_length=" in message)
    assert len(text) == 5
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
    """Below the ground of a high station they are deeper than ``depths``."""
    stations = STATIONS.assign(elevation=[0.0, 640.0, 0.0, 0.0, 0.0])
    kw = dict(datum=datum, depths=depths)
    if datum:
        kw["receiver_depth"] = 0.0
    out, said = run(dataset().stream, stations, **kw)
    assert not len(out.focal_mechanisms)
    (message,) = said[EventSkippedWarning]
    assert f"(6000 to 10000 m) do not cover the trial depths plus {above}" in message
    assert f"({need} m)" in message
    assert ("give datum= and receiver_depth=0" in message) == (datum is None)
    out, said = run(dataset().stream, stations, datum=0.0, receiver_depth=0.0)
    assert len(out.focal_mechanisms) == 1 and EventSkippedWarning not in said


@pytest.fixture
def windows(monkeypatch):
    """The samples of the windows that `moment_tensors()` takes."""
    monkeypatch.setattr(core, "WINDOW_SAMPLES", 20)
    lengths, original = [], C.records

    def keep(*args, **kw):
        rec = original(*args, **kw)
        lengths.append(rec.data.shape[-1])
        return rec

    monkeypatch.setattr(C, "records", keep)
    return lengths


def test_the_default_window_holds_the_s_waves(windows):
    """The farthest station's distance (58.9 km) over 2000 m/s, as far as all
    records go; and the first samples alone with a covariance matrix."""
    stream = dataset().stream
    _, said = run(stream, window_length=None)
    assert ShortWindowWarning not in said
    _, said = run(stream.slice(T0 - 20, T0 + 25), window_length=None)
    assert ShortWindowWarning not in said
    _, said = run(stream, window_length=None, covariance="toeplitz")
    assert windows == [59, 50, 20]
    # an S wave from 8 km depth takes 10.0 s to the nearest station; the records'
    # first samples are 0.4 s after the origin time
    (message,) = said[ShortWindowWarning]
    assert "(9.9 s; 5 of 5 stations)" in message and "window_length=" in message


def test_a_given_window_that_ends_before_the_s_waves(windows):
    (message,) = run(dataset().stream, window_length=11.5)[1][ShortWindowWarning]
    assert "(11.4 s; 3 of 5 stations)" in message
    assert ShortWindowWarning not in run(dataset().stream, window_length=30.0)[1]
    assert windows == [23, 60]


def test_errors_of_the_centroid_are_not_below_its_grid():
    """A strong signal leaves the probability to one cell; its width is known."""
    out, _ = run(dataset().stream, n_samples=10, data_variance=1e-30)
    row = out.origins.iloc[-1]
    assert row["depth_uncertainty"] == pytest.approx(1000.0 / np.sqrt(12.0))
    assert row["time_uncertainty"] == pytest.approx(0.5 / np.sqrt(12.0))
    kw = dict(depths=[8000.0], time_shift_min=1.0, time_shift_max=1.0)
    out, _ = run(dataset().stream, n_samples=10, **kw)
    assert out.origins.iloc[-1][["depth_uncertainty", "time_uncertainty"]].isna().all()
    # a spread over more cells is kept, and the spacing is that at the best
    nodes = np.array([1.0, 2.0, 6.0, 2.0])
    assert core._at_least_a_cell(9.0, nodes, 0) == 9.0
    assert core._at_least_a_cell(0.1, nodes, 0) == pytest.approx(1 / np.sqrt(12.0))
    assert core._at_least_a_cell(0.1, nodes, 3) == pytest.approx(2.5 / np.sqrt(12.0))
    assert np.isnan(core._at_least_a_cell(np.nan, nodes, 0))


def noisy(stream, scale):
    """``stream`` from 120 s before `T0`, with white noise of ``scale`` of its
    largest sample."""
    rng = np.random.default_rng(3)
    stream = stream.copy().trim(T0 - 120, T0 + 200, pad=True, fill_value=0.0)
    scale *= max(np.abs(tr.data).max() for tr in stream)
    for tr in stream:
        tr.data = tr.data + scale * rng.standard_normal(tr.stats.npts)
    return stream


def test_a_misfit_far_above_the_noise():
    """Only of a solution that something else than the noise misfits."""
    stream = noisy(dataset().stream, 0.02)
    _, said = run(stream, covariance="noise")
    assert PoorFitWarning not in said
    for tr in stream.select(station="E"):
        tr.data = -0.8 * tr.data
    _, said = run(stream, covariance="noise", min_variance_reduction=0.0)
    (message,) = said[PoorFitWarning]
    assert "more than 1.5 times the noise" in message
    assert "errors stated hold the noise only" in message
    _, said = run(stream, min_variance_reduction=0.0)
    assert PoorFitWarning not in said


def test_the_stations_that_fit_worst():
    """A dead one, then one of the wrong polarity."""
    stream = dataset().stream.copy()
    for tr in stream.select(station="[BD]"):
        tr.data = (0.0 if tr.stats.station == "B" else -1.0) * tr.data
    settings = pd.DataFrame({"network": "XX", "station": list(NAMES)})
    settings["use_e"] = [True, True, True, True, False]
    out, said = run(stream, min_variance_reduction=0.99, station_settings=settings)
    (message,) = said[PoorFitWarning]
    (comment,) = out.focal_mechanisms["comments"].iloc[0]
    worst = message[message.index("worst: ") + 7 : -1]
    assert f"; worst fits {worst}" in comment
    fits = [(name, float(vr)) for name, vr in (x.split() for x in worst.split(", "))]
    assert fits[0] == ("XX.B", -np.inf) and fits[1][0] == "XX.D" and fits[1][1] < 0
    assert len(fits) == 3 and fits == sorted(fits, key=lambda x: x[1])


def test_an_offset_of_the_records_is_no_signal():
    """That before the origin time is removed, from the noise too."""
    stream = noisy(dataset().stream, 0.02)
    offset = 10 * max(np.abs(tr.data).max() for tr in stream)
    moved = stream.copy()
    for k, tr in enumerate(moved):
        tr.data = tr.data + (-1) ** k * offset
    for kw in ({}, {"covariance": "noise"}):
        (a, _), (b, _) = (run(st, **kw) for st in (stream, moved))
        a, b = (
            x.focal_mechanisms["moment_tensor"].iloc[0][0].tensor.model_dump()
            for x in (a, b)
        )
        for name in ("m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"):
            assert b[name] == pytest.approx(a[name], abs=1e-9 * np.linalg.norm(TRUTH))
    # nothing before the origin time, nothing to remove
    run(dataset().stream.slice(T0))


def test_the_offset_is_of_the_record_that_begins_earlier():
    """Of two that hold the window, whatever their order."""
    stream = dataset().stream.copy()
    want, _ = run(stream)
    for tr in stream:
        tr.data = tr.data + 1e-5
    short = stream.slice(T0, T0 + 150, nearest_sample=False)
    middle = stream.slice(T0 - 5, T0 + 160, nearest_sample=False)
    a = want.focal_mechanisms["moment_tensor"].iloc[0][0]
    for given in (stream + short, short + stream, short + middle + stream):
        out, said = run(given)
        assert not said
        b = out.focal_mechanisms["moment_tensor"].iloc[0][0]
        assert b.variance_reduction == pytest.approx(a.variance_reduction, abs=1e-3)
        assert b.scalar_moment == pytest.approx(a.scalar_moment, rel=1e-6)


@pytest.mark.parametrize(
    ("since", "missing", "sensor"),
    [
        (-20, (-20, 0), ""),  # nothing for the median
        (-10, (-20, 0), ""),
        (-10, (50, 52), ""),  # in the window
        (0, (50, 52), "10"),
    ],
)
def test_records_with_missing_samples_come_last(since, missing, sensor):
    """Beside a clean one of the channel, or of another sensor, whatever their
    order and however much earlier they begin."""
    stream = dataset().stream.copy()
    for tr in stream:
        tr.data = tr.data + 1e-5 * (not sensor)
    clean = stream.slice(T0 + since, nearest_sample=False).copy()
    want, _ = run(clean)
    for tr in stream:
        t = tr.times(reftime=T0)
        tr.data[(t >= missing[0]) & (t < missing[1])] = np.nan
        tr.stats.location = sensor
    a = want.focal_mechanisms["moment_tensor"].iloc[0][0]
    for given in (stream + clean, clean + stream):
        out, said = run(given)
        assert list(said) == [MissingWaveformWarning] * bool(sensor)
        b = out.focal_mechanisms["moment_tensor"].iloc[0][0]
        assert a.tensor == b.tensor and a.variance_reduction == b.variance_reduction


@pytest.mark.parametrize(("end", "length"), [(200, 59), (25, 50)])
def test_missing_samples_after_the_first_window(windows, end, length):
    """In what is taken for the farthest station too (59 samples, not 20), or as
    far as the record without them goes."""
    stream = dataset().stream.copy()
    vertical = stream[0]
    clean = stream[:1].slice(T0 - 5, T0 + end, nearest_sample=False).copy()
    vertical.data[round((T0 + 20 - vertical.stats.starttime) * RATE)] = np.nan
    want, _ = run(stream[1:] + clean, window_length=None)
    a = want.focal_mechanisms["moment_tensor"].iloc[0][0]
    for given in (stream + clean, clean + stream):
        out, said = run(given, window_length=None)
        b = out.focal_mechanisms["moment_tensor"].iloc[0][0]
        assert a.tensor == b.tensor and a.variance_reduction == b.variance_reduction
        assert MissingWaveformWarning not in said
    assert windows == [length] * 3


@pytest.mark.parametrize(
    ("since", "options"),
    [
        (30.0, {}),  # in the window: the station is left out
        (-5.0, {"covariance": "noise", "noise_duration": 10.0}),  # and here
        (-15.0, {"covariance": "noise"}),  # the noise of all is as short
        (15.0, {"window_length": None}),  # and here the window
    ],
)
def test_missing_samples_are_a_gap(windows, since, options):
    """Half a second of NaN at one station, or masked. (Before, the event had no
    moment tensor: "data must be finite", without the station.)"""
    options = {"window_length": 10.0 if "covariance" in options else 60.0} | options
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
    assert windows[0] == windows[1]
    left_out = "noise_duration" in options or since == 30.0
    assert used(nan) == ("ACDE" if left_out else NAMES)
    if since != 15.0:
        assert any("XX.B (" in message for message in said[MissingWaveformWarning])


@pytest.mark.parametrize("missing", [slice(5, 6), slice(0, 40)])
def test_missing_samples_before_the_origin_time(missing):
    """They are not in the median. Without any other the offset stays, here
    none, as in a record that begins at the origin time."""
    stream = dataset().stream.copy()
    want, _ = run(stream)
    assert np.ceil((T0 - stream[0].stats.starttime) * RATE) == 40
    stream[0].data[missing] = np.nan
    out, said = run(stream)
    assert not said
    a, b = (x.focal_mechanisms["moment_tensor"].iloc[0][0].tensor for x in (want, out))
    assert a == b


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
def test_a_station_that_is_not_used_counts_for_nothing(unused, windows):
    """Three at another rate, the farthest and a dead one among them."""
    stream = faster(dataset().stream, "CDE")
    for tr in stream.select(station="D"):
        tr.data = 0.0 * tr.data
    settings = pd.DataFrame({"network": "XX", "station": list(NAMES)})
    settings[["weight", *USE]] = [1.0, True, True, True]
    settings.loc[2:, list(unused)] = list(unused.values())
    kw = dict(window_length=None, min_variance_reduction=1.0)
    out, said = run(stream, station_settings=settings, **kw)
    assert used(out) == "AB"
    # (B, at 40.1 km, sets the window)
    assert windows == [41] and MissingWaveformWarning not in said
    assert not any(f"XX.{name}" in said[PoorFitWarning][0] for name in "CDE")
    assert out.magnitudes["station_count"].iloc[-1] == 2


def test_another_band_of_the_sensor_used_is_no_news():
    """As BH beside HH is routine (here BX beside XX); another location or
    instrument is named."""
    stream = dataset().stream
    first = stream.select(station="A")
    for code, location, named in (
        ("BX", "", False),
        ("XN", "", True),
        ("BX", "10", True),
    ):
        extra = [
            restated(tr, channel=code + tr.stats.channel[-1], location=location)
            for tr in first
        ]
        _, said = run(obspy.Stream([*stream, *extra]))
        if not named:
            assert MissingWaveformWarning not in said
            continue
        (message,) = said[MissingWaveformWarning]
        assert "with several sensors" in message
        assert message.endswith(
            f"XX.A (smi:local/isola-test/0: XX.A.{location}.{code}Z)"
        )


def test_records_shorter_than_the_default_window():
    """200 s at 2 Hz are too short for 1024 samples; the warning says so."""
    out, said = run(dataset().stream, window_length=None)
    assert not len(out.focal_mechanisms)
    (message,) = said[MissingWaveformWarning]
    assert "(window_length= sets it)" in message and "0: 512 s)" in message


@pytest.mark.parametrize(("freqmax", "coarse"), [(0.1, False), (0.45, True)])
def test_coarse_nodes_are_judged_in_the_band(freqmax, coarse):
    """Nodes 1 km apart: a tenth of the S wavelength of 3500 m/s is 3.5 km at
    0.1 Hz, 0.8 km at 0.45 Hz and 0.7 km at the store's 0.5 Hz."""
    store = greens.wholespace.compute(
        vp=6000.0,
        vs=3500.0,
        density=2700.0,
        source_depths=DEPTHS,
        distances=np.arange(30e3, 62e3, 1e3),
        sampling_rate=RATE,
        max_frequency=0.5,
        duration=60.0,
    )
    _, said = run(records(), store=store, freqmax=freqmax, window_length=40.0)
    assert (CoarseStoreWarning in said) == coarse


def test_a_density_in_g_cm3_is_refused():
    """(It gave Mw 1.99 instead of 3.99.)"""
    model = MODEL.assign(density=MODEL["density"] / 1000)
    with pytest.raises(ValueError, match=r"density: must be in kg/m³ .*at most 3\.3"):
        isola.moment_tensors(event_tables(), STATIONS, model, dataset().stream, **QUICK)
