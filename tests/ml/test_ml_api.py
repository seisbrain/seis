"""seis.pick.model_pick and its siblings, with random weights written as
SeisBench serves weights (tests/oracle_tests/test_ml.py compares
the trained weights with SeisBench)."""

from __future__ import annotations

import subprocess
import sys
import types
import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from ml_helpers import random_state, sharpen
from obspy import UTCDateTime
from seis._seis import ml as _ml
from shared import Unreadable, source_example

import seis
from seis.core import _lanes
from seis.core._schema import PICK_SCHEMA
from seis.core.tables import conform
from seis.pick import (
    _model,
    _registry,
    model_characteristic,
    model_detection,
    model_pick,
)
from seis.pick import weights as W
from seis.warnings import (
    AdjustedWarning,
    MissingWaveformWarning,
    RiskySettingWarning,
    SeisWarning,
)

COLUMNS = [c for c in PICK_SCHEMA if c != "event_id"]
COLUMNS += ["probability", "time_min", "time_max"]
T0 = UTCDateTime(2024, 1, 1)


@pytest.fixture(scope="module")
def data():
    return source_example(n_events=2, n_stations=2, noise_level=0.03).stream


def low(**extra):
    return {"p_threshold": 0.05, "s_threshold": 0.05, **extra}


# ----------------------------------------------------------------- picks


def test_model_pick_gives_the_seisbench_table(synthetic, data):
    picks = model_pick(data, "phasenet", weights="synthetic", **low())
    assert list(picks.columns) == COLUMNS
    assert len(picks)
    assert set(picks["phase_hint"]) <= {"P", "S"}
    assert (picks["channel"] == "HH").all()
    assert set(picks["station"]) <= {"S000", "S001"}
    assert picks["time"].is_monotonic_increasing
    assert (picks["time_min"] <= picks["time"]).all()
    assert (picks["time"] <= picks["time_max"]).all()
    assert (picks["probability"] >= 0.05).all()


def test_a_pick_is_the_peak_of_its_characteristic(synthetic, data):
    picks = model_pick(data, "phasenet", weights="synthetic", **low())
    cf = model_characteristic(data, "phasenet", weights="synthetic").to_obspy()
    for row in picks.itertuples():
        t = UTCDateTime(ns=int(pd.Timestamp(row.time).value))
        found = cf.select(station=row.station, channel=f"PhaseNet_{row.phase_hint}")
        (tr,) = [tr for tr in found if tr.stats.starttime <= t <= tr.stats.endtime]
        i = round((t - tr.stats.starttime) * tr.stats.sampling_rate)
        assert tr.data[i] == np.float32(row.probability)


def test_defaults_come_from_the_weights(synthetic, data):
    defaults = synthetic[("phasenet", "synthetic")]["defaults"]
    a = model_pick(data, "phasenet", weights="synthetic")
    thresholds = {k: defaults[k] for k in ("p_threshold", "s_threshold")}
    settings = {k: defaults[k] for k in _model._SETTINGS}
    assert {*thresholds, *settings} == set(defaults)
    call = dict(weights="synthetic", settings=settings, **thresholds)
    b = model_pick(data, "phasenet", **call)
    pd.testing.assert_frame_equal(
        a.drop(columns=["resource_id", "creation_time"]),
        b.drop(columns=["resource_id", "creation_time"]),
    )


def test_overlap_and_blinding_are_seconds(synthetic, data):
    def run(**settings):
        call = dict(weights="synthetic", settings=settings)
        return model_characteristic(data, "phasenet", **call)

    a = run(blinding=(5, 5))
    b = model_characteristic(data, "phasenet", weights="synthetic")
    later = a[0].get_array("time")[0] - b[0].get_array("time")[0]
    assert later == np.timedelta64(2500, "ms")  # default 2.5 s
    # Without overlap or blinding, each 30.01 s is one window, as predicted alone.
    c = run(overlap=0, blinding=(0, 0))
    order = W.info("phasenet", "synthetic")["component_order"]
    first = data.select(station="S000")
    start = min(tr.stats.starttime for tr in first)
    x = np.stack(
        [first.select(component=k)[0].data[:3001] for k in order]
    )  # every component starts at `start`
    assert all(tr.stats.starttime == start for tr in first[:3])
    entry = synthetic["phasenet", "synthetic"]
    needs = ("component_order", "norm", "norm_axes", "taper")
    network = W._network("phasenet", "synthetic")
    alone = _ml.predict(
        network, x[None].astype("f4"), **{name: entry[name] for name in needs}
    )
    labels = entry["labels"]
    for tr in c.to_obspy().select(station="S000"):
        if tr.stats.starttime == start:
            k = labels.index(tr.stats.channel.split("_")[1])
            np.testing.assert_allclose(
                tr.data[:3001], alone["prediction"][0, k], atol=1e-6
            )
    overlapping = run(blinding=(0, 0))
    assert not np.array_equal(overlapping[0].data[:, :3001], c[0].data[:, :3001])


def test_detections(synthetic, data):
    found = model_detection(
        data, "eqtransformer", weights="synthetic", detection_threshold=0.01
    )
    assert list(found.columns) == COLUMNS
    assert len(found)
    assert (found["phase_hint"] == "").all()
    assert (found["time"] == found["time_min"]).all()
    with pytest.raises(ValueError, match="no detections"):
        model_detection(data, "phasenet", weights="synthetic")


def test_eqtransformer_picks_and_characteristic(synthetic, data):
    picks = model_pick(data, "eqtransformer", weights="synthetic", **low())
    assert list(picks.columns) == COLUMNS
    cf = model_characteristic(data, "eqtransformer", weights="synthetic")
    for patch in cf:
        assert sorted(patch.get_array("channel").tolist()) == [
            "EQTransformer_Detection",
            "EQTransformer_P",
            "EQTransformer_S",
        ]


def test_characteristic_patches(synthetic, data):
    cf = model_characteristic(data, "phasenet", weights="synthetic")
    assert len(cf) == 4  # 2 stations, 2 records each
    names = {"PhaseNet_P", "PhaseNet_S", "PhaseNet_N"}
    for patch in cf:
        assert set(patch.get_array("channel").tolist()) == names
        assert patch.dtype == np.float32 and patch.shape[0] == 3
        assert patch.tr.sampling_rate == 100.0
        np.testing.assert_allclose(patch.data.sum(axis=0), 1, atol=1e-5)  # softmax


def test_a_trace_and_gappy_streams(synthetic, data):
    (one,) = model_characteristic(data[0], "phasenet", weights="synthetic")
    assert one.shape[0] == 3  # Z only, N and E zero
    gappy = data.copy()
    tr = gappy[0]
    masked = np.ma.masked_array(tr.data, mask=np.zeros(tr.stats.npts, bool))
    masked.mask[4000:4100] = True
    gappy[0] = obspy.Trace(masked, tr.stats.copy())
    cf = model_characteristic(gappy, "phasenet", weights="synthetic")
    whole = model_characteristic(data, "phasenet", weights="synthetic")
    assert len(cf) == len(whole)  # N and E cover the gap of Z
    # the first window, alone up to the second's start, has no gap
    np.testing.assert_array_equal(cf[0].data[:, :1500], whole[0].data[:, :1500])
    with pytest.raises(TypeError):
        model_pick([1, 2], "phasenet", weights="synthetic")


# ------------------------------------------------------- patches and files


def forms(st, tmp_path):
    """The records of a stream as a spool in the same order, and as a file."""
    path = tmp_path / "records.mseed"
    st.write(path, "MSEED")
    return seis.spool(st), path


@pytest.fixture
def records(data):
    """Records of int32 from whole microseconds on, as miniSEED keeps them,
    one with a gap."""
    out = obspy.Stream()
    for k, tr in enumerate(data):
        x = (tr.data / np.abs(tr.data).max() * 1e6).astype(np.int32)
        at = UTCDateTime(ns=tr.stats.starttime.ns // 1000 * 1000)
        codes = {n: tr.stats[n] for n in ("network", "station", "channel")}
        new = obspy.Trace(x, {**codes, "sampling_rate": 100.0, "starttime": at})
        parts = [new.slice(at, at + 40), new.slice(at + 41)] if k == 0 else [new]
        out += obspy.Stream(parts)
    return out


def in_order(st, given) -> list[obspy.Trace]:
    """The traces, for a file in an order of their own: it has another."""
    if isinstance(given, seis.Spool):
        return list(st)
    return sorted(st, key=lambda tr: (tr.id, tr.stats.starttime.ns))


def same_rows(one, two):
    """The tables, but for what each call makes anew."""
    ids = ["resource_id", "creation_time"]
    pd.testing.assert_frame_equal(one.drop(columns=ids), two.drop(columns=ids))


@pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
def test_patches_and_files(synthetic, records, tmp_path, model):
    """The results of the same records in a stream."""
    kw = {"weights": "synthetic"}
    want = model_characteristic(records, model, **kw)
    picks = model_pick(records, model, **kw, **low())
    assert len(picks)
    for given in forms(records, tmp_path):
        same_rows(model_pick(given, model, **kw, **low()), picks)
        if model == "eqtransformer":
            same_rows(
                model_detection(given, model, **kw, detection_threshold=0.01),
                model_detection(records, model, **kw, detection_threshold=0.01),
            )
        cf = model_characteristic(given, model, **kw)
        assert isinstance(cf, seis.Spool)
        assert {p.dims for p in cf} == {("seed_id", "time")}
        assert {p.shape[0] for p in cf} == {3}
        pairs = (in_order(st.to_obspy(), given) for st in (cf, want))
        for one, two in zip(*pairs, strict=True):
            assert (one.id, one.stats.starttime.ns) == (two.id, two.stats.starttime.ns)
            assert one.stats.sampling_rate == two.stats.sampling_rate
            assert one.data.dtype == np.float32
            np.testing.assert_array_equal(one.data, two.data)


@pytest.fixture
def reads(monkeypatch):
    """The first sample and the number of samples of each lane that
    `model_pick()` reads, by what it reads at once."""
    read, out = _lanes.Lanes.read, []

    def spied(self, lane, first, count, *again):
        out.append((np.array(first), np.array(count)))
        return read(self, lane, first, count, *again)

    monkeypatch.setattr(_lanes.Lanes, "read", spied)
    return out


def recording(seconds: int, rate: float = 100.0) -> obspy.Stream:
    """One station, int32: noise with bursts, as miniSEED keeps it."""
    rng = np.random.default_rng(4)
    n = int(seconds * rate)
    size = 1 + 40 * np.maximum(0, np.sin(np.arange(n) / rate * 2 * np.pi / 17)) ** 30
    return obspy.Stream(
        obspy.Trace(
            (100 * size * rng.standard_normal(n)).astype(np.int32),
            dict(
                network="XX", station="A", channel=c, sampling_rate=rate, starttime=T0
            ),
        )
        for c in ("HHZ", "HHN", "HHE")
    )


@pytest.fixture
def switching(synthetic, monkeypatch):
    """The random weights, with probabilities that go up and down."""
    networks = {}

    def build(model, weights):
        if model in networks:
            return networks[model]
        entry = synthetic[model, "synthetic"]
        st = recording(120)

        def network(state):
            names = [k for k in state if not k.endswith("num_batches_tracked")]
            return _ml.Network(entry["template"], names, [state[k] for k in names])

        def annotate(state):
            networks[model] = network(state)
            cf = model_characteristic(st, model, weights="synthetic")
            return np.concatenate([patch.data for patch in cf])

        state = random_state(entry["template"], seed=1)
        networks[model] = network(sharpen(entry["template"], state, annotate))
        return networks[model]

    monkeypatch.setattr(W, "_network", build)
    for model in ("phasenet", "eqtransformer"):
        # (what is so small would hardly be the same after a filter)
        monkeypatch.setitem(synthetic[model, "synthetic"], "filter", None)
        build(model, "synthetic")


class TestLongRecordings:
    """The picks of a recording of more samples than are read at a time."""

    PIECE = 60_000

    @pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
    def test_as_the_whole(self, switching, reads, monkeypatch, tmp_path, model):
        """Equal rows, with picks on seams, a gap inside a piece and a channel
        that ends soon after one."""
        functions = [(model_pick, dict(p_threshold=0.5, s_threshold=0.5))]
        if model == "eqtransformer":
            functions += [(model_detection, dict(detection_threshold=0.5))]

        def find(given, **kw):
            return pd.concat(
                f(given, model, weights="synthetic", **thresholds, **kw)
                for f, thresholds in functions
            )

        st = recording(900)
        want = find(st)
        assert len(reads) == len(functions) and len(want) > 100
        reads.clear()
        monkeypatch.setattr(_model, "PIECE", self.PIECE)
        same_rows(find(st), want)
        assert len(reads) > 4 * len(functions)
        assert max(count.sum() for _, count in reads) <= self.PIECE
        # What a read completes ends where the first window of the next but
        # one starts, or before: a pick is on there for one of the two.
        after = np.unique([first[0] for first, _ in reads])
        start, end = (
            (want[name] - pd.Timestamp(T0.datetime)).dt.total_seconds() * 100
            for name in ("time_min", "time_max")
        )
        assert any(((start < at) & (at <= end)).any() for at in after)

        n = int(after[2])
        z, gappy, e = st
        st = obspy.Stream([z, e.slice(T0, T0 + (n + 30) / 100)])
        st += obspy.Stream(
            [gappy.slice(T0, T0 + n / 100 + 10), gappy.slice(T0 + n / 100 + 15)]
        )
        day = tmp_path / "day.mseed"
        st.write(day, "MSEED")
        for given in (st, day):
            for strict in (False, True):
                kw = dict(settings={"strict": strict})
                got = find(given, **kw)
                with monkeypatch.context() as whole:
                    whole.setattr(_model, "PIECE", 10**9)
                    same_rows(got, find(given, **kw))

    def test_day_files(self, switching, reads, monkeypatch, tmp_path):
        """Files that follow each other, or share a sample or more, are one
        recording, of which only what is needed is read."""
        st = recording(900)
        kw = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)
        want = model_pick(st, "phasenet", **kw)
        assert len(want) > 100
        monkeypatch.setattr(_model, "PIECE", self.PIECE)
        for name, shared in (("next", -1), ("same", 0), ("more", 250)):
            folder = tmp_path / name
            folder.mkdir()
            for k, tr in enumerate(st):
                for day in range(3):
                    part = tr.slice(T0 + 300 * day, T0 + 300 * (day + 1) + shared / 100)
                    part.write(folder / f"{k}{day}.mseed", "MSEED")
            files = seis.spool(sorted(folder.iterdir()))
            reads.clear()
            same_rows(model_pick(files, "phasenet", **kw), want)
            assert len(reads) > 4
            assert max(count.sum() for _, count in reads) <= self.PIECE


@pytest.mark.parametrize("piece", [60_000, 10**9])
@pytest.mark.parametrize(("rate", "whole"), [(40.0, 2), (125.0, 5)])
def test_the_last_samples_change_nothing(switching, monkeypatch, piece, rate, whole):
    """A record is resampled without the samples that make no whole one at
    the rate of the model (seis issue #114)."""
    monkeypatch.setattr(_model, "PIECE", piece)
    st = recording(600, rate)
    n = len(st[0])
    assert n % whole == 0

    def cut(npts):
        return obspy.Stream(
            obspy.Trace(tr.data[:npts], dict(tr.stats, npts=npts)) for tr in st
        )

    def find(npts):
        given, kw = cut(npts), dict(weights="synthetic")
        both = dict(p_threshold=0.5, s_threshold=0.5)
        return (
            model_pick(given, "phasenet", **kw, **both),
            model_detection(given, "eqtransformer", **kw, detection_threshold=0.5),
            model_characteristic(given, "phasenet", **kw),
        )

    picks, detections, cf = find(n - whole)
    assert len(picks) > 100 and len(detections)
    for patch in cf:  # (2.5 s at each end are blinded)
        assert patch.shape == (3, round((n - whole) * 100 / rate) - 500)
    for more in range(1, whole):
        others = find(n - whole + more)
        same_rows(others[0], picks)
        same_rows(others[1], detections)
        for one, two in zip(others[2], cf, strict=True):
            np.testing.assert_array_equal(one.data, two.data)
    # A whole number more: the same but for rounding (which these weights make
    # larger, see `switching`), up to the last window.
    times = ["time_min", "time_max", "time"]
    end = pd.Timestamp(T0.datetime) + pd.Timedelta(seconds=560)
    others = find(n)
    one, two = (p[p["time_max"] < end] for p in (others[0], picks))
    both = one.merge(two, on=["phase_hint", *times])
    assert len(both) > 0.999 * max(len(one), len(two))
    values = both["probability_x"], both["probability_y"]
    np.testing.assert_allclose(*values, rtol=0, atol=2e-3)
    for one, two in zip(others[2], cf, strict=True):
        np.testing.assert_allclose(
            one.data[:, :56_000], two.data[:, :56_000], rtol=0, atol=2e-3
        )


@pytest.mark.parametrize("piece", [60_000, 200_000])
def test_a_gap_in_one_component_changes_picks_beside_it_only(
    switching, monkeypatch, piece
):
    """The Fourier resampling of a piece takes other samples across a gap than
    that of the whole: the picks more than a window from it are the same (seis
    issue #155)."""
    z, n, e = recording(900, 40.0)
    gap = T0 + 400, T0 + 420
    st = obspy.Stream([z, n.slice(None, gap[0]), n.slice(gap[1]), e])

    def find():
        found = model_pick(st, weights="synthetic", p_threshold=0.5, s_threshold=0.5)
        start, end = (
            (found[name] - pd.Timestamp(T0.datetime)).dt.total_seconds()
            for name in ("time_min", "time_max")
        )
        away = found[(end < 400 - 30) | (start > 420 + 30)]
        names = ["phase_hint", "time_min", "time", "time_max", "probability"]
        return away[names].reset_index(drop=True)

    want = find()
    monkeypatch.setattr(_model, "PIECE", piece)
    got = find()
    assert len(got) == len(want) > 100
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=0, atol=2e-3)


@pytest.mark.parametrize(
    ("rate", "first", "second"),
    [
        (500_000.0, 1_700_000_000 * 10**9, 1_700_000_030 * 10**9 + 2000),
        (22_000.0, 1700001548267771000, 1700001570239043727),
    ],
)
def test_records_of_short_samples_are_joined(synthetic, rate, first, second):
    """Records of a laboratory that share samples (seis issue #191)."""
    n, shift = int(35 * rate), round((second - first) * rate / 1e9)
    x = np.random.default_rng(0).integers(-1000, 1000, n + shift).astype(np.int32)

    def find(*parts):
        return model_characteristic(
            seis.Spool(
                seis.Patch.from_timeseries(
                    x[a:b],
                    channel="XX.LAB..HHZ",
                    start=np.datetime64(first + round(a * 1e9 / rate), "ns"),
                    step=1 / rate,
                )
                for a, b in parts
            ),
            "phasenet",
            weights="synthetic",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        [got], [want] = find((0, n), (shift, n + shift)), find((0, n + shift))
    assert np.array_equal(got.data, want.data)


def files(st, *parts, step=10_000_000) -> seis.Spool:
    """These parts (first and last sample) of each trace, with samples `step`
    (ns) apart."""
    return seis.Spool(
        seis.Patch.from_timeseries(
            tr.data[a:b],
            channel=tr.id,
            start=np.datetime64(T0.ns + a * step, "ns"),
            step=np.timedelta64(step, "ns"),
        )
        for tr in st
        for a, b in parts
    )


@pytest.mark.parametrize("piece", [60_000, 10**9])
def test_a_clock_within_a_sample(switching, monkeypatch, piece):
    """99.99985 Hz, 0.14 samples late after 900 s, is the 100 Hz of the model:
    the same picks. Files that start by such a clock are joined first."""
    monkeypatch.setattr(_model, "PIECE", piece)
    st = recording(900)
    parts = (0, 30_000), (30_000, 60_250), (60_000, 90_000)
    kw = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)
    want = model_pick(files(st, (0, 90_000)), "phasenet", **kw)
    assert len(want) > 100
    short, late = (files(st, (0, 9000), step=n) for n in (10_000_000, 10_000_600))
    same_rows(*(model_pick(one, "phasenet", **kw) for one in (late, short)))
    whole = files(st, (0, 90_000), step=10_000_015)
    same_rows(model_pick(whole, "phasenet", **kw), want)
    joined = files(st, *parts, step=10_000_015).chunk(time=None)
    assert len(joined) == 3
    same_rows(model_pick(joined, "phasenet", **kw), want)


def drifting(folder, step, n=90_000):
    """A miniSEED file that says 100 Hz, of a recorder that takes a sample every
    ``step`` ns: its records start by the clock."""
    st = obspy.Stream()
    for tr in recording(n / 100):
        for k in range(0, n, 3000):
            piece = tr.slice(T0 + k / 100, T0 + (k + 2999) / 100).copy()
            piece.stats.starttime = UTCDateTime(ns=T0.ns + k * step)
            st += piece
    folder.mkdir()
    st.write(folder / "a.mseed", "MSEED")
    return seis.spool(folder / "a.mseed")


@pytest.mark.parametrize("model", ["phasenet", "a SeisBench object"])
@pytest.mark.parametrize("function", [model_pick, model_characteristic])
def test_a_clock_that_drifts(synthetic, tmp_path, function, model):
    """An error that names the channels where the clock leaves the rate of the
    file by a sample or more, before anything is downloaded; at one rate the
    waveforms go through. 15 parts in a million are 1.3 samples in 900 s."""
    late = drifting(tmp_path / "late", 10_000_150)
    named = model == "phasenet"
    model, kw = (model, dict(weights="synthetic")) if named else (Model(), {})
    match = (
        r"^waveforms: 3 channel\(s\) have a clock that drifts from their sampling "
        r"rate: XX\.A\.\.HHE \(1\.3 samples\).*resample\(time=0\.0[12]\)"
    )
    with pytest.raises(ValueError, match=match):
        function(late, model, **kw)
    assert not any(W.cache_dir().rglob("*.pt.*"))
    assert len(function(late.resample(time=0.01), model, **kw))
    assert len(function(drifting(tmp_path / "good", 10_000_100), model, **kw))


@pytest.mark.parametrize("piece", [60_000, 10**9])
def test_the_rate_that_a_file_states(switching, monkeypatch, tmp_path, piece):
    """SAC files say 119.9999904 Hz for 120: the same picks. A rate without a
    ratio to the model's, as ObsPy reads 75 Hz of SAC (75.0019), is no error."""
    monkeypatch.setattr(_model, "PIECE", piece)
    kw = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)
    st = recording(900, 120.0)
    want = model_pick(st, "phasenet", **kw)
    assert len(want) > 100
    for tr in st:
        tr.write(str(tmp_path / f"{tr.id}.sac"), "SAC")
    files = seis.spool(tmp_path)
    assert _lanes.lanes(files).rate[0] != 120.0
    same_rows(model_pick(files, "phasenet", **kw), want)
    for tr in (odd := recording(900, 75.0)):
        tr.stats.sampling_rate = 75.001875
    assert len(model_pick(odd, "phasenet", **kw)) > 100


@pytest.mark.parametrize("model", ["phasenet", "a SeisBench object"])
def test_strict_needs_an_instrument_with_all_components(synthetic, data, model):
    """HH1 and HH2 are N and E, unless told otherwise."""
    kw = dict(weights="synthetic") if model == "phasenet" else {}
    model = model if kw else Model()
    z, one, two = stream(*((("A", f"HH{c}", 0, 4000, 100.0)) for c in "Z12"))
    strict = {"strict": True}
    match = "^strict: no instrument has all components of the model, ([ZNE](, )?){3}$"
    for given in ([z], [z, one]):
        with pytest.raises(ValueError, match=match):
            model_pick(given, model, settings=strict, **kw)
    model_pick([z, one, two], model, settings=strict, **kw)
    plain = strict | {"flexible_horizontal_components": False}
    with pytest.raises(ValueError, match=match):
        model_pick([z, one, two], model, settings=plain, **kw)


def silent(function, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return function(*args)


@pytest.mark.parametrize("piece", [60_000, 10**9])
class TestTwoInstruments:
    """Of a station, HH at 100 Hz and BH at 40 Hz."""

    @staticmethod
    def picks(patches):
        call = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)
        return model_pick(seis.Spool(patches), **call)

    @staticmethod
    def bh(seconds, step=1 / 40):
        return [
            seis.Patch.from_timeseries(
                tr.data,
                channel=f"XX.A..B{tr.stats.channel[1:]}",
                start=T0.datetime,
                step=step,
            )
            for tr in recording(seconds, 40.0)
        ]

    @pytest.mark.parametrize("ppm", [0.0, 0.02, 0.5])
    def test_each_has_its_clock(self, switching, monkeypatch, piece, ppm):
        """HH is in files that share a second, and the clock of BH drifts by less
        than a sample: that puts no file of HH at odds with the next (a comment on
        seis issue #146)."""
        monkeypatch.setattr(_model, "PIECE", piece)
        parts = [(k, min(k + 30_100, 90_000)) for k in range(0, 90_000, 30_000)]
        hh = files(recording(900), *parts)
        bh = self.bh(900, (1 + ppm * 1e-6) / 40)
        got = silent(self.picks, [*bh, *hh])
        for code, alone in (("HH", hh), ("BH", bh)):
            want = silent(self.picks, alone)
            assert len(want) > 100
            same_rows(got[got["channel"] == code].reset_index(drop=True), want)

    def test_a_step_that_waits(self, switching, monkeypatch, piece):
        """In files of 90 and 100 s: what a step makes of a file is let go before
        the next ones are made."""
        monkeypatch.setattr(_model, "PIECE", piece)
        parts = [(k, k + 9000) for k in range(0, 90_000, 10_000)]
        hh = files(recording(900), *parts)
        bh = [
            p.select(time=(4000 * k, 4000 * (k + 1)), samples=True)
            for k in range(9)
            for p in self.bh(900)
        ]
        waiting, held = seis.Spool([*hh, *bh]).demean(), []
        one_of = _lanes.Lanes._patch

        def patch(lanes, *args):
            out = one_of(lanes, *args)
            held.append(len(lanes._computed))
            return out

        monkeypatch.setattr(_lanes.Lanes, "_patch", patch)
        got = self.picks(waiting)
        assert 0 < max(held) <= (6 if piece == 60_000 else 1)
        same_rows(got, self.picks(waiting.load()))


def test_records_of_two_data_types_are_joined(synthetic):
    st = recording(80)
    one, two = st[2].slice(endtime=T0 + 39.99), st[2].slice(T0 + 40)
    two.data = two.data.astype("f4")
    call = dict(weights="synthetic", **low())
    want = model_pick(st, "phasenet", **call)
    assert len(want)
    parts = obspy.Stream([*st[:2], one, two])
    same_rows(model_pick(parts, "phasenet", **call), want)


def test_errors_name_the_channel(synthetic):
    """Two records that follow each other, at two rates."""
    st = recording(80)
    one, two = st[2].slice(endtime=T0 + 39.99), st[2].slice(T0 + 40)
    two.stats.sampling_rate = 50.0
    for find in (model_pick, model_characteristic):
        with pytest.raises(ValueError, match=r"XX\.A\.\.HHE"):
            find(
                obspy.Stream([*st[:2], one, two]), "eqtransformer", weights="synthetic"
            )


def test_a_patch_of_components(synthetic, data):
    """The three components of a station as one patch, either way round."""
    st = data.select(station="S000")[:3]
    assert len({(tr.stats.starttime.ns, tr.stats.npts) for tr in st}) == 1
    [want] = model_characteristic(st, "phasenet", weights="synthetic")
    patch = seis.Patch.from_obspy(st)
    for given in (patch, patch.transpose("time", "seed_id")):
        [cf] = model_characteristic(given, "phasenet", weights="synthetic")
        names = ["PhaseNet_P", "PhaseNet_S", "PhaseNet_N"]
        assert set(cf.get_array("channel").tolist()) == set(names)
        np.testing.assert_array_equal(cf.data, want.data)
        [p] = seis.spool(cf).select(channel="PhaseNet_P")
        assert p.shape == (1, cf.shape[1])


def test_channels_without_a_component(synthetic, data):
    """A cable: no codes to take components by, or the same for all."""
    time = seis.get_coord(start="2024-01-01", step=0.01, shape=4000)
    coords = {"time": time, "distance": np.arange(3.0)}
    cable = seis.Patch(np.ones((3, 4000)), coords, ("distance", "time"))
    for model in ("phasenet", Model()):
        with (
            pytest.warns(MissingWaveformWarning, match=r"3 channel\(s\) left out"),
            pytest.raises(ValueError, match="no channel to pick"),
        ):
            model_pick(cable, model)
    coded = cable.update_attrs(channel="HHZ", station="A")
    with pytest.raises(ValueError, match="several channels of a patch"):
        model_pick(coded, "phasenet", weights="synthetic")


def test_what_is_left_out_touches_nothing(synthetic, data):
    """Two channels without a code that could not be joined."""
    tr = data[0]
    header = {"network": "XX", "station": "S000"}
    st = obspy.Stream([tr])
    for start, rate in ((0.0, 100.0), (tr.stats.npts / 100, 50.0)):
        header |= {"starttime": tr.stats.starttime + start, "sampling_rate": rate}
        st += obspy.Trace(tr.data, header)
    want = model_characteristic(data[0], "phasenet", weights="synthetic")
    for given in (st, seis.spool(st)):
        with pytest.warns(MissingWaveformWarning, match="2 channel"):
            cf = model_characteristic(given, "phasenet", weights="synthetic")
        assert cf == want
        with pytest.warns(MissingWaveformWarning):
            assert [tr.id for tr in model_seen(given, model_pick)] == [data[0].id]


@pytest.mark.parametrize("rate", [60.0, 1 / 0.07, 99.98, 100.00000000000001])
def test_times_of_annotations(rate):
    """As ObsPy rounds them, at any rate."""
    tr = obspy.Trace(np.zeros(3200, "f4"), {"sampling_rate": rate, "starttime": T0})
    row = ("XX", "A", "", "HH", "PhaseNet_P", T0.ns, rate, tr.data)
    [patch] = _model._spool([row])
    assert patch.get_coord("time") == seis.Patch.from_obspy(tr).get_coord("time")


def test_nothing_to_pick(synthetic):
    """Channels of other components are an error, and no waveforms an empty result
    with one warning, both before the weights are downloaded."""
    log = stream(("A", "LOG", 0, 9, 1.0))
    for function in (model_pick, model_characteristic):
        with pytest.raises(ValueError, match="none of component 1, 2, E, N, Z"):
            function(log, "phasenet", weights="synthetic")
        for given in (obspy.Stream(), seis.Spool([])):
            with pytest.warns(MissingWaveformWarning, match="there are none") as said:
                assert len(function(given, "phasenet", weights="synthetic")) == 0
            assert len(said) == 1
    assert not any(W.cache_dir().rglob("*.pt.*"))


def test_keywords_are_checked(synthetic, data):
    with pytest.raises(TypeError, match="P_threshold"):
        model_pick(data, "phasenet", weights="synthetic", P_threshold=0.1)
    with pytest.raises(TypeError, match="detection_threshold"):
        model_pick(data, "eqtransformer", weights="synthetic", detection_threshold=0.1)
    with pytest.raises(TypeError, match="p_threshold"):
        model_characteristic(data, "phasenet", weights="synthetic", p_threshold=0.1)
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="overlap"):
            model_pick(data, settings={"overlap": bad})
    for bad in ("x", (1,), (1, -1)):
        with pytest.raises(ValueError, match="blinding"):
            model_pick(data, settings={"blinding": bad})
    with pytest.raises(ValueError, match="stacking"):
        model_pick(data, settings={"stacking": "median"})
    with pytest.raises(ValueError, match="threshold"):
        model_pick(data, "phasenet", weights="synthetic", p_threshold=30)
    with pytest.raises(ValueError, match="unknown model"):
        model_pick(data, "gpd")
    with pytest.raises(ValueError, match="unknown weights 'nope'"):
        model_pick(data, "phasenet", weights="nope")
    with pytest.raises(ValueError, match="weights must be a name"):
        model_pick(data, "phasenet", weights=["original"])
    with pytest.raises(TypeError, match="or a SeisBench model, got NoneType"):
        model_pick(data, None)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("strict", "False"),
        ("strict", 1),
        ("flexible_horizontal_components", 0),
        ("stacking", 42),
        ("overlap", -1),
        ("blinding", (1, float("inf"))),
        ("p_threshold", float("nan")),
        ("p_threshold", 1.01),
    ],
)
def test_values_are_checked_before_anything_runs(synthetic, data, key, value):
    W._network.cache_clear()
    given = {key: value} if key == "p_threshold" else {"settings": {key: value}}
    with pytest.raises(ValueError, match=key):
        model_pick(data, "phasenet", weights="synthetic", **given)
    assert not any(W.cache_dir().rglob("*.pt.*"))  # nothing downloaded
    model = Model()
    with pytest.raises(ValueError, match=key):
        model_pick(data, model, **given)
    assert model.calls == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # seconds, whatever SeisBench makes of such numbers (samples, fractions)
        (
            {"overlap": 1500},
            r"^overlap: .*the model's window of 30\.01 s, got 1500",
        ),
        ({"overlap": 30.01}, r"below the model's window of 30\.01 s"),
        ({"blinding": (1e6, 0)}, r"blinding: must leave some of the model's window"),
        ({"blinding": (0, 31.0)}, "leave some"),
        ({"blinding": (15.0, 15.01)}, "leave some"),
    ],
)
def test_durations_are_seconds_within_the_window(synthetic, data, kwargs, match):
    W._network.cache_clear()
    with pytest.raises(ValueError, match=match):
        model_pick(data, "phasenet", weights="synthetic", settings=kwargs)
    assert not any(W.cache_dir().rglob("*.pt.*"))  # nothing downloaded
    # half a window is 15 s, not 0.5 (SeisBench's fraction of a window)
    half = dict(weights="synthetic", settings={"overlap": 15.005})
    assert len(model_characteristic(data, "phasenet", **half))


@pytest.mark.parametrize(
    "function", [model_pick, model_detection, model_characteristic]
)
def test_a_wrong_setting_lists_the_right_ones(function):
    """Of both engines, before the waveforms are read."""
    names = "overlap, blinding, stacking, strict, flexible_horizontal_components"
    match = f"^settings: no 'overlaps'; there are {names}$"
    for model in ("eqtransformer", Model()):
        with pytest.raises(ValueError, match=match):
            function(Unreadable(), model, settings={"overlaps": 1})


def test_the_stream_is_checked_before_anything_runs(synthetic):
    W._network.cache_clear()
    with pytest.raises(TypeError, match="from_timeseries"):
        model_pick(np.zeros(3), "phasenet", weights="synthetic")
    assert not any(W.cache_dir().rglob("*.pt.*"))  # nothing downloaded


def test_weights_that_find_no_p(data):
    """SeisBench's threshold for P of iquique is above 1: give one, to its
    object as well."""
    assert _registry.WEIGHTS["phasenet", "iquique"]["defaults"]["p_threshold"] > 1
    with pytest.raises(ValueError, match=r"from 0 to 1, got 1\.12.*, the default of"):
        model_pick(data, "phasenet", weights="iquique")
    model = Model()
    model.default_args = {"P_threshold": 1.12, "S_threshold": 0.14}
    with pytest.raises(ValueError, match=r"^p_threshold: .*1\.12.*, the default of"):
        model_pick(data, model)
    model_pick(data, model, p_threshold=0.2)
    assert model.calls == [{"P_threshold": 0.2, "S_threshold": 0.14}]


def warned(f, *args, **kwargs):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        f(*args, **kwargs)
    ours = [w for w in seen if issubclass(w.category, SeisWarning)]
    kinds = [w.category for w in ours]
    assert len(kinds) == len(set(kinds))  # one warning per kind and call
    assert SeisWarning not in kinds  # always a kind of it
    assert all(w.filename == __file__ for w in ours)  # pointing at the caller
    return {w.category: str(w.message) for w in ours}


def stream(*specs):
    """Traces of (station, channel, start offset (s), samples, rate)."""
    rng = np.random.default_rng(3)
    out = obspy.Stream()
    for sta, cha, offset, n, rate in specs:
        header = {
            "network": "XX",
            "station": sta,
            "channel": cha,
            "sampling_rate": rate,
            "starttime": T0 + offset,
        }
        out += obspy.Trace(rng.standard_normal(n), header)
    return out


def test_warnings_name_what_seisbench_warns_about(synthetic):
    short = stream(("A", "HHZ", 0, 500, 100.0), ("B", "HHZ", 0, 4000, 100.0))
    notes = warned(model_characteristic, short, "phasenet", weights="synthetic")
    assert "shorter than the model's window" in notes[MissingWaveformWarning]
    both = stream(*[("A", c, 0, 4000, 100.0) for c in ("HHZ", "HHN", "HHE", "HH1")])
    notes = warned(model_characteristic, both, "phasenet", weights="synthetic")
    assert set(notes) == {RiskySettingWarning}
    assert notes[RiskySettingWarning].startswith("1 station(s) have both")
    assert "XX.A." in notes[RiskySettingWarning]
    clash = stream(("A", "HHZ", 0, 4000, 100.0), ("A", "HHZ", 10, 4000, 100.0))
    notes = warned(model_characteristic, clash, "phasenet", weights="synthetic")
    assert "disagreed" in notes[MissingWaveformWarning]


def test_nan_samples_are_named(synthetic):
    """With the time that is lost: windows of 3001 samples begin every 1501, and
    all but the 250 at each end count. The two that hold the NaN alone give the
    samples 4252 to 6253."""
    st = stream(("A", "HHZ", 0, 15000, 100.0))
    assert not warned(model_pick, st, "phasenet", weights="synthetic")
    st[0].data[5000:5010] = np.nan
    for function in (model_pick, model_characteristic):
        notes = warned(function, st, "phasenet", weights="synthetic")
        assert notes == {
            MissingWaveformWarning: "1 instrument(s) not annotated where the "
            "model's window holds a NaN: XX.A..HH (20 s)"
        }


def test_the_stations_a_warning_lists_are_capped(synthetic):
    specs = [
        (f"S{i:02d}", c, 0, 3001, 100.0)
        for i in range(25)
        for c in ("HHZ", "HHN", "HH1")
    ]
    notes = warned(
        model_characteristic, stream(*specs), "phasenet", weights="synthetic"
    )
    text = notes[RiskySettingWarning]
    assert text.startswith("25 station(s)") and text.endswith("and 5 more")
    with warnings.catch_warnings():  # each kind filtered on its own
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", RiskySettingWarning)
        model_characteristic(stream(*specs), "phasenet", weights="synthetic")


def test_a_band_pass_above_nyquist_becomes_a_high_pass(synthetic, monkeypatch):
    entry = dict(synthetic[("phasenet", "synthetic")])
    entry["filter"] = (1.0, 45.0, 2, True)
    monkeypatch.setitem(_registry.WEIGHTS, ("phasenet", "synthetic"), entry)
    slow = stream(("A", "HHZ", 0, 2000, 50.0))
    notes = warned(model_characteristic, slow, "phasenet", weights="synthetic")
    assert "high-pass" in notes[AdjustedWarning]


# ----------------------------------------------------------- SeisBench path


class Model:
    """A SeisBench model object: records the keywords it is given."""

    sampling_rate = 50.0

    def __init__(self, detections=True):
        self.calls = []
        self.detections = detections

    def annotate(self, stream, **kwargs):
        self.calls.append(kwargs)
        out = obspy.Stream()
        for tr in stream:
            header = tr.stats.copy()
            header.channel = "PhaseNet_P"
            out += obspy.Trace(np.zeros(tr.stats.npts, dtype="f4"), header)
        return out

    def classify(self, stream, **kwargs):
        self.calls.append(kwargs)
        pick = types.SimpleNamespace(
            trace_id="XX.A.",
            start_time=T0,
            end_time=T0 + 1,
            peak_time=T0 + 0.5,
            peak_value=0.9,
            phase="P",
            polarity=None,
        )
        out = types.SimpleNamespace(picks=[pick])
        if self.detections:
            out.detections = [
                types.SimpleNamespace(
                    trace_id="XX.A.", start_time=T0, end_time=T0 + 2, peak_value=0.7
                )
            ]
        return out


def model_seen(given, function) -> obspy.Stream:
    """What ``function`` gives a SeisBench model of ``given``, nothing if it
    does not call it."""
    seen, model = [], Model()
    for name in ("annotate", "classify"):
        call = getattr(model, name)
        setattr(model, name, lambda st, call=call: (seen.append(st), call(st))[1])
    function(given, model)
    assert len(seen) < 2
    return sum(seen, obspy.Stream())


def test_a_seisbench_object_takes_the_same_keywords(data):
    model = Model()
    settings = {"overlap": 10, "blinding": (1, 2)}
    picks = model_pick(data, model, p_threshold=0.2, settings=settings)
    assert model.calls[-1] == {
        "P_threshold": 0.2,
        "overlap": 500,
        "blinding": (50, 100),
    }
    assert list(picks.columns) == COLUMNS
    found = model_detection(data, model, detection_threshold=0.4)
    assert model.calls[-1] == {"detection_threshold": 0.4}
    assert found["probability"].tolist() == [0.7]
    cf = model_characteristic(data, model, settings={"stacking": "max"})
    assert model.calls[-1] == {"stacking": "max"}
    assert sum(patch.shape[0] for patch in cf) == len(data)


def test_a_seisbench_object_gets_the_stream_seis_annotates(data):
    model = Model()
    seen = []
    model.classify = lambda stream, **kw: (
        seen.append(stream),
        Model().classify(stream),
    )[1]
    model_pick(data[0], model)
    assert len(seen[-1]) == 1  # a Trace
    gappy = data.copy()
    tr = gappy[0]
    masked = np.ma.masked_array(tr.data, mask=np.zeros(tr.stats.npts, bool))
    masked.mask[4000:4100] = True
    gappy[0] = obspy.Trace(masked, tr.stats.copy())
    model_pick(gappy, model)
    assert len(seen[-1]) == len(data) + 1  # split at the gap
    assert not any(np.ma.isMaskedArray(t.data) for t in seen[-1])


@pytest.mark.parametrize(
    "function", [model_pick, model_detection, model_characteristic]
)
def test_a_seisbench_object_takes_patches_and_files(records, tmp_path, function):
    """It is given the same plain traces."""
    want = model_seen(records, function)
    assert len(want) == len(records)
    for form in forms(records, tmp_path):
        seen = model_seen(form, function)
        assert type(seen) is obspy.Stream
        pairs = (in_order(st, form) for st in (seen, want))
        for one, two in zip(*pairs, strict=True):
            assert (one.id, one.stats.starttime.ns) == (two.id, two.stats.starttime.ns)
            assert type(one) is obspy.Trace and one.data.flags.writeable
            np.testing.assert_array_equal(one.data, two.data)
    assert isinstance(model_characteristic(form, Model()), seis.Spool)


def test_a_seisbench_object_needs_no_rate_without_durations(data):
    model = Model()
    del Model.sampling_rate
    try:
        model_pick(data, model, p_threshold=0.2)
        with pytest.raises(AttributeError):
            model_pick(data, model, settings={"overlap": 1})
    finally:
        Model.sampling_rate = 50.0


def test_detections_cite_eqtransformer_only():
    from seis import citations

    keys = {r.key for r in citations.of(model_detection)}
    assert "mousavi2020eqtransformer" in keys and "zhu2019phasenet" not in keys
    assert "zhu2019phasenet" in {r.key for r in citations.of(model_pick)}


def test_a_seisbench_object_is_checked(data):
    for f in (model_pick, model_detection, model_characteristic):
        with pytest.raises(ValueError, match="weights: is for a named model"):
            f(data, Model(), weights="original")
    with pytest.raises(ValueError, match="Model gives no detections"):
        model_detection(data, Model(detections=False))


def a_pick(station="A", phase=None, peak=None, start=None, end=None, **values):
    """SeisBench's `Pick`; times are seconds after T0."""
    of = {"peak_time": peak, "start_time": start, "end_time": end}
    of = {name: None if t is None else T0 + t for name, t in of.items()}
    of |= {"trace_id": f"XX.{station}.", "phase": phase}
    more = {"peak_value": None, "polarity": None} | values
    return types.SimpleNamespace(**of, **more)


def test_the_picks_of_a_seisbench_object(data):
    """In the order of time, with SeisBench's polarities; what a pick lacks (a
    polarity model gives a peak only) is missing."""
    model = Model()
    found = [
        a_pick("B", "S", 5, 4.9, 5.3, peak_value=0.6, polarity="D"),
        a_pick("A", "P", 2, 1.9, 2.4, peak_value=0.9, polarity="U"),
        a_pick("A", "P", start=3, polarity="N"),
        a_pick("C", peak=9),
    ]
    model.classify = lambda stream, **_: types.SimpleNamespace(picks=found)
    picks = model_pick(data[:1], model)
    conform(picks.assign(event_id="smi:local/e"), "picks")

    def after(name):
        return (picks[name] - pd.Timestamp(T0.datetime)).dt.total_seconds().tolist()

    assert after("time") == [2.0, 3.0, 5.0, 9.0]
    np.testing.assert_equal(after("time_min"), [1.9, 3.0, 4.9, np.nan])
    np.testing.assert_equal(after("time_max"), [2.4, np.nan, 5.3, np.nan])
    np.testing.assert_equal(picks["probability"].tolist(), [0.9, np.nan, 0.6, np.nan])
    assert picks["station"].tolist() == ["A", "A", "B", "C"]
    assert picks["phase_hint"].tolist() == ["P", "P", "S", ""]
    polarities = ["positive", "undecidable", "negative", ""]
    assert picks["polarity"].tolist() == polarities
    assert set(picks["channel"]) == {data[0].stats.channel[:2]}
    found.clear()
    empty = model_pick(data[:1], model)
    assert empty.empty and empty.dtypes.equals(picks.dtypes)


def test_the_outputs_of_a_seisbench_object_are_channels_of_a_patch(data):
    model = Model()
    plain = Model().annotate

    def annotate(stream, **_):
        out = plain(stream) + plain(stream)
        out[-1].stats.channel = "PhaseNet_S"
        return out

    model.annotate = annotate
    [cf] = model_characteristic(data[:1], model)
    assert cf.shape == (2, data[0].stats.npts)
    assert cf.get_array("channel").tolist() == ["PhaseNet_P", "PhaseNet_S"]


def test_no_torch_on_import():
    code = "import sys, seis.pick; print({'torch', 'seisbench'} & {*sys.modules})"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "set()"


def test_picks_associate():
    """The table goes to an associator as it is: the example's P and S picks, as
    of a model, give its events."""
    from seis import examples
    from seis.associate import octo

    ex = examples.load()
    model = Model()
    model.classify = lambda stream, **_: types.SimpleNamespace(
        picks=[
            a_pick(r.station, r.phase_hint, r.time.timestamp() - T0.timestamp)
            for r in ex.catalog.picks.itertuples()
        ]
    )
    picks = model_pick(stream(("A", "HHZ", 0, 9, 1.0)), model)
    events = octo.associate(picks, ex.inventory, ex.model).catalog
    assert len(events.events) == len(ex.truth)
