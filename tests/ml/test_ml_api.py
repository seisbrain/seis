"""seis.pick.model_pick and its siblings, with random weights written as
SeisBench serves weights (tests/oracle_tests/test_ml.py compares
the trained weights with SeisBench)."""

from __future__ import annotations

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
from shared import source_example

import seis
from seis.core import _lanes
from seis.pick import (
    _model,
    _registry,
    model_characteristic,
    model_characteristic_arrays,
    model_detection,
    model_detection_arrays,
    model_pick,
    model_pick_arrays,
    seisbench,
)
from seis.pick import weights as W
from seis.warnings import (
    ChannelSkippedWarning,
    ModelComponentsWarning,
    ModelDataSkippedWarning,
    ModelPreprocessingWarning,
    SeisWarning,
)

COLUMNS = list(seisbench.picks_table([]).columns)
T0 = UTCDateTime(2024, 1, 1)


@pytest.fixture(scope="module")
def data():
    return source_example(n_events=2, n_stations=2, noise=0.03).stream


def low(**extra):
    return {"p_threshold": 0.05, "s_threshold": 0.05, **extra}


# ----------------------------------------------------------------- picks


def test_model_pick_gives_the_seisbench_table(synthetic, data):
    picks = model_pick(data, "phasenet", weights="synthetic", **low())
    assert list(picks.columns) == COLUMNS
    assert len(picks)
    assert set(picks["phase_hint"]) <= {"P", "S"}
    assert (picks["channel"] == "").all()
    assert set(picks["station"]) <= {"S000", "S001"}
    assert picks["time"].is_monotonic_increasing
    assert (picks["start_time"] <= picks["time"]).all()
    assert (picks["time"] <= picks["end_time"]).all()
    assert (picks["strength"] >= 0.05).all()


def test_a_pick_is_the_peak_of_its_characteristic(synthetic, data):
    picks = model_pick(data, "phasenet", weights="synthetic", **low())
    cf = model_characteristic(data, "phasenet", weights="synthetic").to_obspy()
    for row in picks.itertuples():
        t = UTCDateTime(ns=int(pd.Timestamp(row.time).value))
        found = cf.select(station=row.station, channel=f"PhaseNet_{row.phase_hint}")
        (tr,) = [tr for tr in found if tr.stats.starttime <= t <= tr.stats.endtime]
        i = round((t - tr.stats.starttime) * tr.stats.sampling_rate)
        assert tr.data[i] == np.float32(row.strength)


def test_defaults_come_from_the_weights(synthetic, data):
    defaults = synthetic[("phasenet", "synthetic")]["defaults"]
    a = model_pick(data, "phasenet", weights="synthetic")
    b = model_pick(data, "phasenet", weights="synthetic", **defaults_of(defaults))
    pd.testing.assert_frame_equal(
        a.drop(columns=["resource_id", "creation_time"]),
        b.drop(columns=["resource_id", "creation_time"]),
    )


def defaults_of(defaults):
    return {k: v for k, v in defaults.items() if k != "detection_threshold"}


def test_overlap_and_blinding_are_seconds(synthetic, data):
    a = model_characteristic(data, "phasenet", weights="synthetic", blinding=(5, 5))
    b = model_characteristic(data, "phasenet", weights="synthetic")
    later = a[0].get_array("time")[0] - b[0].get_array("time")[0]
    assert later == np.timedelta64(2500, "ms")  # default 2.5 s
    # Without overlap or blinding, each 30.01 s is one window, as predicted alone.
    c = model_characteristic(
        data, "phasenet", weights="synthetic", overlap=0, blinding=(0, 0)
    )
    order = W.info("phasenet", "synthetic")["component_order"]
    first = data.select(station="S000")
    start = min(tr.stats.starttime for tr in first)
    x = np.stack(
        [first.select(component=k)[0].data[:3001] for k in order]
    )  # every component starts at `start`
    assert all(tr.stats.starttime == start for tr in first[:3])
    alone = model_characteristic_arrays(x, "phasenet", weights="synthetic")
    labels = alone["label"].to_pylist()
    for tr in c.to_obspy().select(station="S000"):
        if tr.stats.starttime == start:
            k = labels.index(tr.stats.channel.split("_")[1])
            np.testing.assert_allclose(
                tr.data[:3001], alone["probability"][0, k], atol=1e-6
            )
    overlapping = model_characteristic(
        data, "phasenet", weights="synthetic", blinding=(0, 0)
    )
    assert not np.array_equal(overlapping[0].data[:, :3001], c[0].data[:, :3001])


def test_detections(synthetic, data):
    found = model_detection(
        data, "eqtransformer", weights="synthetic", detection_threshold=0.01
    )
    assert list(found.columns) == COLUMNS
    assert len(found)
    assert (found["phase_hint"] == "").all()
    assert (found["time"] == found["start_time"]).all()
    with pytest.raises(ValueError, match="no detection output"):
        model_detection(data, "phasenet", weights="synthetic")


def test_eqtransformer_picks_and_characteristic(synthetic, data):
    picks = model_pick(data, "eqtransformer", weights="synthetic", **low())
    assert list(picks.columns) == COLUMNS
    cf = model_characteristic(data, "eqtransformer", weights="synthetic")
    for patch in cf:
        assert sorted(patch.get_array("channel").to_pylist()) == [
            "EQTransformer_Detection",
            "EQTransformer_P",
            "EQTransformer_S",
        ]


def test_characteristic_patches(synthetic, data):
    cf = model_characteristic(data, "phasenet", weights="synthetic")
    assert len(cf) == 4  # 2 stations, 2 records each
    names = {"PhaseNet_P", "PhaseNet_S", "PhaseNet_N"}
    for patch in cf:
        assert set(patch.get_array("channel").to_pylist()) == names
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
            for name in ("start_time", "end_time")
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
                got = find(given, strict=strict)
                with monkeypatch.context() as whole:
                    whole.setattr(_model, "PIECE", 10**9)
                    same_rows(got, find(given, strict=strict))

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
    times = ["start_time", "end_time", "time"]
    end = pd.Timestamp(T0.datetime) + pd.Timedelta(seconds=560)
    others = find(n)
    one, two = (p[p["end_time"] < end] for p in (others[0], picks))
    both = one.merge(two, on=["phase_hint", *times])
    assert len(both) > 0.999 * max(len(one), len(two))
    strengths = both["strength_x"], both["strength_y"]
    np.testing.assert_allclose(*strengths, rtol=0, atol=2e-3)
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
            for name in ("start_time", "end_time")
        )
        away = found[(end < 400 - 30) | (start > 420 + 30)]
        names = ["phase_hint", "start_time", "time", "end_time", "strength"]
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


class Clock:
    """A clock at ``T0`` that takes ``steps`` (ns) for 10 ms, each of them for
    five minutes."""

    def __init__(self, *steps: int):
        self.steps = steps

    def time(self, sample) -> np.ndarray:
        """When it counts a sample at 100 Hz (ns)."""
        counted = 30_000 * np.arange(len(self.steps) + 1)
        since = np.interp(sample, counted, 30_000 * np.cumsum([0, *self.steps]))
        return T0.ns + np.rint(since).astype(np.int64)

    def patch(self, tr: obspy.Trace, first: int, last: int) -> seis.Patch:
        """These samples of a trace, with the interval of the first of them."""
        p = seis.Patch.from_obspy(tr)
        samples = p.data[..., first:last]
        coords = {name: (p.coords.dim_map[name], c) for name, c in p.coords.items()}
        coords["time"] = seis.get_coord(
            start=np.datetime64(int(self.time(first)), "ns"),
            step=np.timedelta64(self.steps[first // 30_000], "ns"),
            shape=samples.shape[-1],
        )
        return seis.Patch(samples, coords, p.dims, dict(p.attrs))

    def spool(self, st: obspy.Stream, *parts) -> seis.Spool:
        """Parts (first and last sample) of each trace, or the same of all."""
        parts = parts if len(parts) == len(st) else parts * len(st)
        return seis.Spool(
            self.patch(tr, *part)
            for tr, of in zip(st, parts, strict=True)
            for part in of
        )


EXACT = Clock(*[10_000_000] * 3)
SLOW, FAST = Clock(*[10_000_015] * 3), Clock(*[9_999_985] * 3)
ALL = [(0, 90_000)]
PARTS = {
    "whole": [ALL],
    "files": [[(0, 30_000), (30_000, 60_000), (60_000, 90_000)]],
    "files that share samples": [[(0, 30_250), (30_000, 60_250), (60_000, 90_000)]],
    "a gap in one component": [ALL, [(0, 30_000), (45_000, 90_000)], ALL],
}


def same_but_for_the_clock(got, want, clock):
    """The picks of an exact clock, at the times of another one."""
    for name in ("time", "start_time", "end_time"):
        sample = (want[name].astype("int64") - T0.ns) / 1e7
        off = got[name].astype("int64") - clock.time(sample)
        # (picks of an exact clock are at whole samples to the microsecond)
        assert off.abs().max() <= 1100
        got, want = got.drop(columns=name), want.drop(columns=name)
    same_rows(got, want)


@pytest.mark.parametrize("piece", [60_000, 10**9])
@pytest.mark.parametrize(
    ("clock", "parts"),
    [(clock, name) for clock in (SLOW, FAST) for name in PARTS]
    # (the rate of each file is fitted to its own time stamps)
    + [(Clock(10_000_015, 10_000_012, 10_000_016), name) for name in list(PARTS)[1:3]],
)
def test_clocks_that_drift(switching, monkeypatch, piece, clock, parts):
    """99.99985 Hz is 100 Hz on another clock: the picks of an exact one, at
    the times of that clock. The station beside it is on time."""
    monkeypatch.setattr(_model, "PIECE", piece)
    st = recording(900)
    beside = st.copy()
    for tr in beside:
        tr.stats.station = "B"
    kw = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)

    def find(clock):
        given = [*clock.spool(st, *PARTS[parts]), *EXACT.spool(beside, ALL)]
        with warnings.catch_warnings():
            warnings.simplefilter("error", ModelDataSkippedWarning)
            found = model_pick(seis.Spool(given), "phasenet", **kw)
        return (found[found["station"] == s].reset_index(drop=True) for s in "AB")

    (got, other), (want, same) = find(clock), find(EXACT)
    assert len(want) > 100 and len(same) > 100
    same_rows(other, same)
    same_but_for_the_clock(got, want, clock)


@pytest.mark.parametrize("piece", [60_000, 10**9])
@pytest.mark.parametrize("front", ["one file only", "1 Hz", "years before"])
def test_the_clock_is_not_the_first_channels(switching, monkeypatch, piece, front):
    """The first channel of a station may have fewer records than the others,
    none that the model reads, or one from before the recorder's clock was
    set: the clock is that of the longest records."""
    monkeypatch.setattr(_model, "PIECE", piece)
    st = recording(900)
    files = PARTS["files that share samples"][0]
    kw = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)

    def find(clock):
        if front == "one file only":
            given = [*clock.spool(st, files[:1], files, files)]
        else:
            n, start, rate = {
                "1 Hz": (900, T0 - 0.4, 1.0),
                "years before": (10, UTCDateTime(1980, 1, 1), 100.0),
            }[front]
            header = {name: st[0].stats[name] for name in ("network", "station")}
            header |= {"channel": "LDO", "starttime": start, "sampling_rate": rate}
            other = obspy.Trace(np.arange(n, dtype=np.int32), header)
            given = [seis.Patch.from_obspy(other), *clock.spool(st, files)]
        with warnings.catch_warnings():
            warnings.simplefilter("error", ModelDataSkippedWarning)
            return model_pick(seis.Spool(given), "phasenet", **kw)

    clock = Clock(10_000_015, 10_000_012, 10_000_016)
    got, want = find(clock), find(EXACT)
    assert len(want) > 50
    same_but_for_the_clock(got, want, clock)


def silent(function, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return function(*args)


@pytest.mark.parametrize("piece", [60_000, 10**9])
class TestInstrumentsTakeTurns:
    """Two instruments of a station, HH at 100 Hz and BH at 40 Hz."""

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

    def test_the_gaps_of_the_first_cost_nothing(self, switching, monkeypatch, piece):
        """20 s are missing every two minutes (seis issue #146): beside the picks
        of HH are those of BH in its gaps."""
        monkeypatch.setattr(_model, "PIECE", piece)
        hh = EXACT.spool(
            recording(900), [(k, k + 10_000) for k in range(0, 90_000, 12_000)]
        )
        bh = self.bh(900)

        def seconds(found, first, last):
            """Of what is picked from `first` to `last` of each two minutes,
            but for 2 s at either end, the times when it starts and ends."""
            start, end = (
                (found[name] - pd.Timestamp(T0.datetime)).dt.total_seconds()
                for name in ("start_time", "end_time")
            )
            since = (start - first) % 120
            inside = (since > 2) & (since + end - start < last - first - 2)
            return found[inside & (start > 5) & (end < 850)].reset_index(drop=True)

        with pytest.warns(ChannelSkippedWarning, match=r"XX\.A\. \(HH, BH\)"):
            both = self.picks([*hh, *bh])
        for alone, first, last in ((hh, 2.5, 97.5), (bh, 97.5, 122.5)):
            want = seconds(self.picks(alone), first, last)
            got = seconds(both, first, last)
            assert len(got) == len(want) > 20
            # (resampled in pieces, BH is the same but for rounding)
            close = dict(atol=2e-3, rtol=0)
            names = ["phase_hint", "start_time", "time", "end_time", "strength"]
            got, want = got[names], want[names]
            pd.testing.assert_frame_equal(got, want, check_exact=False, **close)

    @pytest.mark.parametrize("ppm", [0.0, 0.02, 0.5])
    def test_each_has_its_clock(self, switching, monkeypatch, piece, ppm):
        """HH is in files that share a second, at the rate that they state, and
        the rate of BH is fitted: that puts no file of HH at odds with the next (a
        comment on seis issue #146)."""
        monkeypatch.setattr(_model, "PIECE", piece)
        files = [(k, min(k + 30_100, 90_000)) for k in range(0, 90_000, 30_000)]
        hh = EXACT.spool(recording(900), files)
        bh = self.bh(900, (1 + ppm * 1e-6) / 40)
        want = silent(self.picks, hh)
        with pytest.warns(ChannelSkippedWarning) as caught:
            got = self.picks([*bh, *hh])
        assert len(caught) == 1 and len(want) > 100
        same_rows(got, want)
        assert len(silent(self.picks, bh)) > 100

    def test_a_step_that_waits(self, switching, monkeypatch, piece):
        """BH is in files, of which a part is read beside each gap of HH: what a
        step makes of a file is let go before the next one is made."""
        monkeypatch.setattr(_model, "PIECE", piece)
        hh = EXACT.spool(
            recording(900), [(k, k + 9000) for k in range(0, 90_000, 10_000)]
        )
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
        with pytest.warns(ChannelSkippedWarning):
            got = self.picks(waiting)
        assert 0 < max(held) <= (6 if piece == 60_000 else 1)
        with pytest.warns(ChannelSkippedWarning):
            same_rows(got, self.picks(waiting.load()))

    def test_what_goes_on_is_found_once(self, switching, monkeypatch, piece):
        """Where another instrument takes over."""
        monkeypatch.setattr(_model, "PIECE", piece)
        hh = [(k, k + 12_000) for k in range(0, 90_000, 15_000)]
        with pytest.warns(ChannelSkippedWarning):
            found = model_detection(
                [*EXACT.spool(recording(900), hh), *self.bh(900)],
                "eqtransformer",
                weights="synthetic",
                detection_threshold=0.5,
            )
        start, end = (
            (found[name] - pd.Timestamp(T0.datetime)).dt.total_seconds().to_numpy()
            for name in ("start_time", "end_time")
        )
        joints = np.array([150 * k + at for k in range(6) for at in (5, 115)])[1:]
        near = [(start <= at + 0.02) & (end >= at - 0.02) for at in joints]
        assert [k.sum() for k in near] == [k.any() for k in near]
        across = [(start < at - 0.1) & (end > at + 0.1) for at in joints]
        assert np.sum(across) > 1


def test_rates_without_the_drift():
    """Round rates before ratios of large numbers, and those before none."""
    near = _model._without_drift
    for rate in (200.0, 66.67, 99.98, 40.96, 51.2, 125.0, 0.01):
        for off in (0.0, 1e-8, -5e-8, 1.9e-6, -1.9e-6):
            assert near(rate * (1 + off), 100.0) == rate
    assert near(200 / 3 * (1 + 1e-6), 100.0) == pytest.approx(200 / 3, rel=1e-13)
    assert near(99.991, 100.0) == near(100.009, 100.0) == 100.0
    for rate in (99.95, 200.003, 100 / 3):
        assert near(rate, 100.0) == rate


def test_a_fitted_rate_finds_the_same_picks(switching):
    """Files that state 100 Hz are read at the rate that fits their time
    stamps, here 2 and 20 ppm slow: the same samples, so the same picks, later
    by the drift."""
    st = recording(900)
    kw = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)
    want = model_pick(EXACT.spool(st, ALL), "phasenet", **kw)
    assert len(want) > 100
    for rate in (99.9998, 99.998):
        clock = Clock(*[round(1e9 / rate)] * 3)
        got = model_pick(clock.spool(st, ALL), "phasenet", **kw)
        same_but_for_the_clock(got, want, clock)


@pytest.mark.parametrize(
    ("rate", "step"),
    # (the first is farther off than a rate that is not stated may be)
    [(100.0, 10_005_000), (200.0, 5_000_011), (200.0, 5_000_100)],
)
def test_what_is_read_goes_by_the_stated_rate(switching, rate, step):
    """Read as it is or decimated, however far the clock drifted in a file
    that states 100 or 200 Hz: the same picks, later by the drift."""
    st = recording(450, rate)
    kw = dict(weights="synthetic", p_threshold=0.5, s_threshold=0.5)
    drifted = []
    for patch in seis.spool(st):
        coords = {
            name: (patch.coords.dim_map[name], c) for name, c in patch.coords.items()
        }
        coords["time"] = seis.get_coord(
            start=coords["time"][1].min(),
            step=np.timedelta64(step, "ns"),
            shape=patch.shape[-1],
        )
        attrs = {"sample_rate": rate}
        drifted.append(seis.Patch(patch.data, coords, patch.dims, attrs))
    got = model_pick(seis.Spool(drifted), "phasenet", **kw)
    want = model_pick(st, "phasenet", **kw)
    assert len(want) > 50
    late = (want["time"].astype("int64") - T0.ns) * (step * rate / 1e9 - 1.0)
    off = got["time"].astype("int64") - want["time"].astype("int64") - late
    assert late.max() > 0 and off.abs().max() <= 1100
    times = ["time", "start_time", "end_time"]
    same_rows(got.drop(columns=times), want.drop(columns=times))


@pytest.mark.parametrize("clock", [SLOW, FAST])
def test_the_characteristic_of_a_clock_that_drifts(synthetic, clock):
    st = recording(120)
    drifts = clock.spool(st, [(0, 12_000)])
    one_does_not = seis.Spool([drifts[0], seis.Patch.from_obspy(st[1]), drifts[2]])
    [want] = model_characteristic(seis.spool(st), "phasenet", weights="synthetic")
    for given in (drifts, one_does_not):
        [cf] = model_characteristic(given, "phasenet", weights="synthetic")
        times = cf.get_coord("time")
        assert times.step == np.timedelta64(clock.steps[0], "ns")
        # (its first sample is the 250th: those before are blinded)
        assert times.min() == np.datetime64(int(clock.time(250)), "ns")
        np.testing.assert_array_equal(cf.data, want.data)


@pytest.mark.parametrize(("step", "drifts"), [(10_000_900, True), (10_005_000, False)])
def test_how_far_a_clock_may_drift(synthetic, step, drifts):
    """99.991 Hz is a clock at 100 Hz, with its probabilities; 99.95 Hz is
    another rate, and is resampled."""
    st = recording(120)
    given = Clock(*[step] * 3).spool(st, [(0, 12_000)])
    [cf] = model_characteristic(given, "phasenet", weights="synthetic")
    [want] = model_characteristic(seis.spool(st), "phasenet", weights="synthetic")
    expected = step if drifts else 10_000_000
    assert cf.get_coord("time").step == np.timedelta64(expected, "ns")
    assert np.array_equal(cf.data, want.data) == drifts


def test_nothing_found_on_a_clock_that_drifts(synthetic):
    """No rows, as on an exact clock, of noise and of less than a window."""
    for seconds in (120, 10):
        given = SLOW.spool(recording(seconds), [(0, 100 * seconds)])
        kw = dict(weights="synthetic")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ModelDataSkippedWarning)
            picks = model_pick(given, "phasenet", **kw, p_threshold=1, s_threshold=1)
            both = [picks, model_detection(given, **kw, detection_threshold=1)]
            cf = model_characteristic(given, "phasenet", **kw)
        assert [list(table.columns) for table in both] == [COLUMNS, COLUMNS]
        assert [len(table) for table in both] == [0, 0]
        assert len(cf) == (seconds > 30)


def test_errors_name_the_channel(synthetic):
    """Two records that follow each other, in other data types."""
    st = recording(80)
    one, two = st[2].slice(endtime=T0 + 39.99), st[2].slice(T0 + 40)
    two.data = two.data.astype("f8")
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
        assert set(cf.get_array("channel").to_pylist()) == set(names)
        np.testing.assert_array_equal(cf.data, want.data)
        [p] = seis.spool(cf).select(channel="PhaseNet_P")
        assert p.shape == (1, cf.shape[1])


def test_channels_without_a_component(synthetic, fake_seisbench, data):
    """A cable: no codes to take components by, or the same for all."""
    time = seis.get_coord(start="2024-01-01", step=0.01, shape=4000)
    coords = {"time": time, "distance": np.arange(3.0)}
    cable = seis.Patch(np.ones((3, 4000)), coords, ("distance", "time"))
    with pytest.warns(ChannelSkippedWarning, match=r"3 channel\(s\) left out"):
        assert not len(model_pick(cable, "phasenet", weights="synthetic"))
    with pytest.warns(ChannelSkippedWarning):
        assert not model_seen(cable, model_pick)
    coded = cable.update_attrs(channel="HHZ", station="A")
    with pytest.raises(ValueError, match="several channels of a patch"):
        model_pick(coded, "phasenet", weights="synthetic")


def test_what_is_left_out_touches_nothing(synthetic, fake_seisbench, data):
    """Two channels without a code that could not be joined."""
    tr = data[0]
    header = {"network": "XX", "station": "S000", "sampling_rate": 100.0}
    st = obspy.Stream([tr])
    for start, dtype in ((0.0, "f4"), (tr.stats.npts / 100, "f8")):
        header["starttime"] = tr.stats.starttime + start
        st += obspy.Trace(tr.data.astype(dtype), header)
    want = model_characteristic(data[0], "phasenet", weights="synthetic")
    for given in (st, seis.spool(st)):
        with pytest.warns(ChannelSkippedWarning, match="2 channel"):
            cf = model_characteristic(given, "phasenet", weights="synthetic")
        assert cf == want
        with pytest.warns(ChannelSkippedWarning):
            assert [tr.id for tr in model_seen(given, model_pick)] == [data[0].id]


def test_annotations_without_samples(synthetic, data):
    """An interval that the blinding leaves nothing of."""
    cf = model_characteristic(
        data, "phasenet", weights="synthetic", blinding=(30.0, 30.0)
    )
    assert len(cf) == 4 and {p.shape for p in cf} == {(3, 0)}


@pytest.mark.parametrize("rate", [60.0, 1 / 0.07, 99.98, 100.00000000000001])
def test_times_of_annotations(rate):
    """As ObsPy rounds them, at any rate."""
    tr = obspy.Trace(np.zeros(3200, "f4"), {"sampling_rate": rate, "starttime": T0})
    row = ("XX", "A", "", "PhaseNet_P", T0.ns, rate, tr.data)
    [patch] = _model.annotation_spool([row])
    assert patch.get_coord("time") == seis.Patch.from_obspy(tr).get_coord("time")


def test_nothing_gives_nothing(synthetic):
    for given in (obspy.Stream(), seis.Spool([])):
        assert list(model_pick(given, "phasenet", weights="synthetic")) == COLUMNS
        cf = model_characteristic(given, "phasenet", weights="synthetic")
        assert isinstance(cf, seis.Spool) and len(cf) == 0


def test_keywords_are_checked(synthetic, data):
    with pytest.raises(TypeError, match="use p_threshold"):
        model_pick(data, "phasenet", weights="synthetic", P_threshold=0.1)
    with pytest.raises(TypeError, match="detection_threshold"):
        model_pick(data, "eqtransformer", weights="synthetic", detection_threshold=0.1)
    with pytest.raises(TypeError, match="p_threshold"):
        model_characteristic(data, "phasenet", weights="synthetic", p_threshold=0.1)
    with pytest.raises(TypeError, match="overlap"):
        model_pick_arrays(np.zeros((3, 3001)), "phasenet", overlap=1)
    for bad in (-1, float("nan"), "x"):
        with pytest.raises(ValueError, match="overlap"):
            model_pick(data, "phasenet", weights="synthetic", overlap=bad)
    for bad in ("x", (1,), (1, -1)):
        with pytest.raises(ValueError, match="blinding"):
            model_pick(data, "phasenet", weights="synthetic", blinding=bad)
    with pytest.raises(ValueError, match="stacking"):
        model_pick(data, "phasenet", weights="synthetic", stacking="median")
    with pytest.raises(ValueError, match="threshold"):
        model_pick(data, "phasenet", weights="synthetic", p_threshold=-1)
    with pytest.raises(ValueError, match="unknown model"):
        model_pick(data, "gpd")
    with pytest.raises(ValueError, match="unknown weights 'nope'"):
        model_pick(data, "phasenet", weights="nope")
    with pytest.raises(ValueError, match="weights must be a name"):
        model_pick(data, "phasenet", weights=["original"])
    with pytest.raises(TypeError, match="or a SeisBench model, not NoneType"):
        model_pick(data, None)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("strict", "False"),
        ("strict", 1),
        ("flexible_horizontal_components", 0),
        ("zerophase_resample", np.float64(1.0)),
        ("batch_size", 1.5),
        ("batch_size", 0),
        ("batch_size", True),
        ("stacking", 42),
        ("stacking", np.array(["avg"])),
        ("overlap", 1e308),
        ("overlap", 10**400),
        ("blinding", (1, 1e308)),
        ("p_threshold", float("inf")),
        ("p_threshold", "0.5"),
        ("p_threshold", True),
    ],
)
def test_values_are_checked_before_anything_runs(synthetic, data, key, value):
    W._network.cache_clear()
    with pytest.raises(ValueError, match=key):
        model_pick(data, "phasenet", weights="synthetic", **{key: value})
    assert not any(W.cache_dir().rglob("*.pt.*"))  # nothing downloaded
    model = Model()
    with pytest.raises(ValueError, match=key):
        model_pick(data, model, **{key: value})
    assert model.calls == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # seconds, whatever SeisBench makes of such numbers (samples, fractions)
        ({"overlap": 1500}, r"overlap must be below the window's 30\.01 s, got 1500 s"),
        ({"overlap": 30.01}, r"below the window's 30\.01 s"),
        ({"blinding": (1e6, 0)}, r"blinding must be at most the window's 30\.01 s"),
        ({"blinding": (0, 31.0)}, r"at most the window's 30\.01 s"),
    ],
)
def test_durations_are_seconds_within_the_window(synthetic, data, kwargs, match):
    W._network.cache_clear()
    with pytest.raises(ValueError, match=match):
        model_pick(data, "phasenet", weights="synthetic", **kwargs)
    assert not any(W.cache_dir().rglob("*.pt.*"))  # nothing downloaded
    # half a window is 15 s, not 0.5 (SeisBench's fraction of a window)
    half = model_characteristic(data, "phasenet", weights="synthetic", overlap=15.005)
    assert len(half)


def test_the_stream_is_checked_before_anything_runs(synthetic):
    W._network.cache_clear()
    with pytest.raises(TypeError, match="model_pick_arrays"):
        model_pick(np.zeros(3), "phasenet", weights="synthetic")
    assert not any(W.cache_dir().rglob("*.pt.*"))  # nothing downloaded


def test_thresholds_above_one_are_kept(synthetic, data):
    # SeisBench's iquique PhaseNet picks P at about 1.12: never
    assert _registry.WEIGHTS["phasenet", "iquique"]["defaults"]["p_threshold"] > 1
    picks = model_pick(
        data, "phasenet", weights="synthetic", p_threshold=1.12, s_threshold=0.05
    )
    assert len(picks) and (picks["phase_hint"] == "S").all()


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
    assert "shorter than the model's window" in notes[ModelDataSkippedWarning]
    both = stream(*[("A", c, 0, 4000, 100.0) for c in ("HHZ", "HHN", "HHE", "HH1")])
    notes = warned(model_characteristic, both, "phasenet", weights="synthetic")
    assert set(notes) == {ModelComponentsWarning}
    assert notes[ModelComponentsWarning].startswith("1 station(s) have both")
    assert "XX.A." in notes[ModelComponentsWarning]
    clash = stream(("A", "HHZ", 0, 4000, 100.0), ("A", "HHZ", 10, 4000, 100.0))
    notes = warned(model_characteristic, clash, "phasenet", weights="synthetic")
    assert "disagreed" in notes[ModelDataSkippedWarning]
    one = stream(("A", "HHZ", 0, 4000, 100.0), ("B", "HHZ", 0, 2, 250.0))
    notes = warned(model_characteristic, one, "phasenet", weights="synthetic")
    assert "single sample" in notes[ModelPreprocessingWarning]


def test_the_stations_a_warning_lists_are_capped(synthetic):
    specs = [
        (f"S{i:02d}", c, 0, 3001, 100.0)
        for i in range(25)
        for c in ("HHZ", "HHN", "HH1")
    ]
    notes = warned(
        model_characteristic, stream(*specs), "phasenet", weights="synthetic"
    )
    text = notes[ModelComponentsWarning]
    assert text.startswith("25 station(s)") and text.endswith("and 5 more")
    with warnings.catch_warnings():  # each kind filtered on its own
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ModelComponentsWarning)
        model_characteristic(stream(*specs), "phasenet", weights="synthetic")


def test_a_band_pass_above_nyquist_becomes_a_high_pass(synthetic, monkeypatch):
    entry = dict(synthetic[("phasenet", "synthetic")])
    entry["filter"] = (1.0, 45.0, 2, True)
    monkeypatch.setitem(_registry.WEIGHTS, ("phasenet", "synthetic"), entry)
    slow = stream(("A", "HHZ", 0, 2000, 50.0))
    notes = warned(model_characteristic, slow, "phasenet", weights="synthetic")
    assert "high-pass" in notes[ModelPreprocessingWarning]


# ---------------------------------------------------------------- arrays


def windows(n, c=3, samples=3001, seed=0):
    return np.random.default_rng(seed).standard_normal((n, c, samples))


def test_masked_windows_are_refused(synthetic):
    x = np.ma.masked_array(windows(1), mask=False)
    x.mask[0, 0, 5] = True
    with pytest.raises(ValueError, match="masked"):
        model_characteristic_arrays(x, "phasenet", weights="synthetic")


def test_characteristic_arrays(synthetic):
    out = model_characteristic_arrays(windows(2), "phasenet", weights="synthetic")
    assert out["probability"].shape == (2, 3, 3001)
    assert out["probability"].dtype == np.float32
    assert out["label"].to_pylist() == list(
        synthetic[("phasenet", "synthetic")]["labels"]
    )
    np.testing.assert_allclose(out["probability"].sum(axis=1), 1, atol=1e-5)
    single = model_characteristic_arrays(windows(1)[0], "phasenet", weights="synthetic")
    np.testing.assert_array_equal(single["probability"], out["probability"][:1])
    for bad in (windows(1, 2), windows(1, samples=3000), np.zeros(5)):
        with pytest.raises(ValueError, match="windows must be"):
            model_characteristic_arrays(bad, "phasenet", weights="synthetic")


def test_pick_arrays(synthetic):
    x = windows(3)
    probability = model_characteristic_arrays(x, "phasenet", weights="synthetic")
    out = model_pick_arrays(x, "phasenet", weights="synthetic", **low())
    assert set(out) == {"window", "phase", "time", "start_time", "end_time", "strength"}
    assert len(out["window"])
    assert np.all(np.diff(out["window"]) >= 0)
    labels = probability["label"].to_pylist()
    for w, p, t, s in zip(
        out["window"],
        out["phase"].to_pylist(),
        out["time"],
        out["strength"],
        strict=True,
    ):
        assert probability["probability"][w, labels.index(p), round(t * 100)] == s
    assert np.all(out["start_time"] <= out["time"])


def test_detection_arrays(synthetic):
    x = windows(2, samples=6000)
    threshold = 0.3
    out = model_detection_arrays(
        x, "eqtransformer", weights="synthetic", detection_threshold=threshold
    )
    assert set(out) == {"window", "time", "start_time", "end_time", "strength"}
    assert len(out["window"])
    np.testing.assert_array_equal(out["time"], out["start_time"])
    p = model_characteristic_arrays(x, "eqtransformer", weights="synthetic")
    d = p["probability"][:, p["label"].to_pylist().index("Detection")]
    for w, start, end, strength in zip(
        out["window"], out["start_time"], out["end_time"], out["strength"], strict=True
    ):
        i, j = round(start * 100), round(end * 100)
        assert d[w, i] >= np.float32(threshold) and (i == 0 or d[w, i - 1] < threshold)
        assert strength == d[w, i : j + 1].max()
    with pytest.raises(ValueError, match="no detection output"):
        model_detection_arrays(windows(1), "phasenet", weights="synthetic")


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
    """What ``function`` gives a SeisBench model of ``given``."""
    seen, model = [], Model()
    for name in ("annotate", "classify"):
        call = getattr(model, name)
        setattr(model, name, lambda st, call=call: (seen.append(st), call(st))[1])
    function(given, model)
    [stream] = seen
    return stream


@pytest.fixture
def fake_seisbench(monkeypatch):
    module = types.ModuleType("seisbench")
    module.__version__ = "0.13.0"
    monkeypatch.setitem(sys.modules, "seisbench", module)


def test_a_seisbench_object_takes_the_same_keywords(fake_seisbench, data):
    model = Model()
    picks = model_pick(data, model, p_threshold=0.2, overlap=10, blinding=(1, 2))
    assert model.calls[-1] == {
        "P_threshold": 0.2,
        "overlap": 500,
        "blinding": (50, 100),
    }
    assert list(picks.columns) == COLUMNS
    found = model_detection(data, model, detection_threshold=0.4)
    assert model.calls[-1] == {"detection_threshold": 0.4}
    assert found["strength"].tolist() == [0.7]
    cf = model_characteristic(data, model, stacking="max")
    assert model.calls[-1] == {"stacking": "max"}
    assert sum(patch.shape[0] for patch in cf) == len(data)


def test_a_seisbench_object_gets_the_stream_seis_annotates(fake_seisbench, data):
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
def test_a_seisbench_object_takes_patches_and_files(
    fake_seisbench, records, tmp_path, function
):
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


def test_a_seisbench_object_needs_no_rate_without_durations(fake_seisbench, data):
    model = Model()
    del Model.sampling_rate
    try:
        model_pick(data, model, p_threshold=0.2)
        with pytest.raises(AttributeError):
            model_pick(data, model, overlap=1)
    finally:
        Model.sampling_rate = 50.0


def test_detections_cite_eqtransformer_only():
    from seis import citations

    keys = {r.key for r in citations.of(model_detection)}
    assert "mousavi2020eqtransformer" in keys and "zhu2019phasenet" not in keys
    keys = {r.key for r in citations.of(model_detection_arrays)}
    assert "zhu2019phasenet" not in keys
    assert "zhu2019phasenet" in {r.key for r in citations.of(model_pick)}


def test_a_seisbench_object_is_checked(fake_seisbench, data):
    for f in (model_pick, model_detection, model_characteristic):
        with pytest.raises(ValueError, match="weights is for a named model"):
            f(data, Model(), weights="original")
    with pytest.raises(TypeError, match="use p_threshold"):
        model_pick(data, Model(), P_threshold=0.1)
    with pytest.raises(ValueError, match="no detection output"):
        model_detection(data, Model(detections=False))
