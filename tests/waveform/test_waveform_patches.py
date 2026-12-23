"""The functions of `seis.waveform` on patches, spools and files: the results
of the same traces in an ObsPy stream."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import obspy
import pandas as pd
import pytest
from shared import dvv_traces, source_example

import seis
import seis.waveform as wf
from seis import examples, pick
from seis.core import _lanes
from seis.warnings import (
    ChannelSkippedWarning,
    DvvFailedWarning,
    MissingWindowWarning,
)
from seis.waveform import _dvv, _xcorr

SOURCE = source_example(n_events=3, n_stations=4)
T0 = obspy.UTCDateTime("2024-01-01")
T0_NS = np.datetime64(T0.ns, "ns")
LAGS = {"lag_window": (10.0, 60.0), "zero_lag": "center"}
SIDES = {"lag_window": (10.0, 60.0), "side": "both"}
BAND = {"freqmin": 0.5, "freqmax": 2.0}
DVV = [
    ("stretching", BAND),
    ("mwcs", {"window_length": 10.0, **BAND}),
    ("wcc", {"window_length": 10.0, "max_dvv": 0.006}),
    ("dtw", {"b": 10, "max_dvv": 0.02}),
]


def trace(data, code="XX.A..HHZ", rate=100.0, start=T0) -> obspy.Trace:
    names = ("network", "station", "location", "channel")
    header = dict(zip(names, code.split("."), strict=True))
    return obspy.Trace(data, header | {"sampling_rate": rate, "starttime": start})


def event_stream(dtype=np.float64) -> obspy.Stream:
    """The records of the events, three components of four stations, from
    whole microseconds on, as miniSEED keeps times."""
    scale = 1e6 if np.dtype(dtype).kind == "i" else 1.0
    return obspy.Stream(
        trace(
            (tr.data / np.abs(tr.data).max() * scale).astype(dtype),
            tr.id,
            tr.stats.sampling_rate,
            obspy.UTCDateTime(ns=tr.stats.starttime.ns // 1000 * 1000),
        )
        for tr in SOURCE.stream
    )


def gappy() -> obspy.Stream:
    st = event_stream()
    for k, tr in enumerate(st):
        mask = np.zeros(len(tr), bool)
        mask[300 + 7 * k : 320 + 7 * k] = True
        tr.data = np.ma.masked_array(tr.data, mask=mask)
    return st


def cable(n=4, npts=800) -> obspy.Stream:
    """Channels over one window: a patch."""
    rng = np.random.default_rng(0)
    t = np.arange(npts) / 100.0
    return obspy.Stream(
        trace(
            np.exp(-(((t - 4 - 0.02 * k) * 8) ** 2)) * np.cos(30 * (t - 4 - 0.02 * k))
            + 0.01 * rng.normal(size=npts),
            f"XX.S{k}..HHZ",
        )
        for k in range(n)
    )


def same(a, b):
    """Equal results but for the places of patches: tables, clusters, or the
    windows of a spool."""
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    elif isinstance(a, wf.Clusters):
        traces = (x.traces.drop(columns="patch") for x in (a, b))
        pd.testing.assert_frame_equal(*traces, check_exact=True)
        assert a.pairs == b.pairs and a.pairs.attrs == b.pairs.attrs
        np.testing.assert_array_equal(a.linkage, b.linkage)
    else:
        assert len(a) == len(b) > 0
        for x, y in zip(a, b, strict=True):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(np.ravel(x.data), np.ravel(y.data))
            own = {"event_id", "pick_id", "cluster"} & set(x.coords)
            assert own and own == {"event_id", "pick_id", "cluster"} & set(y.coords)
            names = ["time", "reference_time", "offset", "station", "channel"]
            for name in (*names, *own):
                assert list(x.get_array(name)) == list(y.get_array(name))


ON_EVENTS = {
    "dt": lambda w: wf.correlation_differential_times(
        SOURCE.catalog, w, max_separation=1e6
    ),
    "trim_to": lambda w: wf.trim_to(w, SOURCE.catalog, pre=0.5, post=1.5),
}


@pytest.mark.filterwarnings("ignore::seis.warnings.SkippedWarning")
@pytest.mark.parametrize("name", ON_EVENTS)
class TestEvents:
    @pytest.mark.parametrize(
        "make",
        [
            event_stream,
            lambda: event_stream(np.float32),
            lambda: event_stream(np.int32),
            gappy,
        ],
        ids=["float64", "float32", "int32", "gappy"],
    )
    def test_spool(self, name, make):
        st, function = make(), ON_EVENTS[name]
        want = function(st)
        assert len(want)
        same(function(seis.spool(st.split())), want)

    def test_files(self, name, tmp_path):
        st, paths = event_stream(np.int32), []
        for k, tr in enumerate(st):
            paths.append(tmp_path / f"{k:02d}.mseed")
            tr.write(paths[-1], "MSEED")
        same(ON_EVENTS[name](paths), ON_EVENTS[name](st))


ON_CHANNELS = {
    "cluster": lambda w: wf.cluster(w, max_lag=0.2),
    "trim_to": lambda w: wf.trim_to(w, wf.cluster(cable()), pre=-3.0, post=5.0),
}


@pytest.mark.parametrize("name", ON_CHANNELS)
def test_a_patch_of_channels(name):
    st, function = cable(), ON_CHANNELS[name]
    patch = seis.Patch.from_obspy(st)
    assert patch.shape == (4, 800)
    want = function(st)
    for given in (patch, patch.transpose("time", "seed_id"), seis.spool(st)):
        same(function(given), want)


@pytest.mark.parametrize(("method", "params"), DVV)
def test_dvv(method, params):
    reference, current = dvv_traces(
        dvv=[0.002, -0.001, 0.0], correlation=True, noise=0.1
    )
    current = [trace(tr.data, f"XX.S{k}..HHZ", 20.0) for k, tr in enumerate(current)]
    function = getattr(wf, method)
    want = function(reference, current, **LAGS, **params)
    assert want["dvv"].notna().all()
    patch = seis.Patch.from_obspy(current)
    assert patch.shape[0] == 3
    [one] = seis.spool(reference)
    line = seis.Patch(one.data[0], {"time": one.get_coord("time")}, ("time",))
    for first in (one, seis.spool(reference), line):
        for given in (patch, patch.transpose("time", "seed_id"), seis.spool(current)):
            got = function(first, given, **LAGS, **params)
            places = [0, 0, 0] if isinstance(given, seis.Patch) else [0, 1, 2]
            assert got["patch"].tolist() == places
            same(got.assign(patch=want["patch"]), want)


def test_dvv_of_a_trace_with_a_gap():
    """Each part has a row; neither is as long as the reference."""
    reference, current = dvv_traces(dvv=[0.002, 0.002], correlation=True)
    mask = np.arange(len(reference)) == 700
    split = trace(np.ma.masked_array(current[1].data, mask=mask), rate=20.0)
    wcc = {"window_length": 10.0, "max_dvv": 0.006, **LAGS}
    with pytest.warns(seis.warnings.DvvFailedWarning, match="2 of 3"):
        table = wf.wcc(reference, [current[0], split], **wcc)
    assert table["status"].tolist() == [0, 6, 6]
    with pytest.raises(ValueError, match="one channel without gaps, got 2 records"):
        wf.wcc(split, current, **wcc)


def test_cluster_parts_of_a_trace_with_a_gap():
    st = cable(2)
    mask = np.arange(800) == 600
    st[1].data = np.ma.masked_array(st[1].data, mask=mask)
    clusters = wf.cluster(st, max_lag=0.2)
    traces, pairs = clusters.traces, clusters.pairs
    assert traces.seed_id.tolist() == ["XX.S0..HHZ", "XX.S1..HHZ", "XX.S1..HHZ"]
    assert traces.starttime[2] - traces.starttime[0] == np.timedelta64(6010, "ms")
    assert pairs.get_array("status")[0, 1] == 0
    assert traces.patch.tolist() == [0, 1, 2]


def test_a_trace_that_cannot_be_used():
    """It is named, and a log channel left out."""
    st = event_stream()
    call = ON_EVENTS["dt"]
    log = obspy.Trace(np.frombuffer(b"lost lock", "S1"), {"sampling_rate": 0.0})
    with pytest.warns(ChannelSkippedWarning, match=r"1 channel\(s\) left out: text"):
        found = call([log, *st])
    same(found, call(st))
    with pytest.raises(ValueError, match=r"XX\.A\.\.HHZ: a sampling rate of -1\.0 Hz"):
        call([trace(np.ones(9), "XX.A..HHZ", rate=-1.0), *st])


def test_only_the_lanes_of_picks_are_read(tmp_path):
    """Files without a pick's channel are not opened for their samples."""
    paths = []
    for k, tr in enumerate(event_stream(np.int32)):
        paths.append(tmp_path / f"{k:02d}.mseed")
        tr.write(paths[-1], "MSEED")
    spool = seis.spool(paths)
    want = wf.correlation_differential_times(
        SOURCE.catalog, spool, max_separation=1e6, channels={"S": ""}
    )
    spool = seis.spool(paths)
    for path, patch in zip(paths, spool, strict=True):
        if patch.get_array("channel")[0].as_py() != "HHZ":
            path.unlink()
    got = wf.correlation_differential_times(
        SOURCE.catalog, spool, max_separation=1e6, channels={"S": ""}
    )
    same(got, want)


class TestPatches:
    """What only a patch can hold."""

    X = cable()[0].data
    PICKS = pd.DataFrame(
        {"network": "", "station": "A", "phase_hint": "P", "event_id": "e"},
        index=[0],
    ).assign(time=pd.Timestamp("2024-01-01 00:00:04"))

    def patch(self, rows=2, dim="distance", **coords):
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=800)
        attrs = {"station": "A", "channel": "HHZ", "data_units": "m/s"}
        site = ((dim,), [f"{k:02d}" for k in range(rows)])
        ruler = np.arange(float(rows))
        coords = {"time": time, dim: ruler, "location": site, **coords}
        return seis.Patch(np.stack([self.X] * rows), coords, (dim, "time"), attrs)

    def test_windows_of_a_cable(self):
        """Every channel takes the pick of its station, and keeps its place."""
        depth = (("distance",), [5.0, 7.0])
        for patch in (self.patch(depth=depth), self.patch(depth=depth).transpose()):
            out = wf.trim_to(patch, self.PICKS, pre=1.0, post=2.0)
            assert [w.dims for w in out] == [patch.dims] * 2
            assert [w.get_array("distance").tolist() for w in out] == [[0.0], [1.0]]
            assert [w.get_array("depth").tolist() for w in out] == [[5.0], [7.0]]
            assert [w.attrs["data_units"] for w in out] == ["m/s"] * 2
            for w in out:
                np.testing.assert_array_equal(np.ravel(w.data), self.X[300:601])

    def test_time_alone(self):
        """The labels need a dimension to lie along."""
        time = self.patch().get_coord("time")
        line = seis.Patch(self.X, {"time": time}, ("time",), {"station": "A"})
        [w] = wf.trim_to(line, self.PICKS, pre=1.0, post=2.0)
        assert w.dims == ("seed_id", "time") and w.shape == (1, 301)
        assert str(w.get_array("event_id")[0]) == "e"
        assert w.attrs["station"] == "A"

    def test_time_alone_with_its_code(self):
        """A `channel` along no dimension is the code of the one channel."""
        coords = {"time": self.patch().get_coord("time"), "channel": ((), ["HHZ"])}
        line = seis.Patch(self.X, coords, ("time",), {"station": "A"})
        [w] = wf.trim_to(line, self.PICKS, pre=1.0, post=2.0)
        assert w.dims == ("seed_id", "time")
        assert w.get_array("seed_id").to_pylist() == [".A..HHZ"]
        assert wf.cluster(w).traces.seed_id.tolist() == [".A..HHZ"]

    @pytest.mark.parametrize(
        "patch",
        [
            {"dim": "offset"},
            {"offset": (("distance",), [10.0, 20.0])},
            {"cluster": (("distance",), [3, 4])},
            {"attrs": {"event_id": "mine"}},
            {
                "reference_time": (("distance",), np.zeros(2, "M8[ns]")),
                "event_id": (("distance",), ["mine", "yours"]),
            },
        ],
        ids=["dimension", "coordinate", "of the other kind", "attr", "two of them"],
    )
    def test_names_of_its_own(self, patch):
        """`offset` is often the distance from the source."""
        given = {name: v for name, v in patch.items() if name != "attrs"}
        patch = self.patch(**given).update_attrs(**patch.get("attrs", {}))
        with pytest.raises(ValueError, match=r"\.00\.HHZ has its own '(off|clu|eve)"):
            wf.trim_to(patch, self.PICKS, pre=1, post=2)

    def test_coordinates_without_labels(self):
        blank = seis.get_coord(shape=2, units="m")
        patch = self.patch(distance=blank, other=(("distance",), blank))
        for w in wf.trim_to(patch, self.PICKS, pre=1, post=2):
            assert w.get_coord("distance").units == w.get_coord("other").units == "m"
            assert w.get_coord("offset").units == "s"

    def test_one_reference_time_of_a_patch(self):
        """For all its channels, along no dimension."""
        at = np.datetime64("2024-01-01T00:00:02", "ns")
        shifted = seis.Patch.from_obspy(cable(2))
        for value in (at, np.array([at])):
            patch = self.patch(reference_time=((), value))
            pairs = wf.cluster([patch, shifted], max_lag=2.5).pairs
            lag = pairs.get_array("lag")
            # the same wavelet, 2 s after the one origin and 4 s after the other
            # (refined between samples, 10 ms apart, by a parabola)
            np.testing.assert_allclose(lag[:2, 2], 2.0, atol=1e-4)
            assert lag[0, 1] == pytest.approx(0.0, abs=1e-4)

    def test_ties(self):
        """To the later sample, where a float of the rate is a little less."""
        for step, at, want in ((3.0, 1.5, [1, 2]), (10 / 333, 5.0, [167])):
            time = seis.get_coord(start="2024-01-01", step=step, shape=400)
            patch = seis.Patch(
                np.arange(400), {"time": time}, ("time",), {"station": "A"}
            )
            picks = self.PICKS.assign(
                time=pd.Timestamp("2024-01-01") + pd.Timedelta(seconds=at)
            )
            [w] = wf.trim_to(patch, picks, pre=0.0, post=1.5 if step == 3.0 else 0.0)
            assert w.data.tolist() == [want]
            assert w.get_array("offset")[0] == pytest.approx(step / 2, abs=1e-9)

    def test_rows_of_the_same_codes(self):
        """A pick does not say which of two channels of the same codes it
        is on."""
        catalog = SOURCE.catalog
        pick = catalog[0].picks[0]
        stats = SOURCE.stream.select(station=pick.waveform_id.station_code)[0].stats
        time = seis.get_coord(start=str(stats.starttime), step=0.01, shape=stats.npts)
        coords = {"time": time, "channel": (("channel",), ["HHZ", "HHZ"])}
        attrs = {"network": stats.network, "station": stats.station}
        patch = seis.Patch(np.ones((2, stats.npts)), coords, ("channel", "time"), attrs)
        with pytest.raises(ValueError, match="several channels of a patch"):
            wf.correlation_differential_times(catalog, patch, max_separation=1e6)
        patch = self.patch(location=(("distance",), ["", ""]))
        with pytest.raises(ValueError, match="several channels of a patch"):
            wf.trim_to(patch, self.PICKS, pre=1, post=2)
        # (a clustering says which)
        assert len(wf.trim_to(patch, wf.cluster(patch), pre=0, post=2)) == 2


LABELS = ("reference_time", "offset", "event_id", "pick_id", "cluster")


class TestThroughObsPy:
    """Windows keep where they were cut in ``stats.window``."""

    def windows(self) -> tuple[seis.Spool, obspy.Stream]:
        windows = wf.trim_to(SOURCE.stream, SOURCE.catalog, pre=1.0, post=2.0)
        return windows, windows.to_obspy()

    def test_there_and_back(self):
        windows, _ = self.windows()
        windows = wf.trim_to(windows, wf.cluster(windows), pre=0.5, post=1.5)
        back = seis.Spool.from_obspy(windows.to_obspy())
        for one, two in zip(windows, back, strict=True):
            for name in LABELS:
                assert one.get_coord(name) == two.get_coord(name), name
        both = windows[0].to_obspy() + windows[1].to_obspy()
        both[1].stats.starttime = both[0].stats.starttime
        times = seis.Patch.from_obspy(both).get_array("reference_time")
        want = [w.get_array("reference_time")[0] for w in windows[:2]]
        assert times.tolist() == [t.astype("int64") for t in want]
        del both[1].stats.window
        with pytest.raises(ValueError, match="differ in window"):
            seis.Patch.from_obspy(both)

    def test_filtered_windows_count_from_their_picks(self):
        windows, st = self.windows()
        st.filter("bandpass", freqmin=1.0, freqmax=20.0, zerophase=True)
        clusters = wf.cluster(st, max_lag=0.3)
        picks = [w.get_array("reference_time")[0] for w in windows]
        moved = clusters.traces.reference_time.to_numpy() - np.array(picks)
        assert (np.abs(moved) <= np.timedelta64(300, "ms")).all()
        # (windows of windows)
        again = wf.trim_to(st, clusters, pre=0.5, post=1.5)
        assert len(again) == len(windows)

    @pytest.mark.parametrize("window", ["hann", {"pre": 1.0}, None])
    def test_other_windows(self, window):
        tr = cable(1)[0]
        tr.stats.window = window
        assert wf.cluster(tr).traces.reference_time[0] == T0_NS

    def test_a_reference_time_of_the_user(self):
        tr = cable(1)[0]
        tr.stats.window = {"reference_time": str(T0 + 2), "event_id": None, "note": 1}
        out = wf.cluster(tr)
        assert out.traces.reference_time[0] == T0_NS + np.timedelta64(2, "s")
        for waveforms in (tr, seis.spool(tr)):
            [w] = wf.trim_to(waveforms, out, pre=1.0, post=2.0)
            assert w.get_array("time")[0] == T0_NS + np.timedelta64(1, "s")

    def test_reference_times_that_are_none(self):
        for times in (np.array(["2024", "NaT"], "M8[ns]"), np.array([1.0, 2.0])):
            patch = TestPatches().patch(reference_time=(("distance",), times))
            assert "window" not in patch.to_obspy()[1].stats


CHANGES = (0.002, -0.001, 0.003)


@pytest.fixture(scope="module")
def correlated() -> tuple[seis.Patch, seis.Patch]:
    """Records of an impulse at station A, and at others of what the ground
    between makes of it, correlated with A: the reference, and stations
    whose ground has changed."""
    reference, current = examples.make_dvv_pair(
        dvv=CHANGES, correlation=True, noise=0.05
    )
    npts = reference.shape[1]
    impulse = np.zeros(npts)
    impulse[npts // 2] = 1.0

    def correlate(*records):
        patch = seis.Patch(
            np.stack([impulse, *records]),
            {
                "time": seis.get_coord(start="2024-01-01", step=0.05, shape=npts),
                "channel": np.arange(len(records) + 1),
                "station": ("channel", list("ABCD"[: len(records) + 1])),
            },
            ("channel", "time"),
            {"network": "XX"},
        )
        return patch.correlate(channel=0).select(channel=(1, None), samples=True)

    return correlate(*reference.data), correlate(*(p.data[0] for p in current))


class TestLags:
    """Patches whose samples are at lags: zero lag is where the label is 0."""

    @staticmethod
    def at_times(patch) -> seis.Patch:
        """The correlations with their lags counted from 1970."""
        coords = {
            "time": patch.get_coord("lag_time").values + np.datetime64(0, "ns"),
            "station": ("channel", patch.get_array("station")),
        }
        dims, attrs = ("channel", "time"), {"network": "XX"}
        return seis.Patch(patch.data[..., 0], coords, dims, attrs)

    @staticmethod
    def labelled(patch, labels, units=None, dims=("channel", "time")) -> seis.Patch:
        coord = seis.get_coord(labels, units=units)
        return seis.Patch(patch.data[..., 0], {"time": coord}, dims)

    def measure(self, reference, current, **params):
        return wf.stretching(reference, current, **SIDES, **BAND, **params)

    @pytest.mark.parametrize(("method", "params"), DVV)
    def test_correlate(self, correlated, method, params):
        """Straight from `Patch.correlate()`, and what the same samples give at
        times, with zero lag given."""
        function = getattr(wf, method)
        got = function(*correlated, **SIDES, **params)
        np.testing.assert_allclose(got["dvv"], CHANGES, atol=6e-4)
        assert got["seed_id"].tolist() == ["XX.B..", "XX.C..", "XX.D.."]
        assert got["starttime"].dtype == "datetime64[ns]"
        assert (got["starttime"] == np.datetime64("2024-01-01")).all()

        labels = correlated[0].get_coord("lag_time").values
        zero = -labels[0] / np.timedelta64(1, "s")
        times = map(self.at_times, correlated)
        want = function(*times, zero_lag=zero, **SIDES, **params)
        same(got.drop(columns="starttime"), want.drop(columns="starttime"))

    def test_kinds_of_labels(self, correlated):
        """Time differences or numbers along ``time``, in any order of the
        dimensions, and patches of one channel."""
        reference, current = correlated
        want = self.measure(reference, current)
        lags = current.get_coord("lag_time").values
        seconds = lags / np.timedelta64(1, "s")
        columns = ["dvv", "dvv_error", "cc", "status"]
        # (a float32 spacing is known to 1e-8 of it: a sample less in the window)
        for labels, units, atol in (
            (lags, None, 0.0),
            (seconds, None, 0.0),
            (seconds, "s", 0.0),
            (seconds.astype("f4"), None, 2e-6),
        ):
            first = self.labelled(reference, labels, units)
            given = self.labelled(current, labels, units)
            for other in (given, given.transpose("time", "channel")):
                got = self.measure(first, other)
                np.testing.assert_allclose(got[columns], want[columns], 0.0, atol)
        flipped = current.transpose("source_channel", "lag_time", "channel")
        same(self.measure(reference, flipped), want)
        each = [current.select(channel=(k, k + 1), samples=True) for k in range(3)]
        same(self.measure(reference, each), want.assign(patch=[0, 1, 2]))
        line = seis.Patch(reference.data[0, :, 0], {"time": seconds}, ("time",))
        assert self.measure(line, self.labelled(current, seconds))["dvv"].equals(
            want["dvv"]
        )

    def test_whole_seconds(self):
        """Integers are seconds too."""
        patch = seis.Patch(np.zeros(101), {"time": np.arange(-50, 51)}, ("time",))
        lanes = _lanes.lanes(patch, lags=True)
        assert lanes.rate.tolist() == [1.0] and lanes.lag.tolist() == [True]
        assert lanes.start.tolist() == [-50 * 10**9]

    def test_lags_after_zero(self, correlated):
        """A patch need not hold zero lag."""
        want = wf.stretching(*correlated, lag_window=(10.0, 60.0), **BAND)
        second = np.timedelta64(1, "s")
        later = [p.select(lag_time=(5 * second, None)) for p in correlated]
        assert later[0].get_coord("lag_time").min() == 5 * second
        got = wf.stretching(*later, lag_window=(10.0, 60.0), **BAND)
        np.testing.assert_allclose(got["dvv"], want["dvv"], atol=1e-9)

    @pytest.mark.parametrize("half", [0.0, 0.5])
    def test_lags_between_nanoseconds(self, half):
        """Zero lag is at the sample, or midway between two, where the labels
        in whole nanoseconds are up to one off it."""
        rate = 4096.0
        for first in (-105 - half, -3 - half, 7 + half):
            seconds = (first + np.arange(400)) / rate
            nanoseconds = np.floor(seconds * 1e9).astype("m8[ns]")
            exact = seis.get_coord(
                start=nanoseconds[0], step=Fraction(1, 4096), shape=400
            )
            for labels in (seconds, exact):
                patch = seis.Patch(np.zeros(400), {"time": labels}, ("time",))
                lanes = _lanes.lanes(patch, lags=True)
                assert _dvv._start_lag(None, lanes) == first / rate

    def test_lags_beside_times(self):
        """With a ``time`` too, ``lag_time`` is a dimension as any other."""
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=50)
        data = np.random.default_rng(0).normal(size=(3, 50))
        coords = {"lag_time": [0.0, 1.0, 2.0], "time": time}
        patch = seis.Patch(data, coords, ("lag_time", "time"))
        lanes = _lanes.lanes(patch, lags=True)
        assert not lanes.lag.any() and lanes.npts.tolist() == [50] * 3
        np.testing.assert_array_equal(lanes.data, data)

    def test_other_first_lags(self, correlated):
        """A row whose lags begin elsewhere is not measured."""
        reference, _ = correlated
        seconds = reference.get_coord("lag_time").values / np.timedelta64(1, "s")
        first = self.labelled(reference, seconds)
        given = [self.labelled(reference, seconds + by) for by in (0.0, 1e-5, 0.05)]
        with pytest.warns(DvvFailedWarning, match="1 of 3 .* or first lag"):
            table = self.measure(first, given)
        assert table["status"].tolist() == [0, 0, 6]

    def test_rates_of_a_day(self):
        """Over a day, rates that differ in their last digits move the first
        lag by more than 1 % of a sample, and zero lag by nothing."""
        n = 20 * 86_400
        lags = np.arange(-n, n + 1)
        rng = np.random.default_rng(0)
        near = np.abs(lags) <= 3000
        noise = np.interp(
            np.arange(-3300, 3301), np.arange(-3300, 3301, 5), rng.normal(size=1321)
        )

        def patch(step, dvv=0.0, shift=0):
            data = np.zeros(len(lags))
            data[near] = np.interp(
                lags[near] * (1 + dvv), np.arange(-3300, 3301), noise
            )
            labels = seis.get_coord(
                start=(shift - n) * float(step), step=float(step), shape=len(lags)
            )
            return seis.Patch(data, {"time": labels}, ("time",))

        steps = (0.05, np.float32(0.05), 0.05 * (1 + 2e-7), 0.05 * (1 + 1e-6))
        current = [patch(step, 0.002) for step in steps]
        current += [patch(0.05, 0.002, 1), patch(0.05 * (1 + 2e-5), 0.002)]
        with pytest.warns(DvvFailedWarning, match="2 of 6"):
            table = wf.stretching(
                patch(0.05), current, lag_window=(10.0, 100.0), side="both", **BAND
            )
        assert table["status"].tolist() == [0, 0, 0, 0, 6, 6]
        np.testing.assert_allclose(table["dvv"][:4], 0.002, atol=2e-4)

    def test_rows_join_to_patches(self, correlated):
        """``patch`` says which patch a row is of, where channels are missing
        or a patch has no samples."""
        reference, current = correlated
        days = np.array(["2024-01-01", "2024-01-02", "2024-01-03"], "M8[D]")
        second = current.select(channel=(1, 2), samples=True)
        empty = current.select(lag_time=(0, 0), samples=True)
        third = current.update_attrs(day=3)  # (a spool holds one patch once)
        for given, places in (
            ([current, second, third], [0, 0, 0, 1, 2, 2, 2]),
            ([current, empty, second], [0, 0, 0, 2]),
        ):
            table = self.measure(reference, given)
            assert table["patch"].tolist() == places
            assert (days[table["patch"]] == days[places]).all()
        # (a trace with a gap is two patches)
        whole = trace(np.random.default_rng(0).normal(size=500))
        gap = trace(np.ma.masked_array(whole.data, np.arange(500) == 250))
        with pytest.warns(DvvFailedWarning, match="2 of 3"):
            table = wf.stretching(whole, [gap, whole], lag_window=(1.0, 4.0), **BAND)
        assert table["patch"].tolist() == [0, 1, 2]

    @pytest.mark.parametrize("zero_lag", [0, 0.0, 80.0, "center"])
    def test_zero_lag_is_in_the_labels(self, correlated, zero_lag):
        with pytest.raises(ValueError, match=r"^zero_lag: the labels .* are lags"):
            self.measure(*correlated, zero_lag=zero_lag)

    def test_lags_and_times(self, correlated):
        reference, current = correlated
        for pair in (
            (reference, self.at_times(current)),
            (self.at_times(reference), current),
        ):
            with pytest.raises(ValueError, match="at lags in one and at times in"):
                self.measure(*pair)

    def test_refused(self, correlated):
        reference, current = correlated
        lags = reference.get_coord("lag_time").values
        seconds = lags / np.timedelta64(1, "s")
        uneven = np.sort(np.random.default_rng(0).uniform(-80, 80, len(lags)))
        cases = {
            "its time is in ms, not in s": self.labelled(current, seconds, "ms"),
            "its lags are not evenly spaced: give them as time differ": self.labelled(
                current, uneven
            ),
            "its time is out of range": self.labelled(current, seconds + 1e10),
            "its lags do not increase": self.labelled(current, seconds[::-1]),
            "its time holds neither times nor lags": self.labelled(
                current, [f"{k}" for k in range(len(lags))]
            ),
            "one sample gives no sampling rate": self.labelled(
                current.select(lag_time=(0, 1), samples=True), seconds[:1]
            ),
        }
        for match, bad in cases.items():
            with pytest.raises(ValueError, match=f"patch 0: {match}"):
                self.measure(reference, bad)

    def test_several_sources(self, correlated):
        patch = seis.Patch(
            np.random.default_rng(0).normal(size=(3, 500)),
            {
                "time": seis.get_coord(start="2024-01-01", step=0.05, shape=500),
                "channel": np.arange(3),
            },
            ("channel", "time"),
        )
        lags = patch.correlate(channel=None)
        with pytest.raises(ValueError, match=r"several sources .*: select one"):
            self.measure(correlated[0], lags)
        one = lags.select(source_channel=(0, 1), samples=True)
        assert len(_lanes.lanes(one, lags=True)) == 3

    def test_other_functions_want_times(self, correlated):
        reference, _ = correlated
        seconds = np.arange(reference.shape[1]) / 20.0
        with pytest.raises(ValueError, match="waveforms have time and at most one"):
            pick.trigger(reference, on=3.0, off=1.0)
        with pytest.raises(ValueError, match="its time holds numbers, not times"):
            pick.trigger(self.labelled(reference, seconds), on=3.0, off=1.0)


class TestRates:
    """Rates that differ in their last digits are one rate: nothing is refused
    or resampled."""

    #: 33.3 Hz of SAC's spacing, as two readers give it.
    RATES = (33.3000333, 33.30000003)

    def test_dvv(self):
        reference, [tr] = dvv_traces(dvv=[0.002])
        reference = trace(reference.data, rate=self.RATES[0])
        current = [trace(tr.data, rate=rate) for rate in (*self.RATES, 33.301)]
        with pytest.warns(DvvFailedWarning, match="1 of 3"):
            table = wf.stretching(reference, current, lag_window=(5.0, 20.0), **BAND)
        assert table["status"].tolist() == [0, 0, 6]
        # the labels state the two steps: the results differ by their ratio alone
        first, second = 1 + table["dvv"][:2]
        assert first / second == pytest.approx(self.RATES[0] / self.RATES[1], rel=1e-9)

    def test_differential_times(self, monkeypatch):
        """Nothing is resampled."""
        monkeypatch.setattr(_xcorr, "_at_rate", None)
        near = obspy.Stream(
            trace(tr.data, tr.id, 100.0 * (1 + 1e-9 * (k % 3)), tr.stats.starttime)
            for k, tr in enumerate(SOURCE.stream)
        )
        want, got = (
            wf.correlation_differential_times(SOURCE.catalog, st, max_separation=1e6)
            for st in (SOURCE.stream, near)
        )
        assert len(want) == len(got) > 0
        np.testing.assert_allclose(got["lag"], want["lag"], atol=1e-5)

    def test_equal_rates(self):
        """Each the most common one, or the lowest, of those within 1e-5 of
        the lowest of them."""
        rates = np.array([50.0003, 100.0, 50.0, 50.0007, 33.3, np.nan])
        want = [50.0, 100.0, 50.0, 50.0007, 33.3, np.nan]
        np.testing.assert_array_equal(_lanes.equal_rates(rates), want)
        most = _lanes.equal_rates(np.array([19.99996, 20.0, 19.99998, 20.0]))
        assert most.tolist() == [20.0] * 4
        assert _lanes.equal_rates(np.zeros(0)).size == 0


def test_nothing_is_left():
    with pytest.warns(MissingWindowWarning, match="2 trace"):
        out = wf.trim_to(cable(2), TestPatches.PICKS, pre=1.0, post=2.0)
    assert isinstance(out, seis.Spool) and len(out) == 0
    assert wf.cluster(out).traces.empty
