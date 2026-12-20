"""The functions of `seis.waveform` on patches, spools and files: the results
of the same traces in an ObsPy stream."""

from __future__ import annotations

import numpy as np
import obspy
import pandas as pd
import pytest
import xarray as xr

import seis
import seis.waveform as wf
from seis import examples
from seis.core import _lanes
from seis.examples import make_source
from seis.warnings import DvvFailedWarning, MissingWindowWarning
from seis.waveform import _xcorr

SOURCE = make_source(n_events=3, n_stations=4)
T0 = obspy.UTCDateTime("2024-01-01")
T0_NS = np.datetime64(T0.ns, "ns")
LAGS = {"lag_window": (10.0, 60.0), "zero_lag": "center"}
BAND = {"freqmin": 0.5, "freqmax": 2.0}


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
    """Equal results: tables, datasets, or the windows of a spool."""
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    elif isinstance(a, xr.Dataset):
        xr.testing.assert_identical(a, b)
    else:
        assert len(a) == len(b) > 0
        for x, y in zip(a, b, strict=True):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(np.ravel(x.data), np.ravel(y.data))
            own = {"event_id", "pick_id", "cluster"} & set(x.coords)
            assert own and own == {"event_id", "pick_id", "cluster"} & set(y.coords)
            names = ["time", "reference_time", "offset", "station", "seed_channel"]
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
    for given in (patch, patch.transpose("time", "channel"), seis.spool(st)):
        same(function(given), want)


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("stretching", BAND),
        ("mwcs", {"window_length": 10.0, **BAND}),
        ("wcc", {"window_length": 10.0}),
        ("dtw", {"b": 10, "max_dvv": 0.02}),
    ],
)
def test_dvv(method, params):
    reference, current = examples.make_dvv_pair(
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
        for given in (patch, patch.transpose("time", "channel"), seis.spool(current)):
            same(function(first, given, **LAGS, **params), want)


def test_dvv_of_a_trace_with_a_gap():
    """Each part has a row; neither is as long as the reference."""
    reference, current = examples.make_dvv_pair(dvv=[0.002, 0.002], correlation=True)
    mask = np.arange(len(reference)) == 700
    split = trace(np.ma.masked_array(current[1].data, mask=mask), rate=20.0)
    with pytest.warns(seis.warnings.DvvFailedWarning, match="2 of 3"):
        table = wf.wcc(reference, [current[0], split], window_length=10.0, **LAGS)
    assert table["status"].tolist() == [0, 6, 6]
    with pytest.raises(ValueError, match="one channel without gaps, not 2 records"):
        wf.wcc(split, current, window_length=10.0, **LAGS)


def test_cluster_parts_of_a_trace_with_a_gap():
    st = cable(2)
    mask = np.arange(800) == 600
    st[1].data = np.ma.masked_array(st[1].data, mask=mask)
    ds = wf.cluster(st, max_lag=0.2)
    assert ds.seed_id.values.tolist() == ["XX.S0..HHZ", "XX.S1..HHZ", "XX.S1..HHZ"]
    assert ds.starttime.values[2] == ds.starttime.values[0] + np.timedelta64(6010, "ms")
    assert ds.status.values[0, 1] == 0


def test_a_trace_that_cannot_be_used():
    """It matters only where its component is picked."""
    st = event_stream()
    call = ON_EVENTS["dt"]
    for code in ("XX.A..LOG", "XX.A..HHZ"):
        bad = trace(np.ones(9), code, rate=0.0)
        if code.endswith("G"):
            same(call([bad, *st]), call(st))
        else:
            with pytest.raises(ValueError, match=r"XX\.A\.\.HHZ cannot be used"):
                call([bad, *st])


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
        if patch.get_array("seed_channel")[0].as_py() != "HHZ":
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
        assert w.dims == ("channel", "time") and w.shape == (1, 301)
        assert str(w.get_array("event_id")[0]) == "e"
        assert w.attrs["station"] == "A"

    def test_time_alone_with_its_code(self):
        """A `channel` along no dimension is the code of the one channel."""
        coords = {"time": self.patch().get_coord("time"), "channel": ((), ["HHZ"])}
        line = seis.Patch(self.X, coords, ("time",), {"station": "A"})
        [w] = wf.trim_to(line, self.PICKS, pre=1.0, post=2.0)
        assert w.dims == ("channel", "time")
        assert w.get_array("channel").to_pylist() == ["HHZ"]
        assert wf.cluster(w).seed_id.values.tolist() == [".A..HHZ"]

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
            lag = wf.cluster([patch, shifted], max_lag=2.5).lag.values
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
        coords = {"time": time, "seed_channel": (("channel",), ["HHZ", "HHZ"])}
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
        moved = clusters.reference_time.values - np.array(picks)
        assert (np.abs(moved) <= np.timedelta64(300, "ms")).all()
        # seis's own traces, and windows of windows
        again = wf.trim_to(seis.Stream(st), clusters, pre=0.5, post=1.5)
        assert len(again) == len(windows)

    @pytest.mark.parametrize("window", ["hann", {"pre": 1.0}, None])
    def test_other_windows(self, window):
        tr = cable(1)[0]
        tr.stats.window = window
        assert wf.cluster(tr).reference_time.values[0] == T0_NS

    def test_a_reference_time_of_the_user(self):
        tr = cable(1)[0]
        tr.stats.window = {"reference_time": str(T0 + 2), "event_id": None, "note": 1}
        out = wf.cluster(tr)
        assert out.reference_time.values[0] == T0_NS + np.timedelta64(2, "s")
        [w] = wf.trim_to(tr, out, pre=1.0, post=2.0)
        assert w.get_array("time")[0] == T0_NS + np.timedelta64(1, "s")

    def test_reference_times_that_are_none(self):
        for times in (np.array(["2024", "NaT"], "M8[ns]"), np.array([1.0, 2.0])):
            patch = TestPatches().patch(reference_time=(("distance",), times))
            assert "window" not in patch.to_obspy()[1].stats


class TestRates:
    """Rates that differ in their last digits are one rate."""

    #: 33.3 Hz of SAC's spacing, as two readers give it.
    RATES = (33.3000333, 33.30000003)

    def test_dvv(self):
        reference, [tr] = examples.make_dvv_pair(dvv=[0.002])
        reference = trace(reference.data, rate=self.RATES[0])
        current = [trace(tr.data, rate=rate) for rate in (*self.RATES, 33.301)]
        with pytest.warns(DvvFailedWarning, match="1 of 3"):
            table = wf.stretching(reference, current, lag_window=(5.0, 20.0), **BAND)
        assert table["status"].tolist() == [0, 0, 6]
        assert table["dvv"][0] == table["dvv"][1]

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
        """Each the lowest of those within the tolerance of it."""
        rates = np.array([50.00005, 100.0, 50.0, 50.00012, 33.3])
        want = [50.0, 100.0, 50.0, 50.00012, 33.3]
        assert _lanes.equal_rates(rates).tolist() == want
        assert _lanes.equal_rates(np.zeros(0)).size == 0


def test_nothing_is_left():
    with pytest.warns(MissingWindowWarning, match="2 trace"):
        out = wf.trim_to(cable(2), TestPatches.PICKS, pre=1.0, post=2.0)
    assert isinstance(out, seis.Spool) and len(out) == 0
    assert wf.cluster(out).sizes["trace"] == 0
