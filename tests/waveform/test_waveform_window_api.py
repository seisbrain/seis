"""``seis.waveform.cluster`` and ``trim_to``: synthetic truth, pick
matching, windows, warnings, recorded results bit for bit, and the SciPy
and ObsPy oracles."""

from __future__ import annotations

import platform
import sys
import warnings
from dataclasses import replace

import numpy as np
import obspy
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core.event import Arrival, Catalog, Event, Origin, Pick, WaveformStreamID
from obspy.signal.cross_correlation import correlate, correlate_template, xcorr_max
from scipy.cluster.hierarchy import dendrogram, fcluster
from scipy.cluster.hierarchy import linkage as scipy_linkage
from seis._seis import xcorr as _xcorr
from shared import env_flag, restated
from waveform_helpers import cluster

import seis
import seis.waveform as wf
from seis.warnings import MissingWaveformWarning

RATE = 100.0
T0 = UTCDateTime(2024, 3, 1, 12, 0, 0, 123456)


def wavelet(t, at, freq=5.0):
    x = t - at
    return np.exp(-((x * freq / 0.6) ** 2)) * np.cos(2 * np.pi * freq * x)


def trace(data, start=T0, station="A", channel="HHZ", location="", network="XX"):
    header = {
        "network": network,
        "station": station,
        "location": location,
        "channel": channel,
        "sampling_rate": RATE,
        "starttime": start,
    }
    return obspy.Trace(np.asarray(data, dtype=np.float64), header=header)


def pick_row(time, station="A", channel="HHZ", phase="P", event="e0", location=""):
    return {
        "network": "XX",
        "station": station,
        "location": location,
        "channel": channel,
        "phase_hint": phase,
        "event_id": event,
        "resource_id": f"{event}/{station}/{channel}/{phase}",
        "time": pd.Timestamp(time.ns, unit="ns"),
    }


# ---------------------------------------------------------------- by picks


def events_stream(n=4, seed=0):
    """``n`` events at station A (Z, N, E), windows at different offsets
    from their P picks, with P and S picks."""
    rng = np.random.default_rng(seed)
    t = np.arange(1000) / RATE
    st, picks, truth = obspy.Stream(), [], {}
    for k in range(n):
        start = T0 + 86400 * k + rng.uniform(0, 1)
        at = 2.0 + rng.uniform(0, 3)
        p_time = start + at
        for comp in "ZNE":
            st += trace(
                wavelet(t, at) + 0.01 * rng.standard_normal(t.size),
                start,
                channel=f"HH{comp}",
            )
        picks.append(pick_row(p_time, event=f"e{k}"))
        picks.append(pick_row(p_time + 1.5, channel="HHN", phase="S", event=f"e{k}"))
        truth[f"e{k}"] = p_time
    return st, pd.DataFrame(picks), truth


class Window:
    """A window of `trim_to()`: its samples, the times of the first and the
    last, and its labels."""

    def __init__(self, patch):
        assert patch.dims[-1] == "time" and patch.shape[0] == 1
        [self.data] = patch.data
        times = patch.get_array("time").astype(np.int64)
        self.start, self.end = (UTCDateTime(ns=int(times[k])) for k in (0, -1))
        on_channel = [n for n, on in patch.coords.dim_map.items() if on != ("time",)]
        labels = {name: np.asarray(patch.get_array(name)) for name in on_channel}
        self.labels = {name: label[0] for name, label in labels.items() if len(label)}
        reference = self.labels["reference_time"].astype("datetime64[ns]")
        self.reference_time = UTCDateTime(ns=int(reference.astype(np.int64)))
        self.offset = self.labels["offset"]

    def first_of(self, orig):
        """The index in the trace ``orig`` of the first sample."""
        k = (self.start - orig.stats.starttime) * RATE
        assert abs(k - round(k)) < 1e-6  # a sample time of the trace
        return round(k)


def cut(*args, **kwargs):
    spool = wf.trim_to(*args, **kwargs)
    assert isinstance(spool, seis.Spool)
    return [Window(patch) for patch in spool]


def test_trim_to_picks_cuts_windows_at_true_times():
    st, picks, truth = events_stream()
    before = [(tr.stats.starttime, tr.data.copy()) for tr in st]
    spool = wf.trim_to(st, picks, pre=1.0, post=2.0)
    out = [Window(patch) for patch in spool]
    assert len(out) == len(st)
    for w, orig in zip(out, st, strict=True):
        pick = truth[w.labels["event_id"]]
        assert w.reference_time == pick
        assert len(w.data) == 301
        k = w.first_of(orig)
        np.testing.assert_array_equal(w.data, orig.data[k : k + 301])
        assert not np.shares_memory(w.data, orig.data)
        # The nearest sample: within half a sample, the offset being the rest.
        assert abs(w.offset) <= 0.5 / RATE
        late = (w.start.ns - pick.ns) / 1e9 + 1.0
        assert late == pytest.approx(w.offset, abs=1e-9)
        assert w.labels["pick_id"].endswith("/A/HHZ/P")
        assert w.labels["channel"] == orig.stats.channel
    # The input is unchanged.
    for tr, (start, data) in zip(st, before, strict=True):
        assert tr.stats.starttime == start and "window" not in tr.stats
        assert "processing" not in tr.stats
        np.testing.assert_array_equal(tr.data, data)
    # The wavelets peak at the picks: 1 s into each window, less the offset.
    for w in out[::3]:
        assert w.labels["channel"] == "HHZ"
        peak = np.argmax(w.data) / RATE + w.offset
        assert peak == pytest.approx(1.0, abs=0.6 / RATE)
    # The labels choose windows.
    assert len(spool.select(event_id="e2")) == 3


def test_s_phase_and_rounding_ties():
    st, picks, truth = events_stream(n=2)
    out = cut(st, picks, phase="S", pre=0.5, post=0.5)
    assert len(out) == 6
    for w in out:
        assert w.reference_time == truth[w.labels["event_id"]] + 1.5
        assert len(w.data) == 101


@pytest.mark.parametrize(
    ("pick", "pre", "post", "first", "count"),
    [
        (0.505, 0.0, 0.1, 51, 11),  # a tie: the later sample
        (0.995, 1.0, 0.1, 0, 111),  # half a sample before the trace: sample 0
        (1.005, 1.0, 0.1, 1, 111),  # half a sample after its start: sample 1
        (0.5, 0.0, 0.025, 50, 4),  # 2.5 samples long: rounded half up
        (0.5, 0.1, 0.0, 40, 11),  # pre = 0.1 s taken to the nanosecond
        (0.5051, 0.0, 0.0, 51, 1),
    ],
)
def test_windows_start_at_the_nearest_sample(pick, pre, post, first, count):
    tr = trace(np.arange(200.0), T0)
    picks = pd.DataFrame([pick_row(UTCDateTime(ns=T0.ns + round(pick * 1e9)))])
    [w] = cut(tr, picks, pre=pre, post=post)
    assert w.data[0] == first and len(w.data) == count
    expected = (first / RATE) - (pick - pre)
    assert w.offset == pytest.approx(expected, abs=1e-12)
    assert abs(w.offset) <= 0.5 / RATE


def test_windows_at_high_rates_are_exact():
    """2 MHz: sample times finer than a microsecond."""
    rate = 2e6
    tr = restated(trace(np.arange(5000.0), T0), sampling_rate=rate)
    picks = pd.DataFrame([pick_row(UTCDateTime(ns=T0.ns + 1_000_250))])  # sample 2000.5
    [w] = cut(tr, picks, pre=0.0005, post=0.0005)
    assert w.data[0] == 1001.0 and len(w.data) == 2001
    assert w.start.ns == T0.ns + 500_500
    tr = restated(tr, sampling_rate=-1.0)
    with pytest.raises(ValueError, match=r"a sampling rate of -1\.0 Hz"):
        wf.trim_to(tr, picks, pre=0.1, post=0.1)


def test_catalog_input_and_arrival_phases():
    """An ObsPy catalog; a pick without a phase hint takes its arrival's."""
    t = np.arange(600) / RATE
    cat, st = Catalog(), obspy.Stream()
    for k in range(2):
        start = T0 + 1000 * k
        p_time = start + 2.5 + 0.3 * k
        wid = WaveformStreamID("XX", "A", "", "HHZ")
        pick = Pick(time=p_time, waveform_id=wid, phase_hint=None if k else "P")
        origin = Origin(time=start, latitude=0, longitude=0, depth=1000)
        origin.arrivals = [Arrival(pick_id=pick.resource_id, phase="P")]
        event = Event(picks=[pick], origins=[origin])
        event.preferred_origin_id = origin.resource_id
        cat.append(event)
        st += trace(wavelet(t, 2.5 + 0.3 * k), start)
    out = cut(st, cat, pre=0.5, post=1.0)
    assert [w.start - st[0].stats.starttime for w in out] == [
        pytest.approx(2.0),
        pytest.approx(1002.3),
    ]
    assert out[0].labels["event_id"] != out[1].labels["event_id"]
    # A Trace alone is taken too.
    assert len(wf.trim_to(st[0], cat, pre=0.5, post=1.0)) == 1


def test_matching_by_seed_id_band_location_and_time():
    t0 = T0
    traces = [
        trace(np.zeros(500), t0, channel="HHZ"),  # 0: exact P pick on HHZ
        trace(np.zeros(500), t0, channel="HHE"),  # 1: band pick (HHZ/HHN): first
        trace(np.zeros(500), t0, channel="EHZ"),  # 2: other band: no pick
        trace(np.zeros(500), t0, channel="HHZ", location="10"),  # 3: band picks
        trace(np.zeros(500), t0 + 100, channel="HHZ"),  # 4: pick outside its span
        trace(np.zeros(500), t0, channel="HHZ", station="B"),  # 5: pick w/o channel
        trace(np.zeros(500), t0, channel="HHN"),  # 6: exact HHN pick, not first
    ]
    picks = pd.DataFrame(
        [
            pick_row(t0 + 2.0),
            pick_row(t0 + 1.9, channel="HHN"),
            pick_row(t0 + 2.2, station="B", channel=""),
            pick_row(t0 + 2.0, channel="HHZ", location="00"),  # no trace at 00
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (none about the two records without a pick)
        out = cut(obspy.Stream(traces), picks, pre=0.1, post=0.1)
    refs = {
        tuple(w.labels[c] for c in ("station", "channel", "location")): (
            w.reference_time - t0
        )
        for w in out
    }
    assert refs == {
        ("A", "HHZ", ""): 2.0,
        ("A", "HHE", ""): 2.0,
        ("A", "HHZ", "10"): 2.0,
        ("B", "HHZ", ""): 2.2,
        ("A", "HHN", ""): 1.9,
    }
    # Traces of a pick table with a location: matched to it only.
    loc = pd.DataFrame([pick_row(t0 + 2.0, location="10")])
    only = cut(obspy.Stream(traces), loc, pre=0.1, post=0.1)
    assert [w.labels["location"] for w in only] == ["10"]


def test_a_window_for_each_event():
    """Continuous records: in order of the records, and then of time."""
    long = trace(np.zeros(5000), T0)
    short = trace(np.zeros(300), T0 + 60)
    edge = trace(np.zeros(300), T0 + 100, station="E")
    picks = pd.DataFrame(
        [
            pick_row(T0 + 30, event="e2"),
            pick_row(T0 + 5, event="e1"),
            pick_row(T0 + 61, event="e3"),
            # Two picks of one event in one trace: the first is used.
            pick_row(T0 + 60.5, event="e3"),
            # 0.2 s from the start: a window from 0.3 s before is outside.
            pick_row(T0 + 100.2, station="E", event="e4"),
            # Of another channel: for this event there is no other.
            pick_row(T0 + 7, channel="HHN", event="e5"),
        ]
    )
    records = obspy.Stream([short, long, edge])
    with pytest.warns(MissingWaveformWarning) as rec:
        out = cut(records, picks, pre=0.3, post=1)
    [w] = rec
    assert str(w.message) == (
        "1 window(s) that reach beyond the data left out, of: XX.E..HHZ"
    )
    assert [(w.labels["event_id"], w.reference_time - T0) for w in out] == [
        ("e3", 61.0),
        ("e1", 5.0),
        ("e5", 7.0),
        ("e2", 30.0),
    ]
    # Up to the last sample is inside.
    [end] = cut(short, picks, pre=1.0, post=1.99)
    assert end.end == short.stats.endtime
    # Picks without an event id are each an event of their own.
    anonymous = picks.drop(columns=["event_id"]).iloc[2:4]
    out = cut(short, anonymous, pre=0.1, post=0.1)
    assert [w.reference_time - T0 for w in out] == [60.5, 61.0]


def test_records_that_overlap_give_a_pick_one_window():
    """The first record with the whole window gives it, so that no cluster is made of
    one waveform twice. Records of other channels and other picks have their own."""
    x = np.random.default_rng(0).normal(size=3000)
    first, second = trace(x[:1500]), trace(x[1000:], start=T0 + 10)
    records = [first, second, trace(x, channel="HHN")]
    names = [("e0", 12.0), ("e1", 14.5), ("e2", 20.0), ("e3", 29.5)]
    picks = pd.DataFrame([pick_row(T0 + at, event=name) for name, at in names])
    with pytest.warns(MissingWaveformWarning, match=r"^2 window\(s\)"):
        spool = wf.trim_to(records, picks, pre=1.0, post=2.0)
    vertical = [w for w in spool if w.get_array("channel")[0] == "HHZ"]
    # (e1's window is whole in the second record alone, e3's in none)
    assert [w.get_array("event_id")[0] for w in vertical] == ["e0", "e1", "e2"]
    assert len(spool) == 6
    for w, (_, at) in zip(vertical, names, strict=False):
        begin = round((at - 1.0) * RATE)
        np.testing.assert_array_equal(w.data.ravel(), x[begin : begin + 301])
    assert len(wf.cluster(vertical, max_lag=0.3).traces) == 3


def test_trim_to_errors():
    st, picks, _ = events_stream(n=1)
    with pytest.raises(ValueError, match="phase: must be 'P' or 'S'"):
        wf.trim_to(st, picks, phase="Pn", pre=1, post=1)
    with pytest.raises(ValueError, match="picks: there is no column phase_hint"):
        wf.trim_to(st, picks.drop(columns="phase_hint"), pre=1, post=1)
    for pre, post in [(np.nan, 1.0), (1.0, np.inf), ("1", 1.0), (True, 1), (1.0, -2.0)]:
        with pytest.raises(ValueError, match=r"pre|post"):
            wf.trim_to(st, picks, pre=pre, post=post)
    with pytest.raises(TypeError):
        wf.trim_to(st, picks)  # pre and post are required
    assert len(wf.trim_to(st, picks, pre=np.int64(1), post=np.float32(1))) == 3
    # No picks at all: every trace warned about and dropped.
    with pytest.warns(MissingWaveformWarning, match="3 record"):
        assert len(wf.trim_to(st, picks.iloc[:0], pre=1, post=1)) == 0
    # A clustering: of this stream only.
    z = st.select(channel="HHZ")
    clusters = wf.cluster(z)
    with pytest.raises(ValueError, match="phase: clusters have none"):
        wf.trim_to(z, clusters, pre=1, post=1, phase="S")
    with pytest.raises(
        ValueError, match="the waveforms have 3 traces but the clustering 1"
    ):
        wf.trim_to(st, clusters, pre=1, post=1)
    moved = obspy.Stream([restated(z[0], starttime=z[0].stats.starttime + 0.01)])
    with pytest.raises(ValueError, match=r"trace 0 is XX\.A\.\.HHZ starting"):
        wf.trim_to(moved, clusters, pre=1, post=1)
    traces = clusters.traces
    for changed, match in (
        (
            traces.drop(columns="reference_time"),
            "no column reference_time;",
        ),
        (traces.assign(reference_time=pd.NaT), "reference times that are not times"),
        (traces.assign(time_shift=np.inf), "time shifts that are not finite"),
    ):
        with pytest.raises(ValueError, match=match):
            wf.trim_to(z, replace(clusters, traces=changed), pre=1, post=1)
    resampled = restated(z, sampling_rate=50.0)
    with pytest.raises(ValueError, match=r"has 50\.0 Hz but the clustering 100\.0"):
        wf.trim_to(resampled, clusters, pre=1, post=1)
    # Duplicate ids: the start times keep the traces apart, in order.
    two = obspy.Stream([z[0], restated(z[0], starttime=z[0].stats.starttime + 1)])
    pair = wf.cluster(two)
    with pytest.raises(ValueError, match=r"trace 0 is XX\.A\.\.HHZ starting"):
        wf.trim_to(obspy.Stream([two[1], two[0]]), pair, pre=1, post=1)
    assert len(wf.trim_to(two, pair, pre=-1, post=2)) == 2


# ------------------------------------------------------------- clustering


def shifted_stream(arrivals, n=1000, noise=0.02, seed=0, starts=None, freq=5.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    starts = np.zeros(len(arrivals)) if starts is None else starts
    return obspy.Stream(
        [
            trace(
                wavelet(t, at, freq) + noise * rng.standard_normal(n),
                T0 + s,
                station=f"S{k:02d}",
            )
            for k, (at, s) in enumerate(zip(arrivals, starts, strict=True))
        ]
    )


def test_the_three_parts():
    st = shifted_stream([5.0, 5.13, 4.91, 5.05])
    st += trace(st[0].data, T0, station="S00")  # a duplicate, kept apart
    clusters = wf.cluster(st, max_lag=0.5, linkage="average", min_cc=0.6)
    assert isinstance(clusters, wf.Clusters)
    traces, pairs, linkage = clusters.traces, clusters.pairs, clusters.tree
    assert list(traces) == [
        "seed_id",
        "time_min",
        "patch",
        "event_id",
        "cluster",
        "time_shift",
        "stack_cc",
        "reference_time",
    ]
    assert traces["seed_id"].tolist() == [tr.id for tr in st]
    assert traces["seed_id"].dtype == traces["event_id"].dtype == "str"
    assert (traces["event_id"] == "").all()  # (cut at no pick)
    assert (traces["time_min"] == np.datetime64(T0.ns, "ns")).all()
    assert pairs.dims == ("trace", "other") and linkage.shape == (4, 4)
    assert pairs.get_coord("lag").units == "s"
    assert pairs.attrs == {
        "max_lag": 0.5,
        "linkage": "average",
        "min_cc": 0.6,
        "sampling_rate": RATE,
    }
    lag = pairs.get_array("lag")
    np.testing.assert_array_equal(pairs.data, pairs.data.T)
    np.testing.assert_array_equal(lag, -lag.T)
    np.testing.assert_array_equal(np.diag(pairs.data), 1.0)
    # A selection takes the lags of the pairs it takes.
    pair = pairs.select(trace=(0, 0), other=(4, 4))
    assert pair.data == pairs.data[0, 4] == pytest.approx(1.0)
    assert pair.get_array("lag") == lag[0, 4] == pytest.approx(0.0, abs=1e-6)
    # The binding's, in SciPy's condensed order.
    out = cluster([tr.data for tr in st], max_lag=0.5, linkage="average", min_cc=0.6)
    upper = np.triu_indices(5, 1)
    np.testing.assert_array_equal(lag[upper], out["lag"])
    np.testing.assert_array_equal(linkage, out["linkage"])
    np.testing.assert_array_equal(traces["time_shift"], out["shift"])
    tree = dendrogram(linkage, no_plot=True)
    assert sorted(tree["leaves"]) == [0, 1, 2, 3, 4]
    # Times without a window count from the start: the reference is the
    # start time less the shift.
    expected = T0.ns - np.round(traces["time_shift"] * 1e9).astype(np.int64)
    np.testing.assert_array_equal(traces["reference_time"].astype(np.int64), expected)


@pytest.mark.parametrize("linkage", ["single", "complete", "average", "weighted"])
def test_cluster_then_trim_to_lines_the_windows_up(linkage):
    rng = np.random.default_rng(3)
    arrivals = 5.0 + rng.uniform(-0.3, 0.3, 12)
    starts = rng.uniform(-0.05, 0.05, 12)  # off the sample grid too
    st = shifted_stream(arrivals, starts=starts)
    clusters = wf.cluster(st, max_lag=0.8, linkage=linkage)
    shift = clusters.traces.time_shift.to_numpy()
    assert np.ptp(arrivals + shift) < 2e-3
    assert abs(shift.mean()) < 1e-9
    assert set(clusters.traces.cluster) == {0}
    assert (clusters.traces.stack_cc > 0.95).all()
    out = cut(st, clusters, pre=-4.0, post=6.0)
    # Each true arrival is at one time of its window, less the offset.
    at = np.array(
        [
            (T0 + s + a) - w.start + w.offset
            for w, s, a in zip(out, starts, arrivals, strict=True)
        ]
    )
    assert np.ptp(at) < 2e-3
    for w, orig, s in zip(out, st, shift, strict=True):
        moved = (w.reference_time.ns - orig.stats.starttime.ns) / 1e9
        assert moved == pytest.approx(-s, abs=1e-9) and w.labels["cluster"] == 0
        assert len(w.data) == 201
        k = w.first_of(orig)
        np.testing.assert_array_equal(w.data, orig.data[k : k + 201])
    # The input is unchanged.
    assert [tr.stats.starttime for tr in st] == [T0 + s for s in starts]


def test_picks_then_cluster_refines_the_reference_times():
    """Windows cut at picks off by up to 50 ms count from their picks: the
    clustering's reference times are the arrivals to under 2 ms."""
    rng = np.random.default_rng(5)
    st, picks, truth = events_stream(n=6, seed=2)
    picks["time"] = picks["time"] + pd.to_timedelta(
        rng.uniform(-0.05, 0.05, len(picks)), "s"
    )
    z = st.select(channel="HHZ")
    windows = wf.trim_to(z, picks, pre=1.5, post=3.0)
    clusters = wf.cluster(windows, max_lag=0.3)
    at_picks = [Window(patch) for patch in windows]
    assert clusters.traces.event_id.tolist() == [w.labels["event_id"] for w in at_picks]
    arrival = [truth[w.labels["event_id"]] for w in at_picks]
    on_picks = [w.reference_time - a for w, a in zip(at_picks, arrival, strict=True)]
    refined = clusters.traces.reference_time.astype(np.int64)
    refined = [UTCDateTime(ns=r) - a for r, a in zip(refined, arrival, strict=True)]
    assert np.ptp(on_picks) > 0.02
    assert np.ptp(refined) < 2e-3
    # Cut again around them: the windows line up, and keep their true times.
    final = cut(windows, clusters, pre=0.5, post=1.0)
    errors = [
        (a - w.start) - (0.5 - w.offset) for w, a in zip(final, arrival, strict=True)
    ]
    assert np.ptp(errors) < 2e-3
    for w, at_pick, a in zip(final, at_picks, arrival, strict=True):
        assert abs(w.start - (a - 0.5)) < 0.06
        # They keep what the first cut said, but for the times.
        assert w.labels["cluster"] == 0
        for name in ("event_id", "pick_id", "channel"):
            assert w.labels[name] == at_pick.labels[name]


def test_min_cc_splits_clusters_and_lone_traces_keep_their_times():
    rng = np.random.default_rng(1)
    t = np.arange(1000) / RATE
    data = [wavelet(t, 4.0 + 0.03 * k) for k in range(4)]
    data += [-wavelet(t, 5.0 - 0.04 * k, freq=11.0) for k in range(3)]
    data.insert(3, 0.3 * rng.standard_normal(t.size))
    st = obspy.Stream([trace(x, station=f"S{k}") for k, x in enumerate(data)])
    clusters = wf.cluster(st, max_lag=0.5, min_cc=0.8)
    traces = clusters.traces
    assert traces.cluster.tolist() == [0, 0, 0, 1, 0, 2, 2, 2]
    assert traces.time_shift[3] == 0.0 and np.isnan(traces.stack_cc[3])
    assert traces.reference_time[3] == np.datetime64(T0.ns, "ns")
    for c in (0, 2):
        assert abs(traces.time_shift[traces.cluster == c].mean()) < 1e-9
    out = cut(st, clusters, pre=-3.0, post=3.0)
    assert out[3].labels["cluster"] == 1 and out[3].reference_time == T0
    assert out[3].start == T0 + 3.0


def test_stack_cc_is_the_correlation_with_the_other_traces():
    """Traces of different lengths: ``stack_cc`` equals the correlation
    with the mean of the other lined-up traces (each demeaned, scaled to
    unit root mean square and at its nearest sample) where they overlap,
    computed here independently."""
    rng = np.random.default_rng(4)
    lengths = [900, 700, 1000, 800]
    arrivals = [4.0, 4.07, 3.95, 4.12]
    st = obspy.Stream()
    for k, (n, at) in enumerate(zip(lengths, arrivals, strict=True)):
        t = np.arange(n) / RATE
        x = wavelet(t, at) + 0.1 * rng.standard_normal(n)
        st += trace(x, station=f"S{k}")
    clusters = wf.cluster(st, max_lag=0.3)
    assert set(clusters.traces.cluster) == {0}
    shifts = clusters.traces.time_shift.to_numpy()
    # Each at its nearest sample, as the stack is built.
    offsets = np.round((shifts - shifts.min()) * RATE).astype(int)
    grid = np.full((4, offsets.max() + max(lengths)), np.nan)
    for k, tr in enumerate(st):
        x = tr.data - tr.data.mean()
        grid[k, offsets[k] : offsets[k] + len(x)] = x / np.sqrt(np.mean(x**2))
    for k in range(4):
        others = np.delete(grid, k, axis=0)
        here = ~np.isnan(grid[k]) & (np.sum(~np.isnan(others), axis=0) > 0)
        stack = np.nanmean(others[:, here], axis=0)
        expected = np.corrcoef(grid[k, here], stack)[0, 1]
        assert clusters.traces.stack_cc[k] == pytest.approx(expected, abs=1e-9)
        assert 0.3 < expected < 0.99


#: What the clustering of `test_same_bits_for_different_lengths` gave before
#: traces of one length were compared both ways (#205): the shifted start
#: times (ns) and ``stack_cc`` (hex), for single and average linkage alike.
GOLDEN_STARTS = [
    1704067200158175089, 1704067200069932377, 1704067200062279891,
    1704067199929091445, 1704067199938093384, 1704067200084793561,
    1704067199896767200, 1704067199926752154, 1704067199912131527,
    1704067200053483372,
]  # fmt: skip
GOLDEN_STACK_CC = [
    "0x1.bea02fcd2c430p-1", "0x1.dea72ef5372ccp-1", "0x1.db1dbab052391p-1",
    "0x1.dfc69f69c10c7p-1", "0x1.bd8e9ffbd9f5ap-1", "0x1.df63ec4624116p-1",
    "0x1.e2b9f368dd18cp-1", "0x1.e289d8193d708p-1", "0x1.b70695b44563bp-1",
    "0x1.e58ce2aa6db39p-1",
]  # fmt: skip


#: Bit for bit only where the goldens were recorded (numpy's exp and cos
#: differ in the last bits elsewhere), as for every exact golden.
EXACT = (
    env_flag("SEIS_GOLDEN_EXACT")
    and sys.platform == "linux"
    and platform.machine() == "x86_64"
)


@pytest.mark.parametrize("linkage", ["single", "average"])
def test_same_bits_for_different_lengths(linkage):
    """The clustering of traces of different lengths and its shifts are bit
    for bit as they were recorded."""
    rng = np.random.default_rng(11)
    t = np.arange(400) / 100.0
    st = obspy.Stream()
    for k in range(10):
        at = 2.0 + rng.uniform(-0.2, 0.2)
        freq, sign = (4.0, 1.0) if k % 4 else (8.0, -1.0)
        x = sign * np.exp(-(((t - at) * freq / 0.6) ** 2))
        x = x * np.cos(2 * np.pi * freq * (t - at))
        x = x + 0.05 * rng.standard_normal(t.size)
        start = UTCDateTime(2024, 1, 1) + 0.0007 * k
        st += obspy.Trace(
            x[: t.size - k],
            header={
                "network": "XX",
                "station": f"S{k}",
                "channel": "HHZ",
                "sampling_rate": 100.0,
                "starttime": start,
            },
        )
    first = st[0].stats.starttime.ns
    starts = np.array([(tr.stats.starttime.ns - first) / 10**9 for tr in st])
    data = [tr.data for tr in st]
    out = cluster(data, starts, max_lag=0.3, linkage=linkage, min_cc=0.6)
    moved = [
        tr.stats.starttime.ns + round(float(s) * 10**9)
        for tr, s in zip(st, out["shift"], strict=True)
    ]
    golden = [float.fromhex(c) for c in GOLDEN_STACK_CC]
    if EXACT:
        assert moved == GOLDEN_STARTS
    # Elsewhere other math libraries change the data's last bits.
    np.testing.assert_allclose(moved, GOLDEN_STARTS, rtol=0, atol=1000)
    # stack_cc (normalized stack correlations, not shifts) differed in its
    # last bit between the CI wheel and a local build: to 1e-12 everywhere.
    np.testing.assert_allclose(out["stack_cc"], golden, rtol=0, atol=1e-12)
    assert list(out["cluster"]) == [0, 1, 1, 1, 0, 1, 1, 1, 0, 1]


def labelled(stream, name, values):
    """A patch of each trace with a coordinate along its channel."""
    patches = []
    for patch, value in zip(seis.spool(stream), values, strict=True):
        coords = {n: (patch.coords.dim_map[n], c) for n, c in patch.coords.items()}
        coords[name] = (("seed_id",), value)
        patches.append(seis.Patch(patch.data, coords, patch.dims, dict(patch.attrs)))
    return patches


def test_cluster_edge_cases():
    with pytest.raises(ValueError, match="waveforms: there are none"):
        wf.cluster(obspy.Stream())
    one = wf.cluster(trace(np.arange(10.0)))
    assert one.pairs.shape == (1, 1) and one.tree.shape == (0, 4)
    assert one.traces.time_shift[0] == 0.0 and one.traces.cluster[0] == 0
    # Traces count from their start times, wherever those are: these, a
    # minute apart, are compared.
    st = obspy.Stream(
        [
            trace(
                np.random.default_rng(k).normal(size=100), T0 + 60 * k, station=f"S{k}"
            )
            for k in range(3)
        ]
    )
    assert np.isfinite(wf.cluster(st, max_lag=0.1).pairs.data).all()
    # Windows count from their reference times: these, a minute apart from
    # their starts, never overlap within the search, so stay apart, not moved.
    origins = [
        np.array([(tr.stats.starttime - 60 * k).ns], dtype="datetime64[ns]")
        for k, tr in enumerate(st)
    ]
    clusters = wf.cluster(labelled(st, "reference_time", origins), max_lag=0.1)
    assert clusters.traces.cluster.tolist() == [0, 1, 2]
    assert (clusters.traces.time_shift == 0).all()
    for values in clusters.pairs.data, clusters.pairs.get_array("lag"):
        assert np.isnan(values[np.triu_indices(3, 1)]).all()
    np.testing.assert_array_equal(
        clusters.traces.reference_time.astype(np.int64),
        [tr.stats.starttime.ns - 60 * k * 10**9 for k, tr in enumerate(st)],
    )


def test_cluster_errors_name_the_traces():
    st = shifted_stream([5.0, 5.1, 5.2])
    st = st[:1] + restated(st[1:2], sampling_rate=50.0) + st[2:]
    with pytest.raises(
        ValueError, match=r"XX.A?.*100.0 Hz, other rates in XX.S01..HHZ"
    ):
        wf.cluster(st)
    st = shifted_stream([5.0, 5.1, 5.2])
    data = st[2].data.copy()
    data[5] = np.nan
    st = st[:2] + obspy.Stream([obspy.Trace(data, st[2].stats)])
    with pytest.raises(ValueError, match=r"non-finite samples in XX.S02..HHZ;"):
        wf.cluster(st)
    st = shifted_stream([5.0, 5.1])
    for value in (np.array([3.0]), np.array(["NaT"], dtype="datetime64[ns]")):
        with pytest.raises(ValueError, match=r"reference_time of XX\.S00\.\.HHZ is no"):
            wf.cluster(labelled(st, "reference_time", [value, value]))
    many = obspy.Stream(
        [trace(np.full(10, np.inf), station=f"Q{k:02d}") for k in range(23)]
    )
    with pytest.raises(ValueError, match=r"Q19\.\.HHZ and 3 more;"):
        wf.cluster(many)
    # Of 1000 samples 999 stay inside at most, of which a pair needs two.
    assert np.isfinite(wf.cluster(st, max_lag=4.99).pairs.data).all()
    with pytest.raises(
        ValueError, match=r"max_lag: without 5 s at each end nothing .* 10 s"
    ):
        wf.cluster(st, max_lag=5.0)
    # Half a sample is rounded up, as when the traces are compared.
    short = obspy.Stream([restated(tr, sampling_rate=25.0) for tr in st])
    for tr in short:
        tr.data = tr.data[450:476]
    with pytest.raises(ValueError, match=r"max_lag: without 0\.5 s"):
        wf.cluster(short, max_lag=0.5)
    assert len(wf.cluster(st[:1], max_lag=5.0).traces) == 1  # (no pair)
    with pytest.raises(ValueError, match="linkage: must be one of"):
        wf.cluster(st, linkage="ward")
    with pytest.raises(ValueError, match=r"min_cc: must be from 0 to 1, got -0\.1"):
        wf.cluster(st, min_cc=-0.1)
    with pytest.raises(TypeError):
        wf.cluster(st, cc_req=0.5)


# ------------------------------------------------------- SciPy and ObsPy


@pytest.mark.parametrize("method", ["single", "complete", "average", "weighted"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_linkage_matches_scipy(method, seed):
    """``scipy.cluster.hierarchy.linkage`` of the same distances gives the
    same matrix (distances to 1e-12, merges exactly); ``fcluster`` at
    ``1 - min_cc`` the same clusters."""
    rng = np.random.default_rng(seed)
    t = np.arange(600) / RATE
    data = [
        wavelet(t, 3.0 + rng.uniform(-0.2, 0.2), freq=rng.choice([3.0, 5.0, 8.0]))
        + rng.uniform(0.05, 0.6) * rng.standard_normal(t.size)
        for _ in range(25)
    ]
    out = cluster(data, max_lag=0.4, linkage=method, min_cc=0.4)
    ref = scipy_linkage(np.nan_to_num(1.0 - out["cc"], nan=2.0), method=method)
    np.testing.assert_array_equal(out["linkage"][:, [0, 1, 3]], ref[:, [0, 1, 3]])
    np.testing.assert_allclose(out["linkage"][:, 2], ref[:, 2], rtol=0, atol=1e-12)
    labels = fcluster(ref, 1 - 0.4, criterion="distance")
    same = labels[:, None] == labels[None, :]
    ours = out["cluster"][:, None] == out["cluster"][None, :]
    np.testing.assert_array_equal(ours, same)


@pytest.mark.parametrize("shift", [0.0137, -0.0421, 0.13])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_pair_lags_match_obspy(shift, noise):
    """A pair of traces of one length starting together: ObsPy's
    ``correlate_template(normalize="full")`` of the middle of each
    (``max_lag`` in from each end) with the other, the mean of the two
    refined by the same cosine, gives the lag and cc to 1e-9; ``xcorr_max``
    of ``correlate(a, b)`` the same whole-sample lag with the opposite
    sign."""
    rng = np.random.default_rng(7)
    t = np.arange(800) / RATE
    a = wavelet(t, 4.0) + noise * rng.standard_normal(t.size)
    b = wavelet(t, 4.0 + shift) + noise * rng.standard_normal(t.size)
    max_lag = 0.3
    lags = round(max_lag * RATE)
    out = cluster([a, b], max_lag=max_lag)
    there, back = (
        correlate_template(
            y, x[lags:-lags], mode="valid", normalize="full", demean=True
        )
        for x, y in ((a, b), (b, a))
    )
    cc = (there + back[::-1]) / 2
    k = int(np.argmax(cc))
    ym, y0, yp = cc[k - 1 : k + 2]
    w = np.arccos((ym + yp) / (2 * y0))
    p = np.arctan2(ym - yp, 2 * y0 * np.sin(w))
    # The delay of b behind a (ObsPy's shift is that of a behind b).
    assert out["lag"][0] == pytest.approx((k - lags - p / w) / RATE, abs=1e-9)
    assert out["cc"][0] == pytest.approx(y0 / np.cos(p), abs=1e-9)
    full = correlate(a, b, lags, demean=True, normalize="naive")
    whole, _ = xcorr_max(full, abs_max=False)
    assert round(out["lag"][0] * RATE) == -whole


@pytest.mark.parametrize("shift", [0.0137, -0.0421, 0.13])
def test_pair_lags_have_the_sign_of_the_differential_times(shift):
    """A second trace ``shift`` s late has the lag ``shift`` in `cluster`, as in
    `correlation_differential_times` (regression: the clustering's lag had the
    opposite sign)."""
    t = np.arange(800) / RATE
    a, b = wavelet(t, 4.0), wavelet(t, 4.0 + shift)
    pair = cluster([a, b], max_lag=0.3)
    at, one, other = np.array([400.0]), np.array([0]), np.array([1])
    rates = np.full(2, RATE)
    measured = _xcorr.measure([a, b], rates, one, at, other, at, max_lag=0.3)
    assert measured["lag"][0] == pytest.approx(shift, abs=1e-4)
    assert pair["lag"][0] == pytest.approx(measured["lag"][0], abs=1e-4)
    clusters = wf.cluster(obspy.Stream([trace(a), trace(b, station="B")]), max_lag=0.3)
    lag = clusters.pairs.get_array("lag")
    assert lag.tolist() == [[0.0, pair["lag"][0]], [-pair["lag"][0], 0.0]]


@pytest.mark.parametrize("swap", [False, True])
def test_pair_lags_keep_their_sign_with_a_shorter_trace(swap):
    """A shorter trace, starting 1.5123 s after the longer one, whose
    wavelet lies 52.3 ms after the longer trace's on those times: the lag is
    the delay of the second trace behind the first in either order (the
    shorter trace is the template when it comes first or second), and the
    shifts take it out."""
    long, short = (
        wavelet(np.arange(800) / RATE, 4.0),
        wavelet(np.arange(500) / RATE, 2.54),
    )
    data, start, delay = [long, short], [0.0, 1.5123], 0.0523
    if swap:
        data, start, delay = data[::-1], start[::-1], -delay
    out = cluster(data, start, max_lag=0.3)
    assert out["lag"][0] == pytest.approx(delay, abs=1e-4)
    assert out["shift"][1] - out["shift"][0] == pytest.approx(-out["lag"][0], abs=1e-12)
