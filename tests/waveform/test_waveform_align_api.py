"""``aseis.waveform.align_picks`` and ``align_similarity``: synthetic truth,
pick matching, warnings, and the SciPy and ObsPy oracles."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core.event import Arrival, Catalog, Event, Origin, Pick, WaveformStreamID
from obspy.signal.cross_correlation import correlate, correlate_template, xcorr_max
from scipy.cluster.hierarchy import fcluster
from scipy.cluster.hierarchy import linkage as scipy_linkage

import aseis
import aseis.waveform as wf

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
    return aseis.Trace(np.asarray(data, dtype=np.float64), header=header)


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
    st, picks, truth = aseis.Stream(), [], {}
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


def test_align_picks_puts_each_pick_at_the_reference_time():
    st, picks, truth = events_stream()
    before = [(tr.stats.starttime, tr.data.copy()) for tr in st]
    out = wf.align_picks(st, picks)
    assert isinstance(out, aseis.Stream) and len(out) == len(st)
    for tr, orig in zip(out, st, strict=True):
        a = tr.stats.alignment
        assert a.method == "picks"
        pick = truth[a.event_id]
        # Exact in nanoseconds: the pick is now at UTCDateTime(0).
        assert (pick - orig.stats.starttime) == (UTCDateTime(0) - tr.stats.starttime)
        assert (
            tr.stats.starttime.ns
            == orig.stats.starttime.ns + UTCDateTime(0).ns - pick.ns
        )
        assert a.shift == (tr.stats.starttime.ns - orig.stats.starttime.ns) / 10**9
        assert a.pick_id.endswith("/A/HHZ/P")
        assert tr.stats.processing[-1].startswith("aseis ")
        assert "align_picks(phase='P'::reference_time=" in tr.stats.processing[-1]
        np.testing.assert_array_equal(tr.data, orig.data)
        assert tr.data is not orig.data
    # The input is unchanged.
    for tr, (start, data) in zip(st, before, strict=True):
        assert tr.stats.starttime == start and "alignment" not in tr.stats
        assert "processing" not in tr.stats
        np.testing.assert_array_equal(tr.data, data)
    # Aligned, the wavelets coincide: times are seconds from the pick.
    z = out.select(channel="HHZ")
    peaks = [tr.times("timestamp")[np.argmax(tr.data)] for tr in z]
    np.testing.assert_allclose(peaks, 0.0, atol=0.6 / RATE)


def test_reference_time_and_s_phase():
    st, picks, truth = events_stream(n=2)
    ref = UTCDateTime(2000, 1, 1)
    out = wf.align_picks(st, picks, phase="S", reference_time=ref)
    for tr, orig in zip(out, st, strict=True):
        s_pick = truth[tr.stats.alignment.event_id] + 1.5
        assert tr.stats.starttime - ref == orig.stats.starttime - s_pick
    assert wf.align_picks(st, picks, reference_time="2000-01-01")[
        0
    ].stats.starttime == (out[0].stats.starttime + 1.5)


def test_catalog_input_and_arrival_phases():
    """An ObsPy catalog; a pick without a phase hint takes its arrival's."""
    t = np.arange(600) / RATE
    cat, st = Catalog(), aseis.Stream()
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
    out = wf.align_picks(st, cat)
    assert [tr.stats.starttime.timestamp for tr in out] == [-2.5, -2.8]
    assert out[0].stats.alignment.event_id != out[1].stats.alignment.event_id
    # A Trace alone is taken too.
    assert len(wf.align_picks(st[0], cat)) == 1


def test_matching_by_seed_id_band_location_and_time():
    t0 = T0
    traces = [
        trace(np.zeros(500), t0, channel="HHZ"),  # 0: exact P pick on HHZ
        trace(np.zeros(500), t0, channel="HHE"),  # 1: band pick (HHZ/HHN): earliest
        trace(np.zeros(500), t0, channel="EHZ"),  # 2: other band: no pick
        trace(np.zeros(500), t0, channel="HHZ", location="10"),  # 3: band picks
        trace(np.zeros(500), t0 + 100, channel="HHZ"),  # 4: pick outside its span
        trace(np.zeros(500), t0, channel="HHZ", station="B"),  # 5: pick w/o channel
        trace(np.zeros(500), t0, channel="HHN"),  # 6: exact HHN pick, not earliest
    ]
    picks = pd.DataFrame(
        [
            pick_row(t0 + 2.0),
            pick_row(t0 + 1.9, channel="HHN"),
            pick_row(t0 + 2.2, station="B", channel=""),
            pick_row(t0 + 2.0, channel="HHZ", location="00"),  # no trace at 00
        ]
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", wf.UnalignedTraceWarning)
        out = wf.align_picks(aseis.Stream(traces), picks)
    [w] = rec
    assert str(w.message) == (
        "2 trace(s) left out (2 without a P pick in their time span): "
        "XX.A..EHZ, XX.A..HHZ"
    )
    starts = {
        (
            tr.stats.station,
            tr.stats.channel,
            tr.stats.location,
        ): tr.stats.starttime.timestamp
        for tr in out
    }
    assert starts == {
        ("A", "HHZ", ""): -2.0,
        ("A", "HHE", ""): -1.9,
        ("A", "HHZ", "10"): -1.9,
        ("B", "HHZ", ""): -2.2,
        ("A", "HHN", ""): -1.9,
    }
    # Traces of a pick table with a location: matched to it only.
    loc = pd.DataFrame([pick_row(t0 + 2.0, location="10")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wf.UnalignedTraceWarning)
        only = wf.align_picks(aseis.Stream(traces), loc)
    assert [tr.stats.location for tr in only] == ["10"]


def test_ambiguous_and_missing_traces_warn_and_are_dropped():
    long = trace(np.zeros(5000), T0)  # 50 s holding two events' picks
    short = trace(np.zeros(300), T0 + 60)
    picks = pd.DataFrame(
        [
            pick_row(T0 + 5, event="e1"),
            pick_row(T0 + 30, event="e2"),
            pick_row(T0 + 61, event="e3"),
            # Two picks of one event in one trace: the earliest is used.
            pick_row(T0 + 61.5, event="e3"),
        ]
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", wf.UnalignedTraceWarning)
        out = wf.align_picks(aseis.Stream([long, short]), picks)
    [w] = rec
    assert str(w.message) == (
        "1 trace(s) left out (1 with P picks of more than one event): XX.A..HHZ"
    )
    assert [tr.stats.starttime.timestamp for tr in out] == [-1.0]
    # Picks without an event id are each an event of their own.
    anonymous = picks.drop(columns=["event_id"]).iloc[2:]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", wf.UnalignedTraceWarning)
        none = wf.align_picks(aseis.Stream([short]), anonymous)
    assert len(none) == 0 and len(rec) == 1
    assert issubclass(wf.UnalignedTraceWarning, wf.WaveformWarning)


def test_one_warning_for_both_reasons_and_any_channel_counts():
    """A pick of another event on another channel of the instrument makes
    a trace ambiguous even when its own channel has a pick."""
    traces = [trace(np.zeros(500), T0), trace(np.zeros(500), T0, station="Z")]
    picks = pd.DataFrame(
        [pick_row(T0 + 1, event="e1"), pick_row(T0 + 2, channel="HHN", event="e2")]
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", wf.UnalignedTraceWarning)
        out = wf.align_picks(aseis.Stream(traces), picks)
    assert len(out) == 0
    [w] = rec
    assert str(w.message) == (
        "2 trace(s) left out (1 without a P pick in their time span; 1 with P "
        "picks of more than one event): XX.A..HHZ, XX.Z..HHZ"
    )


def test_align_picks_errors():
    st, picks, _ = events_stream(n=1)
    with pytest.raises(ValueError, match="phase must be 'P' or 'S'"):
        wf.align_picks(st, picks, phase="Pn")
    with pytest.raises(ValueError, match=r"missing columns \['phase_hint'\]"):
        wf.align_picks(st, picks.drop(columns="phase_hint"))
    # No picks at all: every trace warned about and dropped.
    with pytest.warns(wf.UnalignedTraceWarning, match="3 trace"):
        assert len(wf.align_picks(st, picks.iloc[:0])) == 0
    assert len(wf.align_picks(aseis.Stream(), picks)) == 0


# ------------------------------------------------------------ by similarity


def shifted_stream(arrivals, n=1000, noise=0.02, seed=0, starts=None, freq=5.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    starts = np.zeros(len(arrivals)) if starts is None else starts
    return aseis.Stream(
        [
            trace(
                wavelet(t, at, freq) + noise * rng.standard_normal(n),
                T0 + s,
                station=f"S{k:02d}",
            )
            for k, (at, s) in enumerate(zip(arrivals, starts, strict=True))
        ]
    )


@pytest.mark.parametrize("linkage", ["single", "complete", "average", "weighted"])
def test_similarity_recovers_known_shifts(linkage):
    rng = np.random.default_rng(3)
    arrivals = 5.0 + rng.uniform(-0.3, 0.3, 12)
    starts = rng.uniform(-0.05, 0.05, 12)
    st = shifted_stream(arrivals, starts=starts)
    out = wf.align_similarity(st, max_lag=0.8, linkage=linkage)
    times = np.array(
        [tr.stats.starttime - T0 + at for tr, at in zip(out, arrivals, strict=True)]
    )
    assert np.ptp(times) < 2e-3
    shifts = np.array([tr.stats.alignment.shift for tr in out])
    assert abs(shifts.mean()) < 1e-9  # the stream stays where it was
    assert np.mean(times) == pytest.approx(np.mean(arrivals + starts), abs=2e-3)
    assert {tr.stats.alignment.cluster for tr in out} == {0}
    assert all(tr.stats.alignment.stack_cc > 0.95 for tr in out)
    assert all(tr.stats.alignment.method == "similarity" for tr in out)
    entry = out[0].stats.processing[-1]
    assert (
        f"align_similarity(linkage='{linkage}'::max_lag=0.8::min_cc=0.5::shift="
        in entry
    )
    # The input is unchanged.
    assert [tr.stats.starttime for tr in st] == [T0 + s for s in starts]


def test_picks_then_similarity():
    """Picks off by up to 50 ms, refined by similarity to under 2 ms."""
    rng = np.random.default_rng(5)
    st, picks, truth = events_stream(n=6, seed=2)
    picks["time"] = picks["time"] + pd.to_timedelta(
        rng.uniform(-0.05, 0.05, len(picks)), "s"
    )
    z = st.select(channel="HHZ")
    by_picks = wf.align_picks(z, picks)
    refined = wf.align_similarity(by_picks, max_lag=0.3)
    arrival = [
        truth[tr.stats.alignment.event_id] for tr in by_picks
    ]  # the true arrival of each trace
    errors_picks, errors_refined = [], []
    for tr0, tr1, tr2, p in zip(z, by_picks, refined, arrival, strict=True):
        errors_picks.append((tr1.stats.starttime - tr0.stats.starttime) + (p - T0))
        errors_refined.append((tr2.stats.starttime - tr0.stats.starttime) + (p - T0))
    assert np.ptp(errors_picks) > 0.02
    assert np.ptp(errors_refined) < 2e-3


def test_min_cc_splits_clusters():
    rng = np.random.default_rng(1)
    t = np.arange(1000) / RATE
    data = [wavelet(t, 4.0 + 0.03 * k) for k in range(4)]
    data += [-wavelet(t, 5.0 - 0.04 * k, freq=11.0) for k in range(3)]
    data.insert(3, 0.3 * rng.standard_normal(t.size))
    st = aseis.Stream([trace(x, station=f"S{k}") for k, x in enumerate(data)])
    out = wf.align_similarity(st, max_lag=0.5, min_cc=0.8)
    clusters = [tr.stats.alignment.cluster for tr in out]
    assert clusters == [0, 0, 0, 1, 0, 2, 2, 2]
    noise = out[3].stats.alignment
    assert noise.shift == 0.0 and np.isnan(noise.stack_cc)
    assert out[3].stats.starttime == T0
    # Within each cluster the shifts average zero.
    for c in (0, 2):
        shifts = [
            tr.stats.alignment.shift for tr in out if tr.stats.alignment.cluster == c
        ]
        assert abs(np.mean(shifts)) < 1e-9


def test_stack_cc_is_the_correlation_with_the_other_traces():
    """Traces of different lengths: ``stack_cc`` equals the correlation
    with the mean of the other aligned traces (each demeaned, scaled to
    unit root mean square and at its nearest sample) where they overlap,
    computed here independently."""
    rng = np.random.default_rng(4)
    lengths = [900, 700, 1000, 800]
    arrivals = [4.0, 4.07, 3.95, 4.12]
    st = aseis.Stream()
    for k, (n, at) in enumerate(zip(lengths, arrivals, strict=True)):
        t = np.arange(n) / RATE
        x = wavelet(t, at) + 0.1 * rng.standard_normal(n)
        st += trace(x, station=f"S{k}")
    out = wf.align_similarity(st, max_lag=0.3)
    assert {tr.stats.alignment.cluster for tr in out} == {0}
    shifts = np.array([tr.stats.alignment.shift for tr in out])
    # Each at its nearest sample, as the stack is built.
    offsets = np.round((shifts - shifts.min()) * RATE).astype(int)
    grid = np.full((4, offsets.max() + max(lengths)), np.nan)
    for k, tr in enumerate(st):
        x = tr.data - tr.data.mean()
        grid[k, offsets[k] : offsets[k] + len(x)] = x / np.sqrt(np.mean(x**2))
    for k, tr in enumerate(out):
        others = np.delete(grid, k, axis=0)
        here = ~np.isnan(grid[k]) & (np.sum(~np.isnan(others), axis=0) > 0)
        stack = np.nanmean(others[:, here], axis=0)
        expected = np.corrcoef(grid[k, here], stack)[0, 1]
        assert tr.stats.alignment.stack_cc == pytest.approx(expected, abs=1e-9)
        assert 0.3 < expected < 0.99


def test_similarity_edge_cases():
    assert len(wf.align_similarity(aseis.Stream())) == 0
    one = wf.align_similarity(trace(np.arange(10.0)))
    assert one[0].stats.alignment.shift == 0.0 and one[0].stats.alignment.cluster == 0
    # Traces that never overlap within the search: not moved.
    st = aseis.Stream(
        [
            trace(
                np.random.default_rng(k).normal(size=100), T0 + 60 * k, station=f"S{k}"
            )
            for k in range(3)
        ]
    )
    out = wf.align_similarity(st)
    assert [tr.stats.alignment.cluster for tr in out] == [0, 1, 2]
    assert [tr.stats.starttime for tr in out] == [tr.stats.starttime for tr in st]


def test_similarity_errors_name_the_traces():
    st = shifted_stream([5.0, 5.1, 5.2])
    st[1].stats.sampling_rate = 50.0
    with pytest.raises(
        ValueError, match=r"XX.A?.*100.0 Hz, other rates in XX.S01..HHZ"
    ):
        wf.align_similarity(st)
    st = shifted_stream([5.0, 5.1, 5.2])
    st[2].data[5] = np.nan
    with pytest.raises(ValueError, match=r"non-finite samples in XX.S02..HHZ;"):
        wf.align_similarity(st)
    st = shifted_stream([5.0, 5.1])
    st[0].data = np.ma.masked_array(st[0].data, mask=st[0].data > 0.5)
    with pytest.raises(ValueError, match="masked"):
        wf.align_similarity(st)
    many = aseis.Stream(
        [trace(np.full(10, np.inf), station=f"Q{k:02d}") for k in range(23)]
    )
    with pytest.raises(ValueError, match=r"Q19\.\.HHZ and 3 more;"):
        wf.align_similarity(many)
    with pytest.raises(ValueError, match="linkage must be one of"):
        wf.align_similarity(st, linkage="ward")
    with pytest.raises(ValueError, match="min_cc"):
        wf.align_similarity(st, min_cc=-1.0)
    with pytest.raises(TypeError):
        wf.align_similarity(st, cc_req=0.5)


# ------------------------------------------------------- SciPy and ObsPy


def condensed_distance(out):
    return np.where(out["status"] == 0, 1.0 - out["cc"], 2.0)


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
    out = wf.align_similarity_arrays(
        data, RATE, max_lag=0.4, linkage=method, min_cc=0.4
    )
    ref = scipy_linkage(condensed_distance(out), method=method)
    np.testing.assert_array_equal(out["linkage"][:, [0, 1, 3]], ref[:, [0, 1, 3]])
    np.testing.assert_allclose(out["linkage"][:, 2], ref[:, 2], rtol=0, atol=1e-12)
    labels = fcluster(ref, 1 - 0.4, criterion="distance")
    same = labels[:, None] == labels[None, :]
    ours = out["cluster"][:, None] == out["cluster"][None, :]
    np.testing.assert_array_equal(ours, same)


@pytest.mark.parametrize("shift", [0.0137, -0.0421, 0.13])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_pair_lags_match_obspy(shift, noise):
    """A pair of equal traces starting together: ObsPy's
    ``correlate_template(normalize="full")`` of the middle of the first
    (``max_lag`` in from each end) with the second, refined by the same
    cosine, gives the lag and cc to 1e-9; ``correlate`` with
    ``xcorr_max`` the same whole-sample lag."""
    rng = np.random.default_rng(7)
    t = np.arange(800) / RATE
    a = wavelet(t, 4.0) + noise * rng.standard_normal(t.size)
    b = wavelet(t, 4.0 + shift) + noise * rng.standard_normal(t.size)
    max_lag = 0.3
    lags = round(max_lag * RATE)
    out = wf.align_similarity_arrays([a, b], RATE, max_lag=max_lag)
    cc = correlate_template(
        b, a[lags:-lags], mode="valid", normalize="full", demean=True
    )
    k = int(np.argmax(cc))
    ym, y0, yp = cc[k - 1 : k + 2]
    w = np.arccos((ym + yp) / (2 * y0))
    p = np.arctan2(ym - yp, 2 * y0 * np.sin(w))
    # The lag to add to b's start to align it with a.
    assert out["lag"][0] == pytest.approx(-(k - lags - p / w) / RATE, abs=1e-9)
    assert out["cc"][0] == pytest.approx(y0 / np.cos(p), abs=1e-9)
    full = correlate(a, b, lags, demean=True, normalize="naive")
    whole, _ = xcorr_max(full, abs_max=False)
    assert round(out["lag"][0] * RATE) == whole
