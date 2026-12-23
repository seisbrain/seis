"""seis.source.spectra: windows, spectra of synthetic Brune pulses and
the patch."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import Stream, Trace
from shared import restated
from source_helpers import (
    FC,
    T_STAR,
    assert_same_spectra,
    dataset,
    labels,
    s_pick,
    s_spectra,
)

import seis
from seis import source
from seis.core import tables as T
from seis.core import to_obspy
from seis.source import core
from seis.warnings import (
    EventSkippedWarning,
    MissingWaveformWarning,
    ResponseWarning,
    SpectrumSkippedWarning,
)


def brune_displacement(f, m0_over_c, fc, t_star):
    return m0_over_c / (1 + (f / fc) ** 2) * np.exp(-np.pi * f * t_star)


def test_layout():
    spec = s_spectra()
    assert spec.attrs["phase"] == "S" and spec.attrs["data_units"] == "m s"
    assert spec.dims == ("spectrum", "frequency")
    # Three components and one combined spectrum per station and event.
    assert len(spec.data) == 2 * 8 * 4
    combined = spec.select(combined=spec.get_array("combined"))
    assert labels(combined, "channel").tolist() == ["HHH"] * 2 * 8
    for name in ("noise", "weight"):
        assert spec.coords.dim_map[name] == spec.dims
        assert spec.get_array(name).shape == spec.shape
        # (a selection cuts them too)
        np.testing.assert_array_equal(
            combined.get_array(name), spec.get_array(name)[spec.get_array("combined")]
        )
    assert spec.get_coord("noise").units == "m s"
    assert spec.get_coord("frequency").units == "Hz"
    start, end, noise_start, noise_end = (
        spec.get_array(name)
        for name in ("signal_start", "signal_end", "noise_start", "noise_end")
    )
    assert (end - start == np.timedelta64(5, "s")).all()
    assert (noise_end - noise_start == np.timedelta64(5, "s")).all()
    assert (noise_end <= start).all()
    f = spec.get_array("frequency")
    np.testing.assert_allclose(np.diff(np.log10(f)), 0.04, rtol=1e-9)
    assert f[0] == pytest.approx(0.5) and f[-1] <= 30.0


def test_combined_spectrum_shape_follows_brune():
    """The combined S spectrum is a Brune spectrum (up to the 1/r scale):
    its ratio to the true shape is flat within a few percent."""
    spec = s_spectra()
    d = dataset()
    events = list(d.truth.event_id)
    f, snr, weights = (spec.get_array(k) for k in ("frequency", "snr", "weight"))
    for k in np.flatnonzero(spec.get_array("combined")):
        e = events.index(labels(spec, "event_id")[k])
        shape = brune_displacement(f, 1.0, FC[e], T_STAR)
        ratio = spec.data[k] / shape
        band = (f >= 1.0) & (f <= 15.0)
        assert np.ptp(np.log10(ratio[band])) < 0.05
        assert snr[k] > 10
        weight = weights[k]
        assert np.nanmax(weight) == 1.0 and np.nanmin(weight) > 0


def test_p_windows_end_at_the_s_pick():
    d = dataset()
    spec = source.spectra(d.catalog, d.stream, phase="P")
    assert spec.attrs["phase"] == "P"
    s = source.spectra(d.catalog, d.stream)
    # Same stations; P windows end at most at the S pick.
    assert len(spec.data) == len(s.data)
    assert (spec.get_array("signal_end") <= s.get_array("pick_time")).all()


def test_windows():
    ns = 1_000_000_000
    # S with P: the pre-time is at most half the S-P time.
    assert core._windows("S", 10 * ns, 11 * ns, 0, 5.0, 1.0, 6.0) == (
        int(10.5 * ns),
        int(15.5 * ns),
        4 * ns,
        9 * ns,
    )
    # S without P: the noise ends at the origin.
    assert core._windows("S", None, 11 * ns, 2 * ns, 5.0, 1.0, 6.0) == (
        10 * ns,
        15 * ns,
        -3 * ns,
        2 * ns,
    )
    # P without S lasts the window length; P with S ends at the S pick.
    assert core._windows("P", 10 * ns, None, 0, 5.0, 1.0, 6.0)[:2] == (9 * ns, 14 * ns)
    assert core._windows("P", 10 * ns, 12 * ns, 0, 5.0, 1.0, 6.0)[:2] == (
        9 * ns,
        12 * ns,
    )
    # S close after P: the P window still reaches the S pick (SourceSpec's
    # would end at 9.75 s, before P).
    assert core._windows("P", 10 * ns, int(10.5 * ns), 0, 5.0, 1.0, 6.0)[:2] == (
        9 * ns,
        int(10.5 * ns),
    )
    # No pick of the phase: no window.
    assert core._windows("S", 10 * ns, None, 0, 5.0, 1.0, 6.0) is None
    assert core._windows("P", None, 10 * ns, 0, 5.0, 1.0, 6.0) is None


def test_missing_and_short_traces_warn():
    d = dataset()
    st = Stream(
        [
            # S001 ends before the S pick, and S002 in the S window
            tr.slice(endtime=tr.stats.starttime + 20)
            if tr.stats.station == "S001"
            else tr.slice(endtime=s_pick(d.catalog, tr) + 2)
            if tr.stats.station == "S002"
            else tr
            for tr in d.stream
            if tr.stats.station != "S000"
        ]
    )
    with (
        pytest.warns(MissingWaveformWarning, match=r"S000, XX\.S001\.\.HHZ") as missing,
        pytest.warns(SpectrumSkippedWarning, match="S002") as skipped,
    ):
        spec = source.spectra(d.catalog, st)
    assert not {"S000", "S001", "S002"} & set(labels(spec, "station"))
    texts = [str(w.message) for w in (*missing, *skipped)]
    assert not any("S002" in t and "record" in t for t in texts)
    assert not any("S001" in t and "window" in t for t in texts)


def test_gappy_traces_are_split_and_the_covering_segment_used():
    d = dataset()
    tr = d.stream.select(station="S002", channel="HHN")[0].copy()
    early = tr.slice(tr.stats.starttime, tr.stats.starttime + 10)
    st = Stream([early, *d.stream.select(station="S002")])
    events = T.to_tables(d.catalog).events.event_id.iloc[:1]
    cat = to_obspy(d.catalog)
    cat.events = [e for e in cat.events if str(e.resource_id) in set(events)]
    with pytest.warns(MissingWaveformWarning):
        spec = source.spectra(cat, st)
    # One spectrum per channel and the combined one: the early segment is
    # not used.
    assert len(spec.data) == 4
    masked = d.stream.select(station="S002").copy().merge()
    masked += masked.select(channel="HHN")[0].copy()
    with pytest.warns(MissingWaveformWarning):
        assert len(source.spectra(cat, masked.merge(method=1)).data) == 4


def test_a_record_with_missing_samples_hides_no_other():
    """Of two that hold the windows, whatever their order."""
    d = dataset()
    clean = d.stream
    holes = clean.copy()
    for tr in holes:
        tr.data[: len(tr) // 2] = np.nan
    want = source.spectra(d.catalog, clean)
    for given in (holes + clean, clean + holes):
        out = source.spectra(d.catalog, given)
        np.testing.assert_array_equal(out.data, want.data)


def test_samples_missing_between_the_windows():
    """They matter to nothing; a record of the signal alone has no spectrum."""
    d = dataset()
    tr = d.stream.select(station="S003", channel="HHZ")[0].copy()
    s = s_pick(d.catalog, tr)
    short = tr.slice(s - 0.2, s + 5).copy()
    want = s_spectra()
    want = want.select(spectrum=labels(want, "channel") == "HHZ")
    want = want.select(spectrum=labels(want, "station") == "S003")
    start, end = (labels(want, k)[0] for k in ("noise_end", "signal_start"))
    times = tr.times("timestamp") * 1e9
    gap = (times > start.astype("int64") + 2e7) & (times < end.astype("int64") - 2e7)
    assert gap.any()
    tr.data[gap] = np.nan
    for given in ([tr, short], [short, tr]):
        with pytest.warns(MissingWaveformWarning):
            out = source.spectra(d.catalog, Stream(given))
        assert labels(out, "channel").tolist() == ["HHZ", "HHH"]
        np.testing.assert_array_equal(out.data[0], want.data[0])


def test_the_rate_of_all_components():
    """Of a component at two rates, that of the others, as only one is combined;
    without the others the highest."""
    d = dataset()
    slow = d.stream.select(station="S003")
    fast = slow.select(channel="HHZ").copy()
    for tr in fast:
        tr.data, tr.stats.sampling_rate = np.repeat(tr.data, 2), 200.0
    with pytest.warns(MissingWaveformWarning):
        want = source.spectra(d.catalog, slow)
        alone = source.spectra(d.catalog, fast)
        for given in (slow + fast, fast + slow):
            out = source.spectra(d.catalog, given)
            np.testing.assert_array_equal(out.data, want.data)
        vertical = slow.select(channel="HHZ")
        for given in (vertical + fast, fast + vertical):
            out = source.spectra(d.catalog, given)
            np.testing.assert_array_equal(out.data, alone.data)
    assert set(labels(want, "channel")) == {"HHZ", "HHN", "HHE", "HHH"}


def test_single_trace_input():
    d = dataset()
    tr = d.stream.select(station="S003", channel="HHE")[0]
    with pytest.warns(MissingWaveformWarning, match=r"S000, .*XX\.S003\.\.HHE \(") as w:
        spec = source.spectra(d.catalog, tr)
    assert {x.category for x in w} == {MissingWaveformWarning}
    assert set(labels(spec, "channel")) == {"HHE", "HHH"}


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(phase="Q"), "phase"),
        (dict(window_length=0.0), "window_length"),
        (dict(signal_pre_time=-1.0), "signal_pre_time"),
        (dict(noise_pre_time=np.nan), "noise_pre_time"),
        (dict(freqmin=10.0, freqmax=5.0), "freq"),
        (dict(motion="jerk"), "motion"),
    ],
)
def test_bad_parameters_raise_before_reading(kw, match):
    with pytest.raises(ValueError, match=match):
        source.spectra(None, None, **kw)


def test_unknown_keyword():
    with pytest.raises(TypeError, match="win_length"):
        source.spectra(None, None, win_length=5.0)


def test_events_without_origin_are_skipped():
    d = dataset()
    tables = T.to_tables(d.catalog)
    tables = tables.replace(origins=tables.origins.iloc[1:])
    with pytest.warns(EventSkippedWarning):
        spec = source.spectra(tables, d.stream)
    assert len(set(labels(spec, "event_id"))) == 1


def test_stations_without_a_pick_of_the_phase_have_no_spectrum():
    d = dataset()
    tables = T.to_tables(d.catalog)
    picks = tables.picks[tables.picks.phase_hint == "P"]
    ids = ", ".join(tables.events.event_id)
    tables = tables.replace(picks=picks)
    match = rf"^2 event.* without an S pick \(phase='P' takes P .*: {ids}$"
    with pytest.warns(EventSkippedWarning, match=match) as got:
        spec = source.spectra(tables, d.stream)
    assert len(got) == 1
    assert spec.shape[0] == 0 and spec.shape[1] > 0
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec)
    assert fits.empty and {"station", "mw"} <= set(fits)


def test_stations_without_an_s_pick_are_routine():
    """No warning where other stations of the event have one."""
    d = dataset()
    tables = T.to_tables(d.catalog)
    p, s = (tables.picks[tables.picks.phase_hint == hint] for hint in "PS")
    kept = s[s.station != s.station.iloc[0]]
    tables = tables.replace(picks=pd.concat([p, kept]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = source.spectra(tables, d.stream)
        source.spectra(tables, d.stream, phase="P")
    assert set(labels(spec, "station")) == set(kept.station)


def test_a_band_beyond_the_pre_filt_warns():
    """A fit takes the taper of the response removal for the source."""
    d = dataset()

    def spectra(corners, **band):
        records = [p.update_attrs(pre_filt=corners) for p in d.waveforms]
        return source.spectra(d.catalog, seis.Spool(records), **band)

    with pytest.warns(ResponseWarning, match=r"0.5 to 30 Hz.*\(0.3 to 16 Hz\)") as got:
        spectra((0.15, 0.3, 16.0, 19.0))
    assert len(got) == 1
    with pytest.warns(ResponseWarning, match=r"\(1 to 40 Hz\)"):
        spectra((0.5, 1.0, 40.0, 45.0))
    nyquist = 1 / (2 * d.waveforms[0].get_coord("time").step / np.timedelta64(1, "s"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spectra((0.15, 0.3, 16.0, 19.0), freqmax=16)
        spectra((0.15, 0.3, 40.0, 45.0))
        spectra((0.15, 0.3, nyquist, 2 * nyquist), freqmax=0.9 * nyquist)


def _clipped(
    stream, station: str, fraction: float = 0.02, channels: str = "ZNE"
) -> Stream:
    """``stream`` with the traces of ``station`` (of the ``channels``
    components) clipped at ``fraction`` of their peak, as a saturated
    digitizer does."""
    out = []
    for tr in stream:
        if tr.stats.station == station and tr.stats.channel[-1] in channels:
            limit = fraction * np.abs(tr.data).max()
            tr = Trace(np.clip(tr.data, -limit, limit), tr.stats)
        out.append(tr)
    return Stream(out)


def test_clipped_traces():
    """Flat-topped records are found by the samples at their extreme
    (Green River B3: 12-bit telemetry at its full scale for hundreds of
    samples)."""
    d = dataset()
    table = source.clipped_traces(_clipped(d.stream, "S001"))
    assert list(table.columns) == [
        "network",
        "station",
        "location",
        "channel",
        "starttime",
        "patch",
        "flat_samples",
        "clipped",
    ]
    assert set(table.loc[table.clipped, "station"]) == {"S001"}
    assert (table.loc[~table.clipped, "flat_samples"] <= 2).all()
    assert not source.clipped_traces(
        _clipped(d.stream, "S001"), clip_samples=0
    ).clipped.any()
    # a dead (constant) record and one without finite samples are not clipped
    dead = Trace(np.zeros(100), d.stream[0].stats)
    nan = Trace(np.full(100, np.nan), d.stream[0].stats)
    table = source.clipped_traces(Stream([dead, nan]))
    assert table.flat_samples.tolist() == [0, 0] and not table.clipped.any()
    # one row per stretch, in order: a gappy trace is split at its gaps
    gappy = _clipped(d.stream, "S001")[3]
    mask = np.zeros(len(gappy.data), dtype=bool)
    mask[5:9] = True
    gappy = Trace(np.ma.masked_array(gappy.data, mask=mask), gappy.stats)
    table = source.clipped_traces(Stream([gappy, d.stream[0]]))
    assert table.station.tolist() == ["S001", "S001", d.stream[0].stats.station]
    assert table.clipped.tolist() == [False, True, False]
    later = (table.starttime[1] - table.starttime[0]).total_seconds()
    assert later == pytest.approx(9 * gappy.stats.delta)
    with pytest.raises(ValueError, match="clip_samples"):
        source.clipped_traces(d.stream, clip_samples=-3)


def _counts(x, rate=100.0) -> Trace:
    return Trace(np.round(x).astype(np.int32), header=dict(sampling_rate=rate))


def test_full_scale_finds_what_the_extremes_cannot():
    """Clips with noise on top, and channels stuck near full scale."""
    rng = np.random.default_rng(0)
    t = np.arange(6000) / 100.0
    wave = 4000 * np.sin(2 * np.pi * t) * np.exp(-(((t - 30) / 10) ** 2))
    noise = rng.normal(0, 5, t.size)
    records = [np.clip(wave, -1000, 1000) + noise, -1000 + noise, np.full(6000, 1e3)]
    records.append(0.2 * wave + noise)  # not clipped
    stream = Stream([_counts(x) for x in records])
    assert not source.clipped_traces(stream).clipped.any()
    table = source.clipped_traces(stream, full_scale=980)
    assert table.clipped.tolist() == [True, True, True, False]
    at = [np.round(x) for x in records]
    want = [max((x >= 980).sum(), (x <= -980).sum()) for x in at[:3]]
    assert table.flat_samples.tolist() == [*want, 1]
    # one that is not reached changes nothing
    clip = Stream([_counts(np.clip(wave, -1000, 1000))])
    pd.testing.assert_frame_equal(
        source.clipped_traces(clip, full_scale=2000), source.clipped_traces(clip)
    )


@pytest.mark.parametrize("full_scale", [0, -1.0, np.nan, np.inf])
def test_full_scale_must_be_positive(full_scale):
    with pytest.raises(ValueError, match="full_scale: must be"):
        source.clipped_traces(None, full_scale=full_scale)


def test_the_extremes_are_those_of_the_channel():
    """Quiet noise of a few counts is at its own extremes for many samples, but
    not at those of its channel, before a gap or in another record."""
    t = np.arange(6000) / 100.0
    event = 5e4 * np.sin(2 * np.pi * 3 * (t - 30)) * np.exp(-(t - 30) / 5) * (t >= 30)
    x = np.round(event + np.random.default_rng(2).normal(0, 0.7, 6000))
    header = dict(network="XX", station="A", channel="HHZ", sampling_rate=100.0)
    gap = (t >= 28) & (t < 29)
    quiet, loud = Stream([Trace(np.ma.masked_array(x, mask=gap), header)]).split()

    def clipped(*traces):
        return source.clipped_traces(Stream(traces)).clipped.tolist()

    assert clipped(quiet, loud) == [False, False]
    # alone, without codes, or of another channel, it is judged by itself
    assert clipped(quiet) == [True]
    assert clipped(quiet, restated(loud, channel="HHN")) == [True, False]
    blank = [restated(tr, network="", station="", channel="") for tr in (quiet, loud)]
    assert clipped(*blank) == [True, False]


def test_picks_without_a_phase_hint_take_their_arrival_phase():
    """A pick without a phase hint is windowed as the phase of the arrival
    that uses it (Green River case study: UUSS picks carry none)."""
    from obspy.core.event import Arrival

    d = dataset()
    bare = to_obspy(d.catalog)
    for event in bare:
        event.preferred_origin().arrivals = [
            Arrival(pick_id=p.resource_id, phase=p.phase_hint) for p in event.picks
        ]
        for p in event.picks:
            p.phase_hint = ""
    ours = source.spectra(bare, d.stream)
    assert ours.get_array("combined").any()
    assert_same_spectra(ours, source.spectra(d.catalog, d.stream))
