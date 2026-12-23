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
from seis.core import _lanes, to_obspy
from seis.core import tables as T
from seis.source import core
from seis.warnings import (
    ClippedWarning,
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
        (dict(clip_samples=-1), "clip_samples"),
        (dict(clip_samples=2.5), "clip_samples"),
        (dict(clip_samples=True), "clip_samples"),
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


def test_noisy_plateaus_are_flat_tops():
    """
    Issue #34: a saturated record with noise on its plateau (telemetry,
    a broadband overload) has one sample at its extreme, but plateaus
    near it that are a constant plus noise: it is clipped. Before, only
    the samples at the extreme counted, and it passed.
    """
    rng = np.random.default_rng(0)
    t = np.arange(6000) / 100.0
    envelope = np.exp(-(((t - 30) / 10) ** 2))
    hard = np.clip(4000 * np.sin(2 * np.pi * t) * envelope, -1000, 1000)
    t5 = np.arange(501) / 100.0
    records = {
        "hard": hard,
        "noisy": hard + rng.normal(0, 5, t.size),
        "noisier": hard + rng.normal(0, 8, t.size),
        # a milder clip, on a DC offset
        "mild": np.clip(1300 * np.sin(2 * np.pi * t) * envelope, -1000, 1000)
        + rng.normal(0, 3, t.size)
        + 2e5,
        # La Habra's CI.BRE..HHZ: only its minimum saturates, wobbling
        "one-sided": np.maximum(
            1.2e7 * np.sin(2 * np.pi * 0.8 * t) * envelope,
            -1.02e7 + rng.normal(0, 3e4, t.size),
        ),
        # samples exactly at full scale count however mild the clip
        "exact": np.minimum(1020 * np.sin(2 * np.pi * 0.2 * t5), 1000),
        # a hard clip sampled a few times a half cycle
        "hard 20 Hz": np.clip(4000 * np.sin(2 * np.pi * 20 * t) * envelope, -1e3, 1e3),
    }
    table = source.clipped_traces(Stream([_counts(x) for x in records.values()]))
    assert table.clipped.all(), table.flat_samples.tolist()
    assert table.flat_samples.iloc[1] > 400  # was 1
    # spectra() tests the signal windows the same way
    assert core._flat_samples(np.round(records["noisy"])[2500:3500]) > 10


def test_steps_are_not_flat_tops():
    """A record that steps from one quiet level to another (a mass
    recentring) sits near its extremes for half its length each, but
    neither level is a plateau within a half cycle: the record's ends
    bound them, gap or none."""
    rng = np.random.default_rng(4)
    for noise in (0.5, 1.0, 2.0):
        x = np.r_[np.zeros(3000), np.full(3000, 500.0)] + rng.normal(0, noise, 6000)
        assert core._flat_samples(x) < 10
        x[2990:3010] = np.nan
        assert core._flat_samples(x) < 10


def test_flat_topped_smooth_waves_can_read_as_clipped():
    """A known false positive the `clipped_traces()` docstring states: a
    noisy smooth wave whose top stays within 2 % of its peak for 40 % of
    its half cycle, here ``tanh(3 sin(2 pi f t))`` at 2 Hz sampled at
    100 Hz with 0.3 % noise, has noisy plateaus near its extremes."""
    rng = np.random.default_rng(0)
    t = np.arange(2000) / 100.0
    x = np.tanh(3.0 * np.sin(2.0 * np.pi * 2.0 * t + 0.3))
    assert core._flat_samples(x + rng.normal(0, 0.003, t.size)) >= 10


def test_smooth_peaks_are_not_flat_tops():
    """
    A smooth peak's spread near its top is its curve, not noise: unclipped
    records are not flagged, slow or fast, with noise or none, on a DC
    offset or not, nor peaks flattened by a third harmonic, with noise
    too and at a few hertz, a step, microseisms, or a quiet baseline
    below a one-sided pulse.
    """
    rng = np.random.default_rng(1)
    t = np.arange(6000) / 100.0
    envelope = np.exp(-(((t - 30) / 10) ** 2))
    records = [
        4000 * np.sin(2 * np.pi * f * t + 0.3) * envelope
        + rng.normal(0, noise, t.size)
        + offset
        for f in (0.05, 0.2, 1.0, 5.0, 20.0)
        for noise in (5.0, 50.0, 200.0)
        for offset in (0.0, 1e5)
    ]
    for c in (0.08, 0.1, 1 / 9, 0.12, 0.14, 1 / 6, 0.2, 0.25):
        for phase in (0.0, 0.5, 1.0):
            a = 2 * np.pi * t + phase
            records.append(4000 * (np.sin(a) + c * np.sin(3 * a)) * envelope)
    # the flattest of them with noise: plateaus a quarter of a half cycle
    # long, whose gentle shoulders tell them from clips
    for f in (1.0, 3.0, 4.0):  # (at 4 Hz, a plateau of 5 samples looks steep)
        a = 2 * np.pi * f * t + 0.3
        records += [
            4000 * (np.sin(a) + np.sin(3 * a) / 9) * envelope
            + rng.normal(0, 20, t.size)
            for _ in range(10)
        ]
    pulse = rng.normal(0, 10, t.size)
    pulse[2900:3000] += 3000 * np.exp(-np.linspace(0, 5, 100))
    records += [
        np.r_[np.zeros(3000), np.full(3000, 500.0)] + rng.normal(0, 2, t.size),
        3000 * np.sin(2 * np.pi * 0.15 * t)
        + 2000 * np.sin(2 * np.pi * 3 * t) * envelope
        + rng.normal(0, 20, t.size),
        pulse,
    ]
    table = source.clipped_traces(Stream([_counts(x) for x in records]))
    assert not table.clipped.any(), table.flat_samples.tolist()
    # signal windows that start or end at a peak
    x = np.round(4000 * np.cos(2 * np.pi * 0.5 * t) * envelope)
    k = int(np.argmax(x))
    assert core._flat_samples(x[k : k + 400]) < 10
    assert core._flat_samples(x[k - 400 : k + 1]) < 10


def _quiet_with_troughs(rng, n: int, rate: float) -> np.ndarray:
    """A quiet record (counts) with, every 2 s, a broad noisy trough near
    -8 and a smooth pulse to 470 (Green River's UU.BSUT.01.HHZ)."""
    t = np.arange(n) / rate
    phase = t % 2.0
    x = (
        30.0
        + rng.normal(0, 1.0, n)
        + 440.0 * np.exp(-0.5 * ((phase - 1.5) / 0.06) ** 2)
    )
    trough = (phase >= 0.5) & (phase < 0.7)
    x[trough] = -8.0 + rng.normal(0, 1.5, trough.sum())
    return x


def test_quiet_window_troughs_are_not_flat_tops():
    """A broad noisy trough in a quiet window of a loud record (Green
    River's UU.BSUT.01.HHZ: 20 samples near -8 counts in a window of -12 to
    470, on a trace that peaks at 7714) is a plateau at the window's
    extreme, not at the record's, where a digitizer saturates: `spectra()`
    finds a window's plateaus only among the samples within 2 % of the
    range of the channel's whole record (all its traces, split at gaps or
    not) of its extreme. Samples at the window's extreme count as before.
    Before, the window was clipped."""
    rng = np.random.default_rng(3)
    t = np.arange(501)
    window = 30.0 + rng.normal(0, 1.0, 501)
    window += 440.0 * np.exp(-0.5 * ((t - 400) / 6.0) ** 2)
    window[200:220] = -8.0 + rng.normal(0, 1.5, 20)
    for sign in (1.0, -1.0):
        w = sign * window
        loud = (7714.0, -7000.0) if sign > 0 else (7000.0, -7714.0)
        quiet = (w.max(), w.min())
        assert core._flat_samples(w) == 20
        assert core._flat_samples(w, extremes=loud) == 1
        # at the record's extreme, it counts
        at = (7714.0, w.min()) if sign > 0 else (w.max(), -7714.0)
        assert core._flat_samples(w, extremes=at) == 20
        assert core._flat_samples(w, extremes=quiet) == 20
        # samples exactly at the window's extreme count whatever the record
        exact = w.copy()
        exact[100:110] = sign * 500.0
        assert core._flat_samples(exact, extremes=loud) == 10
    # only the samples within 2 % of the record's range make a plateau: a
    # plateau of 10 at 990 is found next to 14 at 975 to 979 that the
    # window's band joins to it
    joined = np.full(501, 500.0)
    joined[0] = 0.0
    joined[200:224] = [990.0, 992.0] * 5 + [975.0, 979.0] * 7
    assert core._flat_samples(joined) == 24
    assert core._flat_samples(joined, extremes=(1000.0, 0.0)) == 10
    assert core._flat_samples(joined, extremes=(1000.0, -1000.0)) == 24
    assert core._flat_samples(np.array([]), extremes=(1.0, 0.0)) == 0
    assert core._flat_samples(np.full(9, np.nan), extremes=(1.0, 0.0)) == 0
    # a window of one value is dead, not clipped
    assert core._flat_samples(np.full(50, 1.0), extremes=(1.0, 0.0)) == 0

    # through spectra(): S001's Z record of the first event is quiet with
    # troughs, and loud after a gap (masked, or a NaN), out of every window
    d = dataset()
    first = next(tr for tr in d.stream if tr.id == "XX.S001..HHZ")
    rate, n = first.stats.sampling_rate, first.stats.npts
    quiet = _quiet_with_troughs(rng, n, rate)
    tail = 7700.0 * np.sin(2.0 * np.pi * 2.0 * np.arange(500) / rate)
    gap = np.r_[quiet, 0.0, tail]
    masked = np.ma.masked_array(gap, mask=np.arange(len(gap)) == n)

    def spectra_with(data):
        traces = [
            Trace(data, header=dict(first.stats, npts=len(data))) if tr is first else tr
            for tr in d.stream
        ]
        return source.spectra(d.catalog, Stream(traces))

    every = len(s_spectra().data)
    for data in (masked, np.where(np.arange(len(gap)) == n, np.nan, gap)):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ClippedWarning)
            assert len(spectra_with(data).data) == every
    # without the loud part, the troughs are at the record's extreme: the
    # instrument's spectra of that event are left out
    with pytest.warns(ClippedWarning, match="event/0:XX.S001..HHZ"):
        assert len(spectra_with(quiet).data) < every
    # a channel without a finite sample has no extremes, and no window
    dead = np.full(n, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ClippedWarning)
        spectra_with(dead)


def test_gaps_end_plateaus():
    """A run never crosses a gap (NaN): a noisy plateau split by one is
    judged in pieces, where its samples closed up (the gap compressed
    away) would be one plateau again."""
    plateau = np.tile([1000.0, 998, 999, 1001, 1000], 2)
    x = np.r_[np.arange(30.0), plateau, np.arange(29.0, -1.0, -1.0)]
    assert core._flat_samples(x) == 10
    gap = np.arange(x.size) == 35
    assert core._flat_samples(np.where(gap, np.nan, x)) == 2  # the two 1001s
    assert core._flat_samples(x[~gap]) == 9
    trace = Trace(np.ma.masked_array(x, mask=gap), header=dict(sampling_rate=100.0))
    table = source.clipped_traces(trace, clip_samples=3)
    assert table.flat_samples.tolist() == [1, 1]  # a 1001 on each side
    # the plateaus of a clipped record with a gap now and then still count
    rng = np.random.default_rng(2)
    hard = np.clip(4000 * np.sin(2 * np.pi * np.arange(600) / 100.0), -1000, 1000)
    noisy = np.round(hard + rng.normal(0, 5, hard.size))
    gappy = np.where(np.arange(600) % 50 == 0, np.nan, noisy)
    assert core._flat_samples(gappy) > 10


def _gap(x, start: int, stop: int) -> Trace:
    mask = np.zeros(len(x), dtype=bool)
    mask[start:stop] = True
    header = dict(network="XX", station="A", channel="HHZ", sampling_rate=100.0)
    return Trace(np.ma.masked_array(x, mask=mask), header=header)


def _clips(stream) -> list[tuple[int, bool]]:
    """The flat samples and the verdict of each record, the same from ObsPy's
    traces and from patches; `wood_anderson()` leaves out the clipped."""
    table = source.clipped_traces(stream)
    spool = seis.spool(Stream(stream).split())
    of_spool = source.clipped_traces(spool)
    assert of_spool.patch.tolist() == list(range(len(spool)))
    pd.testing.assert_frame_equal(of_spool.assign(patch=table.patch), table)
    kept = table.starttime[~table.clipped].astype("int64").tolist()
    for given in (stream, spool):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wa = source.wood_anderson(given)
        assert _lanes.lanes(wa).start.tolist() == kept
        assert [w.category for w in caught] == [ClippedWarning] * int(
            table.clipped.any()
        )
    return list(zip(table.flat_samples, table.clipped, strict=True))


def test_full_scale_belongs_to_the_channel():
    """A stretch is judged at the extremes of all the records of its
    channel."""
    t = np.arange(6000) / 100.0
    event = 5e4 * np.sin(2 * np.pi * 3 * (t - 30)) * np.exp(-(t - 30) / 5) * (t >= 30)
    for sd in (0.4, 0.7, 1.0):
        # quiet noise before a gap sits at its own extreme for many samples
        noise = np.random.default_rng(2).normal(0, sd, 6000)
        gappy = _gap(np.round(event + noise), 2800, 2900)
        quiet, loud = Stream([gappy]).split()
        assert core._flat_samples(quiet.data) >= 10
        assert not any(clipped for _, clipped in _clips([gappy]))
        # alone, without codes, or of another channel, it is judged by itself
        assert _clips([quiet])[0][1]
        other = restated(loud, channel="HHN")
        assert [clipped for _, clipped in _clips([quiet, other])] == [True, False]
        blank = [
            restated(tr, network="", station="", channel="") for tr in (quiet, loud)
        ]
        assert [clipped for _, clipped in _clips(blank)] == [True, False]


def test_a_gap_divides_a_flat_top():
    """The samples at full scale on both sides of a gap count in both
    records."""
    t = np.arange(6000) / 100.0
    x = np.round(5e4 * np.sin(2 * np.pi * 0.5 * t) * np.exp(-(((t - 30) / 8) ** 2)))
    x += np.random.default_rng(3).integers(-3, 4, 6000)
    for sign in (1, -1):
        y = sign * x
        y[3040:3067] = sign * 8388607.0
        gappy = _gap(y, 3047, 3060)  # seven samples on each side
        assert _clips([gappy]) == [(14, True), (14, True)]
        # in any order, and of three records the two beside the gap
        first, last = Stream([gappy]).split()
        before = Trace(x[:500], dict(network="XX", station="A", channel="HHZ"))
        before = restated(before, starttime=first.stats.starttime - 1000)
        found = _clips([last, before, first])
        assert found[::2] == [(14, True), (14, True)] and not found[1][1]
        # an overlap is no gap
        assert _clips([first, first.copy()]) == [(7, False), (7, False)]
        # a record at full scale throughout is clipped, a dead one is not
        mask = np.ones(len(y), dtype=bool)
        for span in (slice(0, 3000), slice(3045, 3056), slice(3100, 6000)):
            mask[span] = False
        held = Trace(np.ma.masked_array(y, mask=mask), gappy.stats)
        dead = restated(Trace(np.zeros(50), gappy.stats), station="B")
        assert _clips([held, dead])[1::2] == [(11, True), (0, False)]
        assert not _clips([held])[0][1] and not _clips([held])[2][1]


def test_records_stuck_at_full_scale():
    """Issue #91: a record at the rail of a 24-bit digitizer for its whole
    length, with noise on it, has no flat top above its median. An offset
    elsewhere is harmless, however large."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 6000)
    rail = 2.0**23
    for x in (
        8.2e6 + 4e4 * noise,  # as CI.TOW2 HHZ in November 2025
        rail + 3e3 * noise,
        np.full(6000, rail - 1),
        np.where(np.arange(6000) < 2500, 1e5 * noise, rail - 1),
    ):
        for sign in (1, -1):
            ((flat, clipped),) = _clips([_counts(sign * x)])
            assert clipped and flat == (np.abs(np.round(x)) >= 0.95 * rail).sum()
    wave = 1e5 * np.sin(np.arange(6000) / 50.0)
    for x in (
        noise * 1e3,
        3.5e6 + 4e4 * noise,  # the same channel, recording
        7.5e6 + 4e4 * noise,
        9.5e6 + 4e4 * noise,
        np.full(6000, 3.5e6),
        3.5e6 + wave + noise,
    ):
        for sign in (1, -1):
            assert not _clips([_counts(sign * x)])[0][1]
    # not in counts, or of a digitizer that goes beyond 24 bits
    scaled = Trace(8.2e6 + 4e4 * noise, header=dict(sampling_rate=100.0))
    assert not _clips([scaled])[0][1]
    quiet, loud = _counts(8.2e6 + 100 * noise), _counts(8.2e6 + 20 * wave)
    quiet = restated(quiet, station="A", channel="HHZ")
    later = loud.stats.starttime + 1000
    loud = restated(loud, station="A", channel="HHZ", starttime=later)
    assert not any(clipped for _, clipped in _clips([quiet, loud]))
    # a gap divides a constant one, and a stretch without samples has none
    assert _clips([_gap(np.full(20, rail - 1), 7, 13)]) == [(14, True), (14, True)]
    for sign in (1, -1):  # infinite samples count on neither side
        x = np.full(50, sign * (rail - 1))
        x[:3], x[3:5] = np.inf, -np.inf
        assert _clips([Trace(x)]) == [(45, True)]
    empty = Trace(np.full(50, np.nan), dict(station="A", channel="HHZ"))
    assert _clips([_counts(np.full(50, rail)), empty])[1] == (0, False)


@pytest.mark.parametrize("stuck", [True, False])
def test_spectra_leave_out_an_instrument_stuck_at_full_scale(stuck):
    """A signal window counts as its record does: one of a record stuck at
    full scale is left out, one at the crest of a long wave that comes near
    full scale is not."""
    d = dataset()
    records = d.stream.copy()
    of = [tr for tr in records if tr.stats.station == "S001"]
    ends = {}
    for tr in of:
        ends.setdefault(tr.stats.channel, []).append(tr)
    rng = np.random.default_rng(1)
    for tr in ends[min(ends)]:
        n = len(tr)
        after = (np.arange(n) - np.abs(tr.data).argmax()) / tr.stats.sampling_rate
        crest = np.cos(2 * np.pi * after / 100.0)
        level = 8.2e6 if stuck else 8.2e6 * crest
        tr.data = np.round(level + rng.normal(0, 1e3, n))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = source.spectra(d.catalog, records)
    assert [w.category for w in caught].count(ClippedWarning) == stuck
    assert ("S001" in labels(spec, "station")) is not stuck


def test_half_cycle_searches_are_bounded(monkeypatch):
    """Each run's half-cycle search stops once the half cycle is too long
    for the run to count, so the work is linear in the record, also for
    many short runs on one long excursion (searched to its end, each run
    would make it quadratic)."""
    assert core._next(np.zeros(10**6, dtype=bool), 0, 1, 10) == 11
    assert core._next(np.zeros(10**6, dtype=bool), 10**6 - 1, -1, 10) == 10**6 - 12
    assert core._next(np.zeros(5, dtype=bool), 1, 1, 100) == 5
    assert core._next(np.zeros(5, dtype=bool), 3, -1, 100) == -1
    assert core._next(np.r_[False, False, True], 0, 1, 100) == 2
    rng = np.random.default_rng(3)
    runs = np.tile(np.r_[np.full(9, 1000.0), 900.0], 5000)
    x = np.r_[rng.normal(0, 2, runs.size), runs + rng.normal(0, 1, runs.size)]
    rooms = []
    search = core._next

    def spy(stop, start, step, room):
        rooms.append(room)
        return search(stop, start, step, room)

    monkeypatch.setattr(core, "_next", spy)
    assert core._flat_samples(x) < 10  # each run a sliver of its half cycle
    # two searches a run, each of at most three times its length
    assert len(rooms) > 5000 and sum(rooms) <= 12 * x.size


def test_spectra_leave_out_clipped_instruments():
    d = dataset()
    st = _clipped(d.stream, "S001")
    with pytest.warns(ClippedWarning, match="S001") as caught:
        spec = source.spectra(d.catalog, st)
    assert "S001" not in caught[0].message.args[0].replace("XX.S001", "")
    assert str(caught[0].message).startswith(
        "4 record(s) flat-topped (at least 10 samples at or near their largest or "
        "smallest value: clipped?) left out with their instrument's other channels: "
    )
    station = labels(s_spectra(), "station")
    assert set(labels(spec, "station")) == set(station) - {"S001"}
    # the spectra of the others are unchanged
    np.testing.assert_array_equal(spec.data, s_spectra().data[station != "S001"])
    kept = source.spectra(d.catalog, st, clip_samples=0)
    assert "S001" in labels(kept, "station")
    # one clipped component leaves out the whole instrument
    one = _clipped(d.stream, "S001", channels="N")
    with pytest.warns(ClippedWarning, match="S001"):
        spec = source.spectra(d.catalog, one)
    assert "S001" not in labels(spec, "station")


def test_wood_anderson_leaves_out_clipped_traces():
    d = dataset()
    st = _clipped(d.stream, "S001")
    # (of two records of a channel that saturate at different levels, the
    # louder)
    table = source.clipped_traces(st)
    assert table.station[table.clipped].tolist() == ["S001"] * 3
    with pytest.warns(ClippedWarning, match="3 record") as caught:
        wa = source.wood_anderson(st)
    start = table.starttime[table.clipped].iloc[0].to_datetime64()
    assert str(caught[0].message).startswith(
        "3 record(s) flat-topped (at least 10 samples at or near their largest or "
        f"smallest value: clipped?) left out: XX.S001..HHZ at {start}Z, "
    )
    kept = [tr for tr, bad in zip(st, table.clipped, strict=True) if not bad]
    assert [(tr.id, tr.stats.starttime) for tr in wa.to_obspy()] == [
        (tr.id, tr.stats.starttime) for tr in kept
    ]
    assert len(source.wood_anderson(st, clip_samples=0)) == len(d.stream)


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


def test_clipping_reads_the_window_the_spectrum_uses():
    """The clipping check rounds the signal window as the Rust spectra do
    (start and length half away from zero), not Python's ties to even:
    a window from 2.5 to 12.4 samples is samples 3 to 13."""
    data = np.linspace(0.0, 0.5, 20)
    data[4:14] = 1.0  # ten flat samples, the last at 13
    lanes = _lanes.lanes(Trace(data))
    row = {
        "lane": 0,
        "relative": (2.5, 12.4, np.nan, np.nan),
        "group": 0,
        "event_id": "e",
        "network": "XX",
        "station": "A",
        "location": "",
        "channel": "HHZ",
    }
    with pytest.warns(ClippedWarning, match="e:XX.A..HHZ"):
        assert core._unclipped([row], lanes, 10) == []
    # no window: left to the spectrum's status
    assert core._unclipped([dict(row, relative=(np.nan,) * 4)], lanes, 10)
