"""seis.source conversions, peak ground motion, Wood-Anderson and local
magnitudes, with ObsPy as the oracle of the last two."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import Stream, Trace, UTCDateTime
from obspy.signal.invsim import WOODANDERSON, estimate_magnitude, simulate_seismometer
from shared import rotation
from source_helpers import MW, dataset

from seis import source
from seis.core import tables as T
from seis.core import to_obspy
from seis.warnings import (
    ChannelSkippedWarning,
    FewStationsWarning,
    MagnitudeFailedWarning,
    MissingWaveformWarning,
)


def test_moment_magnitude_round_trip():
    assert source.moment_magnitude(10**9.1) == pytest.approx(0.0)
    assert source.moment_magnitude(1.0e15) == pytest.approx((2 / 3) * (15 - 9.1))
    mw = np.linspace(-1, 9, 11)
    np.testing.assert_allclose(source.moment_magnitude(source.seismic_moment(mw)), mw)
    assert source.seismic_moment(mw.reshape(1, 11)).shape == (1, 11)
    assert np.isnan(source.moment_magnitude(0.0))
    assert source.energy_magnitude(10**4.4) == pytest.approx(0.0)
    assert np.isnan(source.energy_magnitude(-1.0))


def test_source_spectrum():
    f = np.array([0.0, 2.0, 1e6])
    out = source.source_spectrum(f, 3.0, 2.0, 0.0)
    np.testing.assert_allclose(out[:2], [3.0, 3.0 - (2 / 3) * np.log10(2)])
    assert out[2] < -3
    att = source.source_spectrum(1.0, 3.0, 1e9, 0.1)
    assert att == pytest.approx(3.0 - (2 / 3) * np.pi * 0.1 * np.log10(np.e))


@pytest.mark.parametrize(("n", "gamma"), [(2.0, 2.0), (3.0, 1.0), (1.7, 0.5)])
def test_source_spectrum_shapes(n, gamma):
    """The closed forms: Ω0 / 2^(1/γ) at fc, f^-n far above it, and the
    magnitude of M0 / (1 + (f/fc)^(γn))^(1/γ) · exp(-π f t*)."""
    at_fc = source.source_spectrum(4.0, 3.0, 4.0, 0.0, n=n, gamma=gamma)
    assert at_fc == pytest.approx(3.0 - (2 / 3) * np.log10(2) / gamma, abs=1e-12)
    far = source.source_spectrum([1e40, 1e41], 3.0, 1.0, 0.0, n=n, gamma=gamma)
    assert far[1] - far[0] == pytest.approx(-(2 / 3) * n, abs=1e-9)
    f = np.geomspace(0.1, 100, 25)
    m0 = (
        source.seismic_moment(3.0)
        / (1 + (f / 4.0) ** (gamma * n)) ** (1 / gamma)
        * np.exp(-np.pi * f * 0.02)
    )
    np.testing.assert_allclose(
        source.source_spectrum(f, 3.0, 4.0, 0.02, n=n, gamma=gamma),
        source.moment_magnitude(m0),
        rtol=0,
        atol=1e-12,
    )


def test_source_spectrum_default_is_brune_bit_for_bit():
    f = np.geomspace(0.01, 1e3, 200)
    brune = source.source_spectrum(f, 3.0, 2.0, 0.03)
    explicit = source.source_spectrum(f, 3.0, 2.0, 0.03, n=2, gamma=1.0)
    np.testing.assert_array_equal(brune, explicit)
    assert source.DEFAULTS["n"] == 2.0 and source.DEFAULTS["gamma"] == 1.0


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"n": 0.0}, "n: must"),
        ({"n": -2.0}, "n: must"),
        ({"gamma": 0.0}, "gamma"),
        ({"gamma": np.nan}, "gamma"),
        ({"n": np.inf}, "n: must"),
    ],
)
def test_source_spectrum_shape_is_validated(kw, match):
    with pytest.raises(ValueError, match=match):
        source.source_spectrum(1.0, 3.0, 2.0, 0.0, **kw)


def test_radiation_pattern():
    # Vertical strike-slip, horizontal ray 45° off strike: P is 1.
    out = source.radiation_pattern(0.0, 90.0, 0.0, 90.0, [45.0, 0.0])
    np.testing.assert_allclose(out.p, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out.s, np.hypot(out.sv, out.sh))
    assert list(out.columns) == ["p", "sv", "sh", "s"]


def test_local_magnitude_matches_obspy():
    """ObsPy's estimate_magnitude (Bakun & Joyner, 1984) of a peak-to-peak
    amplitude read on a Wood-Anderson record (its own response: no
    conversion), half of it in mm."""
    for amp_m, dist_km in [(1e-4, 10.0), (3e-3, 120.0), (2e-6, 300.0)]:
        want = estimate_magnitude(WOODANDERSON, 2 * amp_m, 0.5, dist_km)
        got = source.local_magnitude(
            amp_m, dist_km * 1e3, distance_correction="bakun_joyner_1984"
        )
        assert got == pytest.approx(want, abs=1e-12)
    # Hutton & Boore at 100 km is log10(A mm) + 3.
    assert source.local_magnitude(1e-3, 1e5) == pytest.approx(3.0)


def test_iaspei_local_magnitude_is_its_closed_form():
    """IASPEI (2013), eq. 1: ML = log10(A) + 1.11 log10(R) + 0.00189 R - 2.09,
    A in nm on a Wood-Anderson of magnification 1 (the simulation's 2080
    divided out), R in km; Hutton & Boore's c = 3.0 at 2080 is -2.09 to
    within 0.001."""
    amp = np.array([1e-6, 2.5e-4, 3e-2])  # m on the simulated (x2080) record
    dist = np.array([8e3, 95e3, 640e3])  # m
    r = dist / 1e3
    want = np.log10(amp * 1e9 / 2080) + 1.11 * np.log10(r) + 0.00189 * r - 2.09
    got = source.local_magnitude(amp, dist, distance_correction="iaspei_2013")
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    hb = source.local_magnitude(amp, dist)
    offset = 3.0 - 2 * 1.11 - 100 * 0.00189 + np.log10(2080) - 6 + 2.09
    np.testing.assert_allclose(hb - got, offset, atol=1e-12)
    assert abs(offset) < 1e-3
    # A nominal magnification of 2800 would read log10(2800 / 2080) higher.
    assert np.log10(2800 / 2080) == pytest.approx(0.129, abs=5e-4)
    # The catalog layer applies it too.
    d = dataset()
    wa = source.wood_anderson(d.stream)
    default = T.to_tables(source.local_magnitudes(d.catalog, d.inventory, wa))
    iaspei = T.to_tables(
        source.local_magnitudes(
            d.catalog, d.inventory, wa, distance_correction="iaspei_2013"
        )
    )
    np.testing.assert_allclose(
        default.magnitudes.mag - iaspei.magnitudes.mag, offset, atol=1e-9
    )
    with pytest.raises(ValueError, match="distance_correction"):
        source.local_magnitude(1e-3, 1e5, distance_correction="richter")


def test_wood_anderson_matches_obspy():
    """ObsPy's simulate_seismometer with the Wood-Anderson PAZ (velocity in,
    one zero) without taper, mean removal and PITSA's detrend."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(1001)
    tr = Trace(x.copy(), header={"sampling_rate": 50.0, "station": "A"})
    want = simulate_seismometer(
        x.copy(),
        50.0,
        paz_simulate=WOODANDERSON,
        taper=False,
        zero_mean=False,
        pitsasim=False,
    )
    vel = source.wood_anderson(Stream([tr]))
    (back,) = vel.to_obspy()
    assert back.id == tr.id and back.stats.sampling_rate == 50.0
    np.testing.assert_allclose(back.data, want, atol=1e-9 * np.abs(want).max())
    # Displacement input is differentiated first, acceleration integrated.
    disp = source.wood_anderson(Stream([tr]), motion="displacement")
    acc = source.wood_anderson(Stream([tr]), motion="acceleration")
    assert not np.allclose(disp[0].data, vel[0].data)
    assert not np.allclose(acc[0].data, vel[0].data)


def test_one_station_has_no_ml_uncertainty():
    d = dataset()
    wa = source.wood_anderson(d.stream.select(station="S001"))
    with pytest.warns(MissingWaveformWarning):
        cat = source.local_magnitudes(d.catalog, d.inventory, wa)
    m = T.to_tables(cat).magnitudes
    assert (m.station_count == 1).all() and m.mag.notna().all()
    errors = m[[c for c in m if "uncertainty" in c or "confidence" in c]]
    assert errors.isna().all(axis=None)


def test_noise_has_no_local_magnitude():
    """A channel whose peak hardly exceeds that of the noise before P measures
    the noise: at three of eight stations it moved the ML by one unit or more."""
    d = dataset()
    rng = np.random.default_rng(0)

    p = T.to_tables(d.catalog).picks.query("phase_hint == 'P'")

    def records(stations, before_p=None):
        out = d.stream.copy()
        for tr in out:
            if tr.stats.station in stations:
                tr.data = rng.normal(0.0, 1e-9, len(tr.data))
            if before_p is not None:
                start, end = tr.stats.starttime.datetime, tr.stats.endtime.datetime
                at = p.time[
                    (p.station == tr.stats.station) & p.time.between(start, end)
                ]
                tr.trim(UTCDateTime(at.iloc[0]) - before_p)
        return source.wood_anderson(out)

    def ml(wa, **kw):
        cat = source.local_magnitudes(d.catalog, d.inventory, wa, **kw)
        return T.to_tables(cat).magnitudes

    codes = [f"S00{k}" for k in range(8)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good = ml(records([]))
        blind = ml(records(codes), min_snr=0)
        # Records that start less than 3 s before P have too little noise.
        assert len(ml(records(codes, before_p=2.9))) == 2
    pd.testing.assert_frame_equal(good[["mag"]], ml(records([]), min_snr=0)[["mag"]])
    assert len(blind) == 2  # the magnitude of the noise
    with pytest.warns(ChannelSkippedWarning, match=r"^12 .* less than 2 times") as got:
        some = ml(records(codes[:3]))
    assert len(got) == 1
    assert (some.station_count <= 5).all()
    np.testing.assert_allclose(some.mag, good.mag, atol=0.1)
    with pytest.warns(MagnitudeFailedWarning), pytest.warns(ChannelSkippedWarning):
        assert ml(records(codes)).empty
    with pytest.warns(FewStationsWarning), pytest.warns(ChannelSkippedWarning):
        ml(records(codes, before_p=3.1))


def test_the_record_with_the_noise_is_measured():
    """Of two that hold the window of the peak, whatever their order."""
    d = dataset()
    tables = T.to_tables(d.catalog)
    p = tables.picks.query("station == 'S000' and phase_hint == 'P'").iloc[[0]]
    at = UTCDateTime(ns=p.time.iloc[0].value)
    codes = dict(network=p.network.iloc[0], station="S000", channel="HHN")
    steady = 1e-6 * np.cos(2 * np.pi * 5.0 * np.arange(2101) / 100.0)
    whole = Trace(steady, codes | {"sampling_rate": 100.0, "starttime": at - 5})
    late, later = whole.slice(at - 2).copy(), whole.slice(at - 1.5)
    some, short = whole.slice(at - 4), whole.slice(at - 4, at + 13.5)
    gone, hole = whole.copy(), whole.copy()
    gone.data[:400] = hole.data[900] = np.nan  # (in its noise, and in the window)
    for records in (
        *([whole, late], [late, whole], [later, whole, late]),
        *([gone, some], [some, gone], [hole, some], [some, hole]),
    ):
        with (
            pytest.warns(MagnitudeFailedWarning),
            pytest.warns(ChannelSkippedWarning, match=r"HHN \(.*: 1\.0\)"),
        ):
            source.local_magnitudes(
                tables.replace(picks=p), d.inventory, Stream(records)
            )
    # Without any noise that can be measured there is no check.
    for records in ([gone], [gone, late], [late, gone]):
        with pytest.warns(MagnitudeFailedWarning) as caught:
            out = source.local_magnitudes(
                tables.replace(picks=p), d.inventory, Stream(records)
            )
        assert len(caught) == 1 and len(out.magnitudes) == 1 + len(tables.magnitudes)
    # Nor by a record that ends before the window does, and before the peak.
    late.data[-220] = gone.data[-220] = 1e-4
    for records in ([late, short], [short, late], [gone, short], [short, gone]):
        with pytest.warns(MagnitudeFailedWarning):
            out = source.local_magnitudes(
                tables.replace(picks=p), d.inventory, Stream(records)
            )
        np.testing.assert_allclose(out.amplitudes.generic_amplitude.iloc[-1], 1e-4)


def test_magnitudes_of_few_stations_after_noise_was_left_out_are_named():
    """One `FewStationsWarning`, only where whole stations were lost to noise."""
    d = dataset()
    rng = np.random.default_rng(0)

    def ml(noise, stations=(0, 1, 2, 3, 4, 5, 6, 7), **kw):
        """MLs with noise in the channels whose code starts with one of ``noise``."""
        kept = [f"S00{k}" for k in stations]
        out = Stream([tr for tr in d.stream.copy() if tr.stats.station in kept])
        for tr in out:
            if f"{tr.stats.station}.{tr.stats.channel}".startswith(tuple(noise)):
                tr.data = rng.normal(0.0, 1e-9, len(tr.data))
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            cat = source.local_magnitudes(
                d.catalog, d.inventory, source.wood_anderson(out), **kw
            )
        told = [str(w.message) for w in got if w.category is FewStationsWarning]
        weak = any(w.category is ChannelSkippedWarning for w in got)
        return T.to_tables(cat).magnitudes, told, weak

    few, told, _ = ml([f"S00{k}" for k in range(6)])
    assert few.station_count.tolist() == [2, 2]
    assert len(told) == 1
    assert all(f"{e} (2)" in told[0] for e in few.event_id)

    channel = sorted(tr.stats.channel for tr in d.stream if tr.stats.station == "S006")[
        0
    ]
    assert channel[-1] in "E1"
    for noise, stations, kw, weak in (
        ([], (6, 7), {}, False),  # never more than two stations
        ([f"S006.{channel}"], (6, 7), {}, True),  # a channel, but no station lost
        ([], (5, 6, 7), {"n_iqr": 0.0}, False),  # outliers, not noise
        (["S000", "S001"], range(8), {"min_snr": 0}, False),  # noise not looked at
    ):
        mags, told, skipped = ml(noise, stations, **kw)
        assert told == [], (noise, stations, kw)
        assert skipped is weak
        if len(stations) < 4:
            assert (mags.station_count < 3).all()
    # Three stations are enough.
    mags, told, skipped = ml([f"S00{k}" for k in range(5)], n_iqr=np.inf)
    assert (mags.station_count.tolist(), told, skipped) == ([3, 3], [], True)


def test_the_noise_ends_at_the_origin_time_without_a_p_pick():
    """The P wave must not count as noise."""
    d = dataset()
    tables = T.to_tables(d.catalog)
    s_only = tables.replace(picks=tables.picks.query("phase_hint == 'S'"))

    def magnitudes(before_origin):
        rng = np.random.default_rng(0)
        out = d.stream.copy()
        for tr in out:  # which start 20 s before the origin
            tr.data = rng.normal(0.0, 1e-9, len(tr.data))
            tr.trim(tr.stats.starttime + 20.0 - before_origin)
        cat = source.local_magnitudes(s_only, d.inventory, source.wood_anderson(out))
        return T.to_tables(cat).magnitudes

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(magnitudes(1.0)) == 2  # too little noise, so no check
    with pytest.warns(MagnitudeFailedWarning), pytest.warns(ChannelSkippedWarning):
        assert magnitudes(10.0).empty


def test_local_magnitudes_of_the_synthetic_catalog():
    d = dataset()
    wa = source.wood_anderson(d.stream)
    cat = source.local_magnitudes(d.catalog, d.inventory, wa)
    tables = T.to_tables(cat)
    amps = tables.amplitudes
    assert len(amps) == 2 * 8 * 2  # N and E at each station
    assert set(amps.type) == {"AML"} and set(amps.unit) == {"m"}
    assert (amps.time_begin == 1.0).all() and (amps.time_end == 14.0).all()
    assert (amps.pick_id != "").all()
    ml = tables.magnitudes
    assert list(ml.magnitude_type) == ["ML", "ML"]
    # One station of each event is an outlier (beyond 1.5 IQR).
    assert (ml.station_count >= 7).all()
    # Larger events have larger ML.
    assert ml.mag.iloc[1] - ml.mag.iloc[0] == pytest.approx(MW[1] - MW[0], abs=0.3)
    assert cat[0].preferred_magnitude().magnitude_type == "ML"
    # One ML station magnitude per amplitude; the contributions' weighted
    # mean is the event's ML, and the outlier station weighs nothing.
    for event in cat:
        ml_mag = event.magnitudes[0]
        assert not ml_mag.comments
        sms = {s.resource_id.id: s for s in event.station_magnitudes}
        assert len(sms) == 16
        amp_ids = {a.resource_id.id for a in event.amplitudes}
        assert {s.amplitude_id.id for s in sms.values()} == amp_ids
        contrib = ml_mag.station_magnitude_contributions
        w = np.array([c.weight for c in contrib])
        m = np.array([sms[c.station_magnitude_id.id].mag for c in contrib])
        assert w.sum() == pytest.approx(1.0)
        assert (w == 0).sum() == 2 * (16 // 2 - ml_mag.station_count)
        assert w @ m == pytest.approx(ml_mag.mag, abs=1e-12)
        assert contrib[0].residual == pytest.approx(m[0] - ml_mag.mag)
    # The amplitude is the largest absolute WA value in the window.
    a = amps.iloc[0]
    tr = next(
        t
        for t in wa.to_obspy().select(station=a.station, channel=a.channel)
        if t.stats.starttime.ns <= pd.Timestamp(a.reference).value
        and t.stats.endtime.ns >= pd.Timestamp(a.reference).value
    )
    ref = UTCDateTime(ns=pd.Timestamp(a.reference).value)
    win = tr.slice(ref - 1.0, ref + 14.0)
    assert a.generic_amplitude == pytest.approx(np.abs(win.data).max(), rel=1e-9)


def test_local_magnitudes_options_and_failures():
    d = dataset()
    wa = source.wood_anderson(d.stream)
    st = Stream([tr for tr in wa.to_obspy() if tr.stats.station != "S000"])
    with pytest.warns(MissingWaveformWarning, match="S000"):
        cat = source.local_magnitudes(
            d.catalog,
            d.inventory,
            st,
            distance_correction="bakun_joyner_1984",
            n_iqr=np.inf,
            signal_pre_time=0.0,
            ml_window_length=5.0,
        )
    assert all(m.station_count == 7 for ev in cat for m in ev.magnitudes)
    # Without horizontal channels no event gets an ML.
    with pytest.warns(MagnitudeFailedWarning):
        vertical = wa.select(channel="HHZ")
        out = source.local_magnitudes(d.catalog, d.inventory, vertical)
    assert not sum(len(ev.magnitudes) for ev in out)
    # The input (a catalog or tables) is not changed.
    tables = T.to_tables(d.catalog)
    frames = copy.deepcopy(tables.as_dict())
    before = to_obspy(d.catalog)
    out = source.local_magnitudes(tables, d.inventory, wa)
    assert out is not tables and len(out.magnitudes) > len(tables.magnitudes)
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])
    source.local_magnitudes(d.catalog, d.inventory, wa)
    assert d.catalog == before
    with pytest.raises(TypeError, match="inplace"):
        source.local_magnitudes(tables, d.inventory, wa, inplace=True)
    for kw, match in [
        (dict(ml_window_length=0.0), "ml_window_length"),
        (dict(n_iqr=-1.0), "n_iqr"),
        (dict(distance_correction="x"), "distance_correction"),
    ]:
        with pytest.raises(ValueError, match=match):
            source.local_magnitudes(d.catalog, d.inventory, wa, **kw)
    with pytest.raises(TypeError):
        source.local_magnitudes(d.catalog, d.inventory, wa, window=3)


def test_local_magnitudes_use_the_p_pick_without_s():
    d = dataset()
    tables = T.to_tables(d.catalog)
    picks = tables.picks[tables.picks.phase_hint == "P"]
    tables = tables.replace(picks=picks)
    wa = source.wood_anderson(d.stream)
    out = source.local_magnitudes(tables, d.inventory, wa)
    amps = out.amplitudes
    assert len(amps) == 32
    assert set(amps.pick_id) <= set(picks.resource_id)


def test_peak_ground_motion():
    a = Trace(np.array([0.0, -3.0, 2.0]), header={"channel": "HHN"})
    b = Trace(np.array([1.0, 1.0, np.nan]), header={"channel": "HHE"})
    c = Trace(np.zeros(0), header={"channel": "HHZ"})
    out = source.peak_ground_motion(Stream([a, b, c]))
    assert out.peak[0] == 3.0
    assert out.time[0] == pd.Timestamp(a.stats.starttime.ns + 1_000_000_000)
    assert np.isnan(out.peak[1]) and pd.isna(out.time[2])
    arrays = source.peak_ground_motion_arrays([a.data])
    assert arrays["index"][0] == 1


def test_peak_ground_motion_of_each_segment():
    """Finding 32: a trace with a gap gives one row per contiguous segment,
    each with its start time."""
    data = np.ma.masked_array([1.0, -4.0, 0.0, 0.0, 2.0, 0.5], mask=[0, 0, 1, 1, 0, 0])
    tr = Trace(data, header={"channel": "HHZ", "sampling_rate": 1.0})
    out = source.peak_ground_motion(tr)
    start = tr.stats.starttime.ns
    assert out.peak.tolist() == [4.0, 2.0] and out.patch.tolist() == [0, 1]
    assert out.starttime.tolist() == [
        pd.Timestamp(start),
        pd.Timestamp(start + 4_000_000_000),
    ]
    assert out.time.tolist() == [
        pd.Timestamp(start + 1_000_000_000),
        pd.Timestamp(start + 4_000_000_000),
    ]
    assert list(out.columns) == [
        "network",
        "station",
        "location",
        "channel",
        "starttime",
        "patch",
        "peak",
        "time",
    ]


def rotd(x, y, q):
    angles = np.deg2rad(np.arange(180))
    peaks = [np.abs(x * np.cos(t) + y * np.sin(t)).max() for t in angles]
    return np.percentile(peaks, q)


def test_horizontal_peaks_follow_their_definitions():
    rng = np.random.default_rng(5)
    x, y = rng.standard_normal(500), rng.standard_normal(500)
    hdr = dict(network="N", station="S", sampling_rate=10.0)
    st = Stream(
        [
            Trace(x, header={**hdr, "channel": "HH1"}),
            Trace(y, header={**hdr, "channel": "HH2"}),
            Trace(x, header={**hdr, "channel": "HHZ"}),
            Trace(x, header={**hdr, "channel": "BHN"}),
        ]
    )
    out = source.horizontal_peaks(st)
    assert len(out) == 1 and out.channel[0] == "HH"
    r = out.iloc[0]
    px, py = np.abs(x).max(), np.abs(y).max()
    assert r.larger == max(px, py)
    assert r.geometric_mean == pytest.approx(np.sqrt(px * py))
    assert r.vector_sum == pytest.approx(np.hypot(x, y).max())
    assert r.rotd50 == pytest.approx(rotd(x, y, 50))
    assert r.rotd100 == pytest.approx(rotd(x, y, 100))


def test_horizontal_peaks_cut_to_the_common_span():
    hdr = dict(sampling_rate=1.0)
    n = Trace(np.array([9.0, 1.0, 1.0]), header={**hdr, "channel": "HHN"})
    e = Trace(np.array([2.0, 2.0]), header={**hdr, "channel": "HHE"})
    e.stats.starttime += 1
    other_rate = Trace(np.ones(3), header={"channel": "BHN", "sampling_rate": 2.0})
    other_e = Trace(np.ones(3), header={**hdr, "channel": "BHE"})
    far_n = Trace(np.ones(3), header={**hdr, "channel": "EHN"})
    far_e = Trace(np.ones(3), header={**hdr, "channel": "EHE"})
    far_e.stats.starttime += 100
    off_n = Trace(np.ones(3), header={**hdr, "channel": "SHN"})
    off_e = Trace(np.ones(3), header={**hdr, "channel": "SHE"})
    off_e.stats.starttime += 0.4  # each with the nearest of the other
    out = source.horizontal_peaks(
        Stream([n, e, other_rate, other_e, far_n, far_e, off_n, off_e])
    )
    assert list(out.channel) == ["HH", "SH"]
    assert out.larger[0] == 2.0
    assert out.vector_sum[1] == pytest.approx(np.sqrt(2))
    arrays = source.horizontal_peaks_arrays([n.data], [n.data])
    assert arrays["vector_sum"][0] == pytest.approx(9 * np.sqrt(2))
    with pytest.raises(ValueError):
        source.horizontal_peaks_arrays([n.data], [e.data])


def test_horizontal_peaks_measure_every_segment():
    """Gappy traces: the peaks are those of all segments, in any order."""
    rng = np.random.default_rng(7)
    x, y = rng.standard_normal(400), rng.standard_normal(400)
    y[250] = 50.0  # the largest motion is in the second segment
    hdr = dict(network="N", station="S", sampling_rate=10.0)
    segments = []
    for start in (0, 200):
        for data, cha in ((x, "HHN"), (y, "HHE")):
            tr = Trace(data[start : start + 100].copy(), header={**hdr, "channel": cha})
            tr.stats.starttime += start / 10.0
            segments.append(tr)
    out = source.horizontal_peaks(Stream(segments))
    reverse = source.horizontal_peaks(Stream(segments[::-1]))
    pd.testing.assert_frame_equal(out, reverse)
    xs = np.concatenate([x[:100], x[200:300]])
    ys = np.concatenate([y[:100], y[200:300]])
    assert out.rotd50[0] == pytest.approx(rotd(xs, ys, 50))
    assert out.larger[0] == np.abs(ys).max()


def test_kagan_angle():
    rng = np.random.default_rng(3)
    a = np.column_stack(
        [rng.uniform(0, 360, 200), rng.uniform(0, 90, 200), rng.uniform(-180, 180, 200)]
    )
    b = np.column_stack(
        [rng.uniform(0, 360, 200), rng.uniform(0, 90, 200), rng.uniform(-180, 180, 200)]
    )
    got = source.kagan_angle(*a.T, *b.T)
    want = [rotation(x, y) for x, y in zip(a, b, strict=True)]
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert got.max() <= 120.0 + 1e-9 and got.max() > 90.0
    # Either plane of a mechanism; scalars give a float, broadcasting works.
    assert source.kagan_angle(30.0, 60.0, 90.0, 210.0, 30.0, 90.0) == pytest.approx(
        0.0, abs=1e-6
    )
    assert isinstance(source.kagan_angle(0.0, 45.0, 90.0, 0.0, 45.0, -90.0), float)
    grid = source.kagan_angle([[0.0], [10.0]], 45.0, 90.0, [0.0, 20.0], 45.0, 90.0)
    np.testing.assert_allclose(grid, [[0.0, 20.0], [10.0, 10.0]], atol=1e-6)
    assert np.isnan(source.kagan_angle(np.nan, 1.0, 1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="broadcast"):
        source.kagan_angle(np.zeros(2), 0.0, 0.0, np.zeros(3), 0.0, 0.0)


def test_records_without_samples_hide_no_others():
    """A channel whose first record is empty (a file cut at a pick) is
    measured on the record that has samples."""
    d = dataset()
    times = {
        p.waveform_id.station_code: p.time
        for p in to_obspy(d.catalog)[0].picks
        if p.phase_hint == "S"
    }
    codes = ("network", "station", "location", "channel", "sampling_rate")
    empty = [
        Trace(
            np.zeros(0),
            {c: tr.stats[c] for c in codes} | {"starttime": times[tr.stats.station]},
        )
        for tr in d.stream
    ]

    def spectra(stream):
        return source.spectra(d.catalog, stream).data

    def amplitudes(stream):
        out = source.local_magnitudes(d.catalog, d.inventory, stream)
        return T.to_tables(out).amplitudes["generic_amplitude"].to_numpy()

    for measure, stream in (
        (spectra, d.stream),
        (amplitudes, source.wood_anderson(d.stream).to_obspy()),
    ):
        expected = measure(stream)
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(measure(Stream([*empty, *stream])), expected)
