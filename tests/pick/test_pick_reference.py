"""
Differential tests against ObsPy's ``obspy.signal.trigger`` (always
available; FilterPicker 1.1.0 is compared in ``tests/oracle_tests``).

Tolerances: the STA/LTA functions compute in float64 as ObsPy's C does
(recursive is bit-identical here; the window sums of classic, z and carl
differ by round-off, 1e-9 relative, on records with no strong event: see
``test_ratios_are_right_after_a_strong_event``).
``pk_baer`` and ``ar_pick`` compute in float32, ours in float64: the Baer
function agrees to 1e-4 relative and the picks exactly (ObsPy returns a
1-based sample number, seis the 0-based index); AR-AIC picks agree within
one sample.
"""

from __future__ import annotations

import numpy as np
import pytest
from obspy.signal import trigger as obspy_trigger
from pick_helpers import (
    RATE,
    T0,
    of_one,
    onset_signal,
    station_stream,
    three_component,
    wavelet,
)
from seis._seis import pick as _pick

import seis.pick as ap
import seis.test.reference.pick as ref


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("classic", dict(sta=0.5, lta=10.0)),
        ("classic", dict(sta=0.03, lta=0.2)),
        ("recursive", dict(sta=0.5, lta=10.0)),
        ("recursive", dict(sta=1.0, lta=2.0)),
        ("z", dict(sta=1.0)),
        ("z", dict(sta=0.07)),
        ("carl", dict(sta=0.5, lta=10.0, ratio=0.8, quiet=0.8)),
        ("carl", dict(sta=0.05, lta=0.3, ratio=1.5, quiet=0.0)),
    ],
)
def test_characteristic_matches_obspy(seed, method, params):
    x = onset_signal(seed, n=4000, at=2500) * 10.0 ** (seed - 2)
    ours = of_one("characteristic", x, method, **params)
    theirs = ref.characteristic(x - np.median(x), RATE, method, **params)
    warm = round(RATE * params["sta" if method == "z" else "lta"])
    warm -= method == "classic"
    assert np.isnan(ours[:warm]).all()
    ours, theirs = ours[warm:], theirs[warm:]
    scale = np.max(np.abs(theirs))
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9 * scale)


@pytest.mark.parametrize("method", [m for m in _pick.METHODS if m != "filterpicker"])
def test_an_offset_hides_no_arrival(method):
    """As in raw counts. A gap filled with zeros moves the mean, not the median."""
    levels = {"carl": dict(sta=0.5, on=5.0, off=0.0)}.get(method, {})
    x = onset_signal(0)  # 30 times the noise, at sample 3000
    records = [x, x + 1e4, x - 123.4]
    if method != "z":  # (which compares with the whole record, gap and all)
        records.append(np.where(np.arange(len(x)) < 5500, x + 1e4, 0.0))
    for record in records:
        on = of_one("trigger", record, method, **levels)["on"]
        assert ((on >= 3000) & (on <= 3030)).any(), on


def after_an_event():
    """An hour at 100 Hz: noise, an event of 8e6 times it at 600 s (a 24-bit
    record's full scale), then, from 900 s, noise ten times lower with two
    arrivals of ten times that."""
    x = np.random.default_rng(0).normal(size=360_000)
    t = np.arange(3000) / RATE
    x[60_000:63_000] += 8e6 * np.exp(-t / 5) * np.sin(2 * np.pi * 3 * t)
    x[90_000:] *= 0.1
    for at in (150_000, 250_000):
        x[at : at + 500] += np.exp(-t[:500]) * np.sin(2 * np.pi * 5 * t[:500])
    return x


@pytest.mark.parametrize(("method", "gap"), [("classic", 0), ("delayed", 51)])
def test_ratios_are_right_after_a_strong_event(method, gap):
    """Sums from which the samples that leave a window are subtracted keep
    the rounding of an event that has left them, as ObsPy's do."""
    x = after_an_event()
    x -= np.median(x)
    nsta, nlta = 50, 1000
    first = {"classic": nlta - 1, "delayed": nsta + nlta + 50}[method]
    windows = np.lib.stride_tricks.sliding_window_view
    # (slices, which are views: indices would copy every window)
    sta = windows(x * x, nsta)[first - nsta + 1 :].mean(axis=1)
    lta = windows(x[: len(x) - gap] ** 2, nlta)[first - gap - nlta + 1 :]
    want = sta / lta.mean(axis=1)
    ours = of_one("characteristic", x, method, sta=0.5, lta=10.0)
    np.testing.assert_allclose(ours[first:], want, rtol=1e-12, atol=0)
    assert np.isnan(ours[:first]).all()
    picks = of_one("trigger", x, method, sta=0.5, lta=10.0, on=3.5, off=1.5)
    np.testing.assert_array_equal(picks["on"], [60_001, 150_004, 250_004])
    if method == "classic":  # (its picks of the arrivals: 3 and 2 samples late)
        theirs = obspy_trigger.classic_sta_lta(x, nsta, nlta)[first:]
        assert np.abs(theirs - want).max() > 1  # 2.8


def test_ratios_are_zero_in_zeros_after_data():
    """A gap filled with zeros: ObsPy divides the rounding left in one
    running sum by that in the other."""
    x = np.random.default_rng(0).normal(size=4000)
    x[2000:] = 0.0
    for method in ("classic", "delayed"):
        ours = of_one("characteristic", x, method, sta=0.5, lta=10.0)
        assert not ours[2050:].any()
    theirs = obspy_trigger.classic_sta_lta(x, 50, 1000)
    assert np.abs(theirs[3000:]).max() > 0.1


def test_delayed_matches_its_definition_and_fixes_obspy():
    """ObsPy's delayed STA/LTA adds the leaving sample (``+`` for ``-``),
    so its STA keeps growing; ours is the windowed ratio of the
    definition."""
    x = onset_signal(0, n=3000, at=2000)
    nsta, nlta = 20, 200
    ours = of_one("characteristic", x, "delayed", sta=0.2, lta=2.0)
    sq = (x - np.median(x)) ** 2
    for i in range(nsta + nlta + 50, len(x), 37):
        sta = sq[i - nsta + 1 : i + 1].mean()
        lta = sq[i - nsta - nlta : i - nsta].mean()
        assert ours[i] == pytest.approx(sta / lta, rel=1e-9)
    assert np.isnan(ours[: nsta + nlta + 50]).all()
    # ObsPy's is about nlta / nsta on stationary noise.
    noise = np.random.default_rng(1).normal(size=3000)
    theirs = obspy_trigger.delayed_sta_lta(noise, nsta, nlta)
    assert np.median(theirs[1000:]) == pytest.approx(nlta / nsta, rel=0.1)
    mine = of_one("characteristic", noise, "delayed", sta=0.2, lta=2.0)
    assert np.median(mine[1000:]) == pytest.approx(1.0, rel=0.2)


def test_obspy_nan_for_zero_data_ours_zero():
    zeros = np.zeros(500)
    assert np.isnan(obspy_trigger.classic_sta_lta(zeros, 5, 50)[100])
    for method in ("classic", "recursive", "delayed"):
        cf = of_one("characteristic", zeros, method, sta=0.05, lta=0.5)
        assert (cf[105:] == 0).all(), method


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    ("on", "off", "max_length"), [(3.0, 1.0, None), (2.0, 1.5, 0.5)]
)
def test_triggers_match_obspy(seed, on, off, max_length):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=6000)
    for at in rng.integers(500, 5500, 4):
        x += wavelet(6000, int(at), rng.uniform(3, 30), 5.0)
    cf = ref.characteristic(x - np.median(x), RATE, "recursive", sta=0.2, lta=2.0)
    max_len = None if max_length is None else round(max_length * RATE)
    theirs = ref.trigger(cf, on, off, max_len)
    how = dict(sta=0.2, lta=2.0, on=on, off=off, max_length=max_length)
    ours = of_one("trigger", x, "recursive", **how)
    got = np.column_stack((ours["on"], ours["off"]))
    np.testing.assert_array_equal(got, np.asarray(theirs).reshape(-1, 2))
    assert len(got)
    # Not exact: on aarch64 the compiler fuses ObsPy's C multiply-adds, so
    # its characteristic function can differ from ours in the last bit.
    for (a, b), s in zip(got, ours["strength"], strict=True):
        assert s == pytest.approx(cf[a : b + 1].max(), rel=1e-12, abs=0)


@pytest.mark.parametrize("seed", range(3))
def test_aic_matches_obspy(seed):
    x = onset_signal(seed, n=800, at=400)
    np.testing.assert_allclose(
        _pick.aic([x])[0], obspy_trigger.aic_simple(x), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("seed", range(6))
def test_baer_matches_obspy_sample_numbers(seed):
    at = 2500 + 300 * seed
    x = onset_signal(seed, n=6000, at=at, amp=8.0 + 5 * seed)
    x = x.astype(np.float32).astype(np.float64)  # ObsPy's precision
    pick, _, cf = ref.baer(x, RATE)
    ours = of_one("baer", x)
    assert ours["index"].tolist() == [pick - 1]
    assert abs(ours["index"][0] - at) <= 80
    # ObsPy's function is ours shifted (its first sample repeats twice).
    mine = of_one("baer", x, characteristic=True)["characteristic"][0]
    k = ours["index"][0]
    aligned = np.concatenate([[mine[1]], mine[3 : k + 1]])
    np.testing.assert_allclose(
        aligned, cf[: len(aligned)], rtol=1e-4, atol=1e-4 * np.abs(cf).max()
    )


def test_baer_short_strong_pulse_is_not_a_pick():
    """No bonus samples for strong values (commented out in pk_mbaer.c)."""
    x = np.random.default_rng(0).normal(size=3000)
    x[1500:1512] += 100 * np.sin(np.arange(12) * 0.5 + 0.5)
    x[1550:] = 0
    x = x.astype(np.float32).astype(np.float64)
    assert ref.baer(x, RATE)[0] == 1  # ObsPy: no pick
    assert len(of_one("baer", x)["index"]) == 0


def test_baer_obspy_returns_one_for_no_pick():
    noise = np.random.default_rng(0).normal(size=3000).astype(np.float32)
    assert ref.baer(noise, RATE, trigger_threshold=1e6)[0] == 1
    none = of_one("baer", noise.astype(float), trigger_threshold=1e6)
    assert len(none["index"]) == 0


def _ar_cases(n_cases: int):
    rng = np.random.default_rng(42)
    for _ in range(n_cases):
        p = 600 + int(rng.integers(0, 600))
        s = p + 300 + int(rng.integers(0, 500))
        z, north, east = three_component(int(rng.integers(1 << 30)), n=3000, p=p, s=s)
        scale = 10.0 ** rng.uniform(-2, 4)
        yield (
            p,
            s,
            [(v * scale).astype(np.float32).astype(float) for v in (z, north, east)],
        )


def test_ar_aic_legacy_matches_obspy():
    """The legacy picker reproduces ar_pick; the fixed picker (memcof's model,
    no sign gate) still finds P and S, though not measurably closer to
    synthetic truth (see PORTING.md)."""
    for p, s, (z, north, east) in _ar_cases(20):
        tp, ts = ref.ar_aic(z, north, east, RATE)
        given = [z], [north], [east], np.array([RATE])
        legacy, fixed = _pick.ar_aic(*given, legacy=True), _pick.ar_aic(*given)
        assert abs(legacy["p"][0] - round(tp * RATE)) <= 1
        assert abs(legacy["s"][0] - round(ts * RATE)) <= 1
        assert abs(fixed["p"][0] - p) <= 30 and abs(fixed["s"][0] - s) <= 100


def test_the_public_legacy_ar_aic_is_obspys():
    """`seis.pick.legacy.ar_aic()` gives the times of ar_pick, which here are
    1 to 5 samples off those of `seis.pick.ar_aic()`."""
    for seed in range(4):
        stream = station_stream(seed)
        want = ref.ar_aic(*(t.data for t in stream), RATE)
        picks = ap.legacy.ar_aic(stream)
        times = picks["time"].to_numpy() - np.datetime64(T0.datetime)
        assert picks["phase_hint"].tolist() == ["P", "S"]
        assert np.allclose(times / np.timedelta64(1, "s"), want, atol=1.01 / RATE)
        assert not picks["time"].equals(ap.ar_aic(stream)["time"])


def test_baer_time_is_obspys_one_based_sample_converted():
    """ObsPy's pk_baer returns a 1-based sample number p; the pick time is
    (p - 1) / df after the first sample, which seis.pick.baer reports."""
    from obspy import Stream
    from pick_helpers import trace

    x = onset_signal(3, n=6000, at=3000, amp=20.0).astype(np.float32).astype(float)
    p, _ = ref.baer(x, RATE)[:2]
    df = ap.baer(Stream([trace("HHZ", x)]))
    expected = (T0 + (p - 1) / RATE).ns
    assert df["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64).tolist() == [
        expected
    ]
