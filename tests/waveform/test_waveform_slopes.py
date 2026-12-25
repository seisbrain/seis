"""`seis.waveform.local_slopes()` against made-up records of known slopes and
a scan written out in numpy (there is no original program)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from seis._seis import slopes as _slopes
from shared import run_with_threads

import seis
import seis.waveform as wf

DX, DT = 10.0, 1e-3
RANGE = (-3e-4, 3e-4)
#: The windows of the tests, and the samples at each end without a slope: half
#: a window, and those by which 3e-4 s/m moves the channel 40 m away.
WINDOW = {"distance": 80.0, "time": 0.02}
MARGIN = 10 + 12


def source(t):
    """Wavelets of 50 Hz every 60 ms, their times and sizes scattered."""
    out = np.zeros_like(t)
    for k in range(-20, 40):
        x = (np.pi * 50.0 * (t - 0.06 * k - 0.007 * np.sin(1.7 * k))) ** 2
        out += (1.0 + 0.5 * np.cos(2.3 * k)) * (1.0 - 2.0 * x) * np.exp(-x)
    return out


def plane(slope, channels=30, samples=400, noise=0.0):
    """Arrivals of one slope (s/m), and white noise of a size of theirs."""
    x, t = np.arange(channels)[:, None] * DX, np.arange(samples) * DT
    data = source(t - slope * x)
    rng = np.random.default_rng(3)
    return data + noise * data.std() * rng.normal(size=data.shape)


def as_patch(data, step=DX, **attrs):
    distance = seis.get_coord(start=0.0, step=step, shape=len(data), units="m")
    time = seis.get_coord(
        start=np.datetime64("2024-01-01"), step=DT, shape=data.shape[1]
    )
    coords = {"distance": distance, "time": time}
    return seis.Patch(data, coords, ("distance", "time"), attrs)


def scan(data, slopes, channels=9, samples=21):
    """The scan in numpy: each window lined up with `numpy.interp`, for the
    semblance of every slope (slope, channel, sample); NaN where a window is
    not whole for all of them."""
    n, nt = data.shape
    half, wide, t = channels // 2, samples // 2, np.arange(nt)
    lined = np.full((len(slopes), channels, n, nt), np.nan)
    for i, p in enumerate(slopes):
        for k in range(-half, half + 1):
            for c in range(max(0, -k), min(n, n - k)):
                at = np.round(t + p * k * DX / DT, 6)
                x = np.interp(at, t, data[c + k])
                lined[i, k + half, c] = np.where((at >= 0) & (at <= nt - 1), x, np.nan)
    there = np.isfinite(lined)
    count = there.sum(axis=1)
    filled = np.where(there, lined, 0.0)
    enough = 2 * count > channels
    rows = np.stack([filled.sum(1) ** 2, count * (filled**2).sum(1), enough]) * enough
    windows = np.lib.stride_tricks.sliding_window_view(rows, samples, axis=-1).sum(-1)
    with np.errstate(invalid="ignore"):
        inner = np.where(
            (2 * windows[2] > samples).all(axis=0),
            windows[0] / windows[1],
            np.nan,
        )
    out = np.full((len(slopes), n, nt), np.nan)
    out[..., wide : nt - wide] = inner
    out[..., :MARGIN] = out[..., nt - MARGIN :] = np.nan
    return out


# ------------------------------------------------------------------ results


@pytest.mark.parametrize("slope", [-2.61e-4, -0.33e-4, 0.0, 1.27e-4])
def test_known_slopes(slope):
    slopes, semblance = wf.local_slopes(as_patch(plane(slope)), *RANGE, **WINDOW)
    inner = np.s_[:, MARGIN:-MARGIN]
    # a fifth of the 2.5e-5 between two slopes of the scan
    np.testing.assert_allclose(slopes.data[inner], slope, atol=5e-6)
    assert semblance.data[inner].min() > 0.9
    # as much noise as signal: the median is within the step of the scan
    noisy = as_patch(plane(slope, noise=1.0))
    slopes, semblance = wf.local_slopes(noisy, *RANGE, **WINDOW)
    error = np.abs(slopes.data[inner] - slope)
    assert np.median(error[semblance.data[inner] > 0.5]) < 2.5e-5


@pytest.mark.parametrize("shift", [1.0, 2.0, 1.5, 1.85, -0.6])
def test_filtered_records_do_not_lean_towards_half_samples(shift):
    # (interpolation weakens white noise most halfway between two samples, so
    # without the filter the median error is up to 0.19 and the mean 0.10)
    channel, sample = np.arange(60), np.arange(1000)
    at = 500 + shift * channel  # (samples)
    t = (sample - at[:, None]) * 2e-3
    arrival = np.exp(-((t / 0.03) ** 2)) * np.cos(2 * np.pi * 15.0 * t)
    inner = channel[6:-6]
    errors = []
    for seed in range(6):
        noise = np.random.default_rng(seed).normal(scale=0.2, size=t.shape)
        patch = seis.Patch.from_timeseries(
            arrival + noise, start="2024-01-01", step=2e-3, distance=channel * DX
        ).pass_filter(time=(5.0, 30.0))
        slopes, _ = wf.local_slopes(patch, -1e-3, 1e-3, distance=90.0, time=0.06)
        found = slopes.data[inner, np.round(at[inner]).astype(int)]
        errors.append(found * DX / 2e-3 - shift)
    assert np.median(np.abs(errors)) < 0.045
    assert abs(np.mean(errors)) < 0.02


def test_the_scan_in_numpy_gives_the_same():
    data = plane(1.27e-4, channels=14, samples=120, noise=1.0)
    data[5, 60:] = np.nan
    tried = np.linspace(*RANGE, 25)  # (12 samples at 40 m to either side)
    each = scan(data, tried)
    slopes, semblance = wf.local_slopes(as_patch(data), *RANGE, **WINDOW)
    best = np.argmax(np.where(np.isfinite(each), each, -1.0), axis=0)
    there, ends = np.isfinite(each).any(axis=0), np.isin(best, (0, len(tried) - 1))
    assert 0.3 < there.mean() < 0.7  # (44 of 120 samples, and what is missing)
    assert (there & ends).any()  # (which are no result)
    ok = there & ~ends
    np.testing.assert_array_equal(np.isfinite(slopes.data), ok)
    np.testing.assert_array_equal(np.isfinite(semblance.data), ok)
    np.testing.assert_allclose(semblance.data[ok], each.max(axis=0)[ok], atol=1e-6)
    # the parabola moves the slope by half a step at most
    off = (slopes.data - tried[best])[ok] / (tried[1] - tried[0])
    assert 0.4 < np.abs(off).max() <= 0.5 + 1e-9
    left, top, right = (each[(best[ok] + i, *np.nonzero(ok))] for i in (-1, 0, 1))
    summit = 0.5 * (left - right) / (left - 2 * top + right)
    np.testing.assert_allclose(off, summit, atol=1e-6)


def test_the_end_of_the_range_is_no_measurement():
    """An arrival steeper than the range has no slope, one within it has its
    own."""
    patch = as_patch(plane(3.4e-4, samples=600))
    for out in wf.local_slopes(patch, *RANGE, **WINDOW):
        assert np.isnan(out.data).all()
    slopes, semblance = wf.local_slopes(patch, *np.multiply(RANGE, 1.5), **WINDOW)
    np.testing.assert_allclose(slopes.data[:, 100:-100], 3.4e-4, atol=5e-6)
    assert semblance.data[:, 100:-100].min() > 0.9


def test_arrivals_of_more_than_half_a_period_between_channels():
    # 50 Hz over 10 m: half a period is 1e-3 s/m. A range that holds the true
    # slope and not the one a period less finds it.
    slope = 1.5e-3
    patch = as_patch(plane(slope, samples=600))
    inside, _ = wf.local_slopes(patch, 1e-3, 2e-3, **WINDOW)
    np.testing.assert_allclose(inside.data[:, 100:-100], slope, atol=5e-6)


def test_missing_channels_and_silence():
    slope = 1.27e-4
    data = plane(slope)
    data[12] = np.nan
    data[:, 250:] = 0.0
    slopes, semblance = wf.local_slopes(as_patch(data), *RANGE, **WINDOW)
    assert (np.isnan(slopes.data) == np.isnan(semblance.data)).all()
    found = np.isfinite(slopes.data)
    assert not found[:, :MARGIN].any() and not found[:, 250 + MARGIN :].any()
    # the missing channel has the slope of the eight around it
    np.testing.assert_allclose(slopes.data[:, MARGIN:200], slope, atol=5e-6)
    # and with five of nine missing there is none
    data[13:17] = np.nan
    slopes, _ = wf.local_slopes(as_patch(data), *RANGE, **WINDOW)
    none = np.isnan(slopes.data[:, 100])
    assert np.flatnonzero(none).tolist() == list(range(12, 17))


# -------------------------------------------------------- patches and units


def test_the_results_are_patches_like_the_input():
    patch = as_patch(plane(1e-4), data_units="m/s", data_type="velocity", station="DAS")
    before = patch.data.copy()
    slopes, semblance = wf.local_slopes(patch, *RANGE, **WINDOW)
    for out, units in ((slopes, "s/m"), (semblance, None)):
        assert out.dims == patch.dims and out.data.dtype == np.float64
        assert dict(out.coords) == dict(patch.coords)
        assert out.attrs.get("data_units") == units
        assert not out.attrs.get("data_type")
        assert out.attrs["station"] == "DAS"
    np.testing.assert_array_equal(patch.data, before)
    # time first in memory too, and float32 or whole numbers
    coords = dict(patch.coords)
    by_time = seis.Patch(patch.data.T.copy(), coords, ("time", "distance"))
    np.testing.assert_array_equal(
        wf.local_slopes(by_time, *RANGE, **WINDOW)[0].data.T, slopes.data
    )
    turned = wf.local_slopes(patch.transpose("time", "distance"), *RANGE, **WINDOW)
    for a, b in zip(turned, (slopes, semblance), strict=True):
        assert a.dims == ("time", "distance")
        np.testing.assert_array_equal(a.data.T, b.data)
    whole = np.round(patch.data * 1e6)
    a, b = (
        wf.local_slopes(as_patch(whole.astype(kind)), *RANGE, **WINDOW)[0].data
        for kind in (np.int32, np.float64)
    )
    np.testing.assert_array_equal(a, b)


def test_parts_that_overlap_have_all_the_slopes():
    # (the overlap of the docstring: the window, and twice 12 samples)
    patch = as_patch(plane(1e-4, samples=1000))
    parts = seis.spool(patch).chunk(time=0.2, overlap=0.02 + 2 * 0.012)
    slopes, _ = wf.local_slopes(parts, *RANGE, **WINDOW)
    whole, _ = wf.local_slopes(patch, *RANGE, **WINDOW)
    at = {t: k for k, t in enumerate(patch.get_array("time").tolist())}
    joined = np.full(patch.shape, np.nan)
    for part in slopes:
        found = np.isfinite(part.data[0])
        columns = np.array([at[t] for t in part.get_array("time").tolist()])
        joined[:, columns[found]] = part.data[:, found]
    last = np.flatnonzero(np.isfinite(joined[0]))[-1]
    np.testing.assert_allclose(joined[:, :last], whole.data[:, :last], atol=1e-12)
    assert last > 800


@pytest.mark.parametrize(
    ("data", "limits", "match"),
    [
        (plane(0.0), (3e-4, -3e-4), "slope_max"),
        (plane(0.0), (-1.0, 1.0), "the number of slopes"),
        (plane(0.0, samples=40), RANGE, "the record"),
        (plane(0.0).astype(complex), RANGE, "samples of complex128"),
    ],
)
def test_what_is_refused_is_not_read(monkeypatch, data, limits, match):
    patch = as_patch(data)

    def read(self):
        raise AssertionError("the samples were read")

    monkeypatch.setattr(seis.Patch, "data", property(read))
    with pytest.raises(ValueError, match=match):
        wf.local_slopes(patch, *limits, **WINDOW)


def test_a_spool_gives_two_spools():
    patches = [as_patch(plane(p)) for p in (1e-4, -1e-4)]
    found = wf.local_slopes(seis.Spool(patches), *RANGE, **WINDOW)
    each = [wf.local_slopes(patch, *RANGE, **WINDOW) for patch in patches]
    for spool, of in zip(found, zip(*each, strict=True), strict=True):
        assert isinstance(spool, seis.Spool) and len(spool) == 2
        for a, b in zip(spool, of, strict=True):
            np.testing.assert_array_equal(a.data, b.data)


def test_distances_that_fall_and_other_units():
    data = plane(1e-4)
    slopes, _ = wf.local_slopes(as_patch(data), *RANGE, **WINDOW)
    falling = wf.local_slopes(as_patch(data[::-1], step=-DX), *RANGE, **WINDOW)
    np.testing.assert_allclose(falling[0].data[::-1], slopes.data, atol=1e-12)
    coords = {
        "distance": seis.get_coord(start=0.0, step=0.01, shape=30, units="km"),
        "time": seis.get_coord(start=0.0, step=DT, shape=400, units="s"),
    }
    km = seis.Patch(data, coords, ("distance", "time"))
    for window in (
        {"distance": 0.08, "time": 0.02},
        {"distance": (80, "m"), "time": (20, "ms")},
    ):
        out = wf.local_slopes(km, *RANGE, **window)
        np.testing.assert_allclose(out[0].data, slopes.data, atol=1e-12)
    coords["time"] = seis.get_coord(start=0.0, step=1.0, shape=400, units="ms")
    ms = seis.Patch(data, coords, ("distance", "time"))
    out = wf.local_slopes(ms, *RANGE, distance=0.08, time=20)
    np.testing.assert_allclose(out[0].data, slopes.data, atol=1e-12)
    # without units: metres
    coords["distance"] = seis.get_coord(start=0.0, step=DX, shape=30)
    del coords["time"]
    coords["time"] = as_patch(data).get_coord("time")
    bare = seis.Patch(data, coords, ("distance", "time"))
    out = wf.local_slopes(bare, *RANGE, **WINDOW)
    np.testing.assert_allclose(out[0].data, slopes.data, atol=1e-12)


def test_windows_in_samples_and_rounded_up():
    patch = as_patch(plane(1e-4, noise=1.0))
    by_length = wf.local_slopes(patch, *RANGE, **WINDOW)  # 8 and 20 steps
    counted = wf.local_slopes(patch, *RANGE, samples=True, distance=9, time=21)
    np.testing.assert_array_equal(by_length[0].data, counted[0].data)
    longer = wf.local_slopes(patch, *RANGE, samples=True, distance=9, time=23)
    assert not np.array_equal(longer[0].data, counted[0].data, equal_nan=True)
    # 0.071 / 0.001 is a rounding error above 71
    a = wf.local_slopes(patch, *RANGE, distance=80.0, time=0.071)
    b = wf.local_slopes(patch, *RANGE, samples=True, distance=9, time=71)
    np.testing.assert_array_equal(a[0].data, b[0].data)


# ------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"distance": 80.0}, "local_slopes: give the window along distance and time"),
        ({**WINDOW, "depth": 1.0}, "local_slopes: give the window"),
        ({**WINDOW, "samples": True}, "distance: 80.0 is not an odd number"),
        ({"distance": 8, "time": 21, "samples": True}, "distance: 8 is not an odd"),
        ({"distance": 1, "time": 21, "samples": True}, "distance: a window of 1 is"),
        ({**WINDOW, "distance": 500.0}, "distance: a window of 500.0 is 51 samples"),
        ({**WINDOW, "time": -1.0}, "time: -1.0 is not the length"),
        ({**WINDOW, "time": 1e308}, "time: 1e\\+308 is not the length"),
        ({**WINDOW, "time": np.nan}, "time: nan is not the length"),
        ({**WINDOW, "time": "long"}, "time: 'long' is not the length"),
        ({**WINDOW, "time": (1.0, "m")}, "time: a window in m, not in s"),
        ({**WINDOW, "slope_min": 3e-4}, "slope_max: must be above slope_min"),
        ({**WINDOW, "slope_min": np.nan}, "slope_min: must be finite"),
        ({**WINDOW, "slope_max": 1.0}, "the number of slopes: must be at most 10000"),
        ({**WINDOW, "slope_max": 5e-3}, "the record: must have more than 420 samples"),
    ],
)
def test_bad_arguments(given, message):
    given = {"slope_min": RANGE[0], "slope_max": RANGE[1], **given}
    with pytest.raises(ValueError, match=message):
        wf.local_slopes(as_patch(plane(0.0)), **given)


def test_bad_patches():
    data = plane(0.0)
    patch = as_patch(data)
    with pytest.raises(ValueError, match=r"dimensions are distance, ft_time, time"):
        wf.local_slopes(patch.stft(time=0.05), *RANGE, **WINDOW)
    with pytest.raises(ValueError, match=r"samples of complex128, not real"):
        wf.local_slopes(patch.hilbert("time"), *RANGE, **WINDOW)
    named = seis.Patch.from_timeseries(
        data, start="2024-01-01", step=DT, channel=[f"c{k}" for k in range(len(data))]
    )
    with pytest.raises(ValueError, match=r"its channel is not evenly spaced"):
        wf.local_slopes(named, *RANGE, channel=9, time=21, samples=True)
    time = patch.get_coord("time")
    coords = {"distance": seis.get_coord(np.arange(30) ** 2.0), "time": time}
    uneven = seis.Patch(data, coords, ("distance", "time"))
    with pytest.raises(ValueError, match=r"its distance is not evenly spaced"):
        wf.local_slopes(uneven, *RANGE, **WINDOW)
    coords["distance"] = seis.get_coord(start=0.0, step=1.0, shape=30, units="s")
    seconds = seis.Patch(data, coords, ("distance", "time"))
    with pytest.raises(ValueError, match=r"its distance is in s, not m"):
        wf.local_slopes(seconds, *RANGE, **WINDOW)


# -------------------------------------------------------------- the binding

SAMPLED = {"channel_step": DX, "sample_step": DT}
WINDOWS = {"window_channels": 9, "window_samples": 21}


def test_nothing_is_copied_and_the_limits_are_read_only():
    data = plane(0.0)
    for view in (
        data,
        data[::-1],
        data[:, ::-1],
        data[:, ::2],
        np.asfortranarray(data),
    ):
        out = _slopes.local_slopes(
            view, *RANGE, **SAMPLED, **WINDOWS, _debug_input_addresses=True
        )
        assert out["_input_addresses"] == {"data": view.ctypes.data}
        for name in ("slope", "semblance"):
            assert out[name].flags.owndata is False and out[name].base is not None
    bad = {**WINDOWS, "window_channels": -1}
    # one number read as 1e11 of them: refused before any work
    huge = np.broadcast_to(1.0, (1_000_000, 100_000))
    with pytest.raises(ValueError, match="the number of samples to line up"):
        _slopes.local_slopes(huge, *RANGE, **SAMPLED, **WINDOWS)
    with pytest.raises(ValueError, match="window_channels"):
        _slopes.local_slopes(data, *RANGE, **SAMPLED, **bad)
    with pytest.raises(ValueError, match="data: must have dtype float64"):
        _slopes.local_slopes(data.astype("f4"), *RANGE, **SAMPLED, **WINDOWS)


@settings(max_examples=100, deadline=None)
@given(
    shape=st.tuples(st.integers(0, 12), st.integers(0, 60)),
    values=st.lists(st.floats(width=32) | st.just(0.0), min_size=1, max_size=40),
    numbers=st.tuples(*[st.floats(-10, 10) | st.just(np.nan)] * 4),
    windows=st.tuples(st.integers(-2, 15), st.integers(-2, 40)),
)
def test_any_input_gives_an_error_or_slopes_in_the_range(
    shape, values, numbers, windows
):
    data = np.resize(np.array(values, dtype=float), shape)
    low, high, dx, dt = numbers
    try:
        out = _slopes.local_slopes(
            data,
            low,
            high,
            channel_step=dx,
            sample_step=dt,
            window_channels=windows[0],
            window_samples=windows[1],
        )
    except ValueError:
        return
    slope, semblance = out["slope"], out["semblance"]
    assert slope.shape == semblance.shape == shape
    ok = np.isfinite(slope)
    assert (ok == np.isfinite(semblance)).all()
    assert ((slope[ok] >= low) & (slope[ok] <= high)).all()
    assert ((semblance[ok] >= 0.0) & (semblance[ok] <= 1.0)).all()


def test_the_number_of_threads_does_not_matter():
    script = """
import pickle, sys
import numpy as np
from seis._seis import slopes
data = np.random.default_rng(0).normal(size=(40, 9000))
data[7, 2000:3000] = np.nan
out = slopes.local_slopes(
    data, -3e-4, 3e-4, channel_step=10.0, sample_step=1e-3,
    window_channels=9, window_samples=21,
)
sys.stdout.buffer.write(pickle.dumps({k: v.copy() for k, v in out.items()}))
"""
    out = run_with_threads(script, ("1", None))[0]
    assert np.isfinite(out["slope"]).mean() > 0.8  # (some are at the ends)
