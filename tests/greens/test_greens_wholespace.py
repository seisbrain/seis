"""The whole-space store against the closed form, evaluated directly."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import obspy
import pytest
from greens_helpers import (
    MEDIUM,
    boxcar,
    closed_form,
    seismograms_arrays,
    small_store,
    stations,
    step_samples,
    tensor_ned,
    triangle,
)
from obspy.signal.rotate import rotate_ne_rt
from scipy.signal import butter, sosfiltfilt
from shared import run_with_threads

from seis import greens
from seis.test import assert_runs_on_seis_pool
from seis.warnings import RiskySettingWarning

RNG = np.random.default_rng(20261217)


def _zne(ned: np.ndarray) -> np.ndarray:
    return np.array([-ned[2], ned[0], ned[1]])


def _node_rows(store, n=6):
    """Random rows near the nodes of a store, the nodes they snap to."""
    sd = RNG.choice(store[0].get_array("source_depth"), n)
    d = RNG.choice(store[0].get_array("distance"), n)
    jitter = RNG.uniform(-200, 200, n)
    top = store[0].get_array("distance")[-1]
    return sd, np.clip(d + jitter, 0, top), d, RNG.uniform(0, 360, n)


def _assert_close(got, want, rtol=1e-6):
    scale = np.abs(want).max()
    np.testing.assert_allclose(got, want, rtol=0, atol=rtol * scale)


@pytest.mark.parametrize("kind", ["moment", "force", "both"])
def test_store_matches_the_closed_form(kind):
    store = small_store(sampling_rate=40.0)
    sd, d, node_d, az = _node_rows(store)
    m = RNG.normal(size=(6, 6)) * 1e15 if kind != "force" else None
    f = RNG.normal(size=(6, 3)) * 1e10 if kind != "moment" else None
    out = seismograms_arrays(
        store,
        source_depth=sd,
        receiver_depth=0.0,
        distance=d,
        azimuth=az,
        moment_tensor=m,
        force=f,
        interpolation="nearest",
    )
    dt = 1 / out["sampling_rate"]
    assert dt == 1 / 40.0
    for i in range(len(sd)):
        n = out["n"][i]
        times = out["start"][i] + np.arange(n) * dt
        a = np.radians(az[i])
        offset = [node_d[i] * np.cos(a), node_d[i] * np.sin(a), 0.0 - sd[i]]
        ned = closed_form(
            offset,
            times,
            step_samples(dt),
            moment=None if m is None else tensor_ned(m[i]),
            force=None if f is None else [f[i, 1], f[i, 0], -f[i, 2]],
        )
        _assert_close(out["data"][i, :, :n], _zne(ned))


def test_geographic_stations_and_rotation():
    store = small_store(sampling_rate=40.0, distances=np.arange(0.0, 6001.0, 500.0))
    t = obspy.UTCDateTime(2021, 5, 6, 7, 8, 9)
    mt = RNG.normal(size=6) * 1e15
    src = greens.source(10.0, 20.0, 3000.0, t, moment_tensor=mt)
    sta = stations([10.02, 10.0, 9.98], [20.0, 20.03, 20.01])
    nearest = {"interpolation": "nearest"}
    st = greens.seismograms(store, src, sta, settings=nearest)
    rt = greens.seismograms(store, src, sta, settings=nearest, components="ZRT")
    from seis.core.geo import gps2dist_azimuth

    dist, az, baz = gps2dist_azimuth(10.0, 20.0, sta["latitude"], sta["longitude"])
    assert len(st) == len(rt) == 3
    for i in range(3):
        z, n, e = st[i].data
        assert st[i].get_array("channel").tolist() == ["XXZ", "XXN", "XXE"]
        node = 500.0 * np.round(dist[i] / 500.0)
        a = np.radians(az[i])
        time = st[i].get_coord("time")
        dt = float(time.step_exact)
        start = (time.values[0] - np.datetime64(t.ns, "ns")) / np.timedelta64(1, "s")
        times = start + np.arange(len(z)) * dt
        ned = closed_form(
            [node * np.cos(a), node * np.sin(a), -3000.0],
            times,
            step_samples(dt),
            moment=tensor_ned(mt),
        )
        # R points along the back azimuth + 180, within 0.0053° (9.2e-5) of
        # the azimuth, and a trace's start is rounded to the microsecond
        # (2e-5 of a sample).
        _assert_close(np.array([z, n, e]), _zne(ned), rtol=1.2e-4)
        r, tt = rotate_ne_rt(n, e, baz[i])
        _assert_close(rt[i].data[1], r, rtol=1e-9)
        _assert_close(rt[i].data[2], tt, rtol=1e-9)
        assert rt[i].get_array("channel").tolist() == ["XXZ", "XXR", "XXT"]


def _low_pass(x, dt, corner):
    sos = butter(4, corner, fs=1 / dt, output="sos")
    pad = round(2.0 / dt)
    x = np.pad(x, ((0, 0), (pad, pad)), mode="edge")
    return sosfiltfilt(sos, x, axis=1)[:, pad:-pad]


@pytest.mark.parametrize(
    ("name", "duration", "quantity", "worst"),
    [
        ("triangle", 0.2, "displacement", 0.02),
        ("triangle", 1.0, "displacement", 0.005),
        ("boxcar", 0.5, "displacement", 0.02),
        ("triangle", 0.2, "velocity", 0.05),
        ("triangle", 1.0, "velocity", 0.025),
    ],
)
def test_finite_sources_match_the_closed_form(name, duration, quantity, worst):
    """Seismograms of finite sources, low-passed at the store's default
    ``frequency_max``, against the exact solution, wherever S falls between
    two samples: level with the source, S is 50 to 51 samples after P. (The
    samples of the store and the source's weights attenuate by sinc³(0.1),
    4.8 %, at ``frequency_max``; with S on the nearest sample the errors were
    up to 10 % for displacement and 20 % for velocity.)"""
    rate = 50.0
    dt = 1 / rate
    per_metre = 1 / MEDIUM["velocity_s"] - 1 / MEDIUM["velocity_p"]
    history = {"triangle": triangle, "boxcar": boxcar}[name](duration)
    mt = [0.2e15, -0.3e15, 0.1e15, 0.5e15, -0.4e15, 1e15]
    distances = (50 + np.arange(10) / 10) * dt / per_metre
    store = greens.wholespace.compute(
        **MEDIUM,
        source_depths=[0.0],
        distances=distances,
        sampling_rate=rate,
        components=greens.MOMENT_COMPONENTS,
    )
    out = seismograms_arrays(
        store,
        source_depth=0.0,
        receiver_depth=0.0,
        distance=distances,
        azimuth=35.0,
        moment_tensor=mt,
        source_time_function=name,
        duration=duration,
        quantity=quantity,
        interpolation="nearest",
    )
    fine = 20
    azimuth = np.radians(35.0)
    errors = []
    for i, distance in enumerate(distances):
        n = out["n"][i]
        # From 1 s before the trace to 1 s after it.
        more = round(rate)
        times = out["start"][i] + dt / fine * (
            np.arange((n + 2 * more) * fine) - more * fine
        )
        ned = closed_form(
            [distance * np.cos(azimuth), distance * np.sin(azimuth), 0.0],
            times,
            history,
            moment=tensor_ned(mt),
            derivative=int(quantity == "velocity"),
        )
        want = _low_pass(_zne(ned), dt / fine, rate / 10)
        want = want[:, more * fine : (more + n) * fine : fine]
        got = _low_pass(out["data"][i, :, :n], dt, rate / 10)
        errors.append(np.abs(got - want).max() / np.abs(want).max())
    assert max(errors) < worst, errors


def test_velocity_and_acceleration_of_a_step():
    store = small_store()
    args = {
        "source_depth": 3500.0,
        "receiver_depth": 0.0,
        "distance": 1500.0,
        "azimuth": 33.0,
        "moment_tensor": [1e15, 2e15, -3e15, 0.5e15, 0.0, 1e15],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RiskySettingWarning)
        d = seismograms_arrays(store, **args)
        v = seismograms_arrays(store, **args, quantity="velocity")
        a = seismograms_arrays(store, **args, quantity="acceleration")
    dt = 1 / d["sampling_rate"]
    n = d["n"][0]
    # The trace is 0 before its first sample and static after its last.
    u = np.pad(d["data"][0, :, :n], ((0, 0), (1, 0)))
    u = np.pad(u, ((0, 0), (0, 1)), mode="edge")
    tiny = 1e-12 * np.abs(a["data"]).max()
    for out, want in (
        (v, (u[:, 2:] - u[:, :-2]) / (2 * dt)),
        (a, (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dt**2),
    ):
        np.testing.assert_array_equal(out["start"], d["start"])
        assert out["n"][0] == n
        np.testing.assert_allclose(out["data"][0, :, :n], want, atol=tiny)


def _triangle_weights(duration, dt, n):
    """The growth of a unit triangle's moment over each sample's interval."""

    def cumulative(t):
        x = np.clip(t / duration, 0, 1)
        return np.where(x <= 0.5, 2 * x**2, 1 - 2 * (1 - x) ** 2)

    edges = (np.arange(n) + 0.5) * dt
    return np.diff(np.concatenate([[0.0], cumulative(edges)]))


def test_source_time_function_is_a_convolution():
    store = small_store()
    mt = [1e15, -1e15, 0.0, 0.0, 2e15, 0.0]
    rows = {
        "source_depth": 3000.0,
        "receiver_depth": 0.0,
        "distance": 2000.0,
        "azimuth": 70.0,
        "moment_tensor": mt,
        "interpolation": "nearest",
    }
    step = seismograms_arrays(store, **rows)
    tri = seismograms_arrays(
        store, **rows, source_time_function="triangle", duration=0.5
    )
    dt = 1 / step["sampling_rate"]
    w = _triangle_weights(0.5, dt, 30)
    n, m = step["n"][0], tri["n"][0]
    last = step["data"][0, :, n - 1 : n]
    x = np.concatenate([step["data"][0, :, :n], np.repeat(last, m, 1)], 1)
    want = np.array([np.convolve(c, w)[:m] for c in x])
    _assert_close(tri["data"][0, :, :m], want, rtol=1e-12)
    # The static displacement is kept.
    np.testing.assert_allclose(tri["data"][0, :, -1], step["data"][0, :, n - 1])


def test_polarity_matches_obspy_farfield():
    from obspy.imaging.source import farfield

    store = greens.wholespace.compute(
        **MEDIUM,
        source_depths=[10000.0],
        distances=[30000.0],
        sampling_rate=500.0,
        components=greens.MOMENT_COMPONENTS,
    )
    for _ in range(5):
        mt = RNG.normal(size=6)
        az = RNG.uniform(0, 360)
        out = seismograms_arrays(
            store,
            source_depth=10000.0,
            receiver_depth=0.0,
            distance=30000.0,
            azimuth=az,
            moment_tensor=mt,
        )
        z, n, e = out["data"][0, :, 2]  # the P impulse's sample
        r = np.hypot(30000.0, 10000.0)
        a = np.radians(az)
        ray = np.array([10000.0, -30000.0 * np.cos(a), 30000.0 * np.sin(a)]) / r
        p = farfield(np.array(mt), ray[:, None], "P")[:, 0]  # up, south, east
        got = np.array([z, -n, e])
        assert got @ p / np.linalg.norm(got) / np.linalg.norm(p) > 0.999


def test_mixed_rate_store_matches_a_single_rate_store():
    distances = np.arange(0.0, 4001.0, 500.0)
    single = small_store(distances=distances, sampling_rate=100.0)
    mixed = small_store(
        distances=distances, sampling_rate=[(0.0, 100.0), (2000.0, 50.0)]
    )
    assert len(mixed) == 2
    args = {
        "source_depth": 3000.0,
        "receiver_depth": 0.0,
        "distance": [1000.0, 3000.0],
        "azimuth": [10.0, 200.0],
        "moment_tensor": [1e15, -2e15, 1e15, 0.0, 3e15, -1e15],
        "source_time_function": "triangle",
        "duration": 1.0,
        "sampling_rate": 50.0,
        "interpolation": "nearest",
    }
    a = seismograms_arrays(single, **args)
    b = seismograms_arrays(mixed, **args)
    # Means at 100 Hz resampled to 50 Hz, against means at 50 Hz
    # (every trace of the mixed store starts two 50 Hz samples before its
    # P time, one sample earlier than the single store's): after a 1 s
    # triangle (the discretizations differ by O((dt / duration)²)) both are
    # within 0.5% of the peak.
    dt = 1 / 50.0
    for i in range(2):
        shift = round((a["start"][i] - b["start"][i]) / dt)
        assert shift == 1
        assert abs(a["start"][i] - b["start"][i] - shift * dt) < 1e-9
        got = b["data"][i, :, shift : shift + a["n"][i]]
        _assert_close(got, a["data"][i, :, : got.shape[1]], rtol=5e-3)
    # Traces of several rates need one; those of one rate keep it.
    args["sampling_rate"] = None
    with pytest.raises(
        ValueError, match=r"has 100 and 50 Hz.*such as sampling_rate=50"
    ):
        seismograms_arrays(mixed, **args)
    near = {**args, "distance": 1000.0, "azimuth": 10.0}
    assert seismograms_arrays(mixed, **near)["sampling_rate"] == 100.0


def test_sources_sum():
    store = small_store()
    t = obspy.UTCDateTime(2020, 1, 1)
    s1 = greens.source(0.0, 0.0, 3000.0, t, moment_tensor=[1e15, 0, -1e15, 0, 0, 0])
    # One position and depth, so the contributions share whole samples.
    s2 = greens.source(0.0, 0.0, 3000.0, t + 0.06, force=[1e9, 0.0, -2e9])
    sta = stations([0.0], [0.03])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RiskySettingWarning)
        both, one, two = (
            greens.seismograms(store, s, sta)[0] for s in ([s1, s2], s1, s2)
        )
    residual = np.array(both.data)
    start, npts = both.get_array("time")[0], both.shape[1]
    for part in (one, two):
        time = part.get_coord("time")
        offset = round((time.values[0] - start) / time.step)
        x = np.repeat(part.data[:, -1:], npts, axis=1)
        x[:, :offset] = 0.0
        x[:, offset : offset + len(time)] = part.data[:, : npts - offset]
        residual -= x
    for c in range(3):
        np.testing.assert_allclose(
            residual[c], 0.0, atol=1e-9 * np.abs(both.data[c]).max()
        )


def test_basis_seismograms_combine_to_seismograms():
    store = small_store()
    t = obspy.UTCDateTime(2020, 1, 1)
    mt = RNG.normal(size=6) * 1e15
    src = greens.source(0.0, 0.0, 3500.0, t, moment_tensor=mt, force=[1e9, 2e9, 3e9])
    sta = stations([0.01, -0.01], [0.0, 0.02])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RiskySettingWarning)
        g = greens.basis_seismograms(store, src, sta, components="ZRT")
        st = greens.seismograms(store, src, sta, components="ZRT")
    assert g.dims == ("station", "component", "element", "time")
    assert g.get_array("element").tolist() == [
        "Mrr",
        "Mtt",
        "Mpp",
        "Mrt",
        "Mrp",
        "Mtp",
        "Fe",
        "Fn",
        "Fz",
    ]
    m = np.concatenate([mt, [1e9, 2e9, 3e9]])
    syn = np.einsum("scet,e->sct", g.data, m)
    for i in range(2):
        start = t + float(g.get_array("t0")[i])
        assert st[i].get_array("time")[0] == np.datetime64(start.ns, "ns")
        for x, y in zip(syn[i], st[i].data, strict=True):
            np.testing.assert_allclose(x[: len(y)], y, atol=1e-9 * np.abs(y).max())
    one = greens.basis_seismograms(
        store,
        (0.0, 0.0, 3000.0),
        sta,
        elements=["Mrr"],
        settings={"interpolation": "nearest"},
    )
    assert one.shape[:3] == (2, 3, 1)
    assert one.attrs["origin_time"].startswith("1970")


def test_point_traces_are_the_stored_traces():
    store = small_store()
    at = store.traces(source_depth=3900.0, distance=2100.0)
    block = store[0].select(source_depth=(4000.0, 4000.0), distance=(2000.0, 2000.0))
    assert at.dims == ("channel", "time")
    assert (at.get_array("channel") == block.get_array("component")).all()
    np.testing.assert_array_equal(at.data, block.data[0, 0, 0])
    zss = at.select(channel="ZSS")
    np.testing.assert_array_equal(zss.data, block.select(component="ZSS").data[0, 0, 0])
    start = obspy.UTCDateTime(0) + block.get_array("t0").item()
    assert at.get_array("time")[0] == np.datetime64(start.ns, "ns")
    lin = store.traces(
        source_depth=3500.0, distance=2000.0, interpolation="linear", sampling_rate=25.0
    )
    assert 1 / lin.get_coord("time").step_exact == 25


def test_thread_count_does_not_change_results():
    script = """
import pickle, sys, warnings
import numpy as np
from greens_helpers import seismograms_arrays
from seis import greens
warnings.simplefilter("ignore")
store = greens.wholespace.compute(
    velocity_p=6000.0, velocity_s=3464.0, density=2700.0,
    source_depths=[3000.0, 4000.0], distances=np.arange(0.0, 5001.0, 250.0),
    sampling_rate=[(0.0, 80.0), (2500.0, 40.0)])
rng = np.random.default_rng(3)
n = 200
out = seismograms_arrays(store, source_depth=rng.uniform(3000, 4000, n),
    receiver_depth=0.0, distance=rng.uniform(0, 5000, n),
    azimuth=rng.uniform(0, 360, n), moment_tensor=rng.normal(size=(n, 6)),
    group=np.arange(n) % 7, sampling_rate=40.0)
sys.stdout.buffer.write(pickle.dumps({k: out[k] for k in ("data", "start", "n")}))
"""
    run_with_threads(script, threads=("1", "4", None), path=[Path(__file__).parent])


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "from seis import greens\n"
        "s = greens.wholespace.compute(velocity_p=6000.0, velocity_s=3464.0,"
        " density=2700.0,"
        " source_depths=[3000.0], distances=np.arange(0.0, 3000.0, 100.0),"
        " sampling_rate=50.0)\n"
        "import pandas as pd\n"
        "at = pd.DataFrame({'network': 'XX', 'elevation': 0.0,"
        " 'station': [f'S{i}' for i in range(50)],"
        " 'latitude': 0.0, 'longitude': np.linspace(0, 0.026, 50)})\n"
        "greens.seismograms(s, greens.source(0.0, 0.0, 3000.0, 0.0,"
        " moment_tensor=[1.0] * 6), at, sampling_rate=20.0)\n",
        threads=3,
    )
