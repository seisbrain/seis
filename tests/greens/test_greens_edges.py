"""Edge cases of seis.greens found in review: sampling ties, alignment
across rates, immutability, store ids, input shapes and clocks."""

from __future__ import annotations

import contextlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from greens_helpers import seismograms_arrays, small_store, stations
from obspy.core.event import Event, Origin

import seis
from seis import greens
from seis.greens import _store, _synth
from seis.greens._synth import basis_arrays
from seis.warnings import RiskySettingWarning, SeisWarning

M_ISO = [1e15, 1e15, 1e15, 0.0, 0.0, 0.0]


@contextlib.contextmanager
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        yield


def test_an_s_impulse_on_a_sample_edge_keeps_its_area():
    # ts = 2.1 s falls on an interval edge at 50 Hz: the TSS impulse is
    # split between two samples, not lost (nor doubled).
    medium = {"velocity_p": 6000.0, "velocity_s": 3000.0, "density": 2700.0}
    tie = greens.wholespace.compute(
        **medium,
        source_depths=[0.0],
        distances=[6300.0],
        sampling_rate=50,
        components=["TSS"],
    )
    off = greens.wholespace.compute(
        **medium,
        source_depths=[0.0],
        distances=[6300.001],
        sampling_rate=50,
        components=["TSS"],
    )
    a, b = tie[0].data.ravel(), off[0].data.ravel()
    # The near field adds a smooth part: compare the jumps' areas.
    jump = lambda x: np.abs(np.diff(x)).max()  # noqa: E731
    assert jump(a) > 0.4 * jump(b)
    np.testing.assert_allclose(a.sum(), b.sum(), rtol=1e-3)


def test_traces_at_different_rates_align_on_the_p_time():
    store = greens.wholespace.compute(
        velocity_p=6000.0,
        velocity_s=3000.0,
        density=2700.0,
        source_depths=[0.0],
        distances=[5999.0, 6001.0],
        sampling_rate=[(0.0, 100.0), (6000.0, 10.0)],
    )
    assert np.ptp(store.index["time_step"]) > 0
    with _quiet():
        out = seismograms_arrays(
            store,
            source_depth=0.0,
            receiver_depth=0.0,
            distance=6000.0,
            azimuth=0.0,
            sampling_rate=100.0,
            moment_tensor=M_ISO,
            quantity="velocity",
        )
    r = out["data"][0, 1, : out["n"][0]]
    peak = out["start"][0] + np.argmax(np.abs(r)) / 100.0
    assert abs(peak - 1.0) < 0.1


def test_rate_runs_do_not_interleave():
    rates = [(0.0, 50.0), (1500.0, 25.0), (2500.0, 50.0)]
    store = small_store(distances=[1000.0, 2000.0, 3000.0], sampling_rate=rates)
    assert len(store) == 3
    assert list(store.index["distance_min"]) == [1000.0, 2000.0, 3000.0]
    at = store.traces(source_depth=3000.0, distance=2000.0, sampling_rate=25.0)
    node = store[1].select(source_depth=(3000.0, 3000.0), distance=(2000.0, 2000.0))
    np.testing.assert_array_equal(at.data, node.data[0, 0, 0])


def test_stores_cannot_be_changed_through_their_parts():
    data = np.zeros((1, 1, 2, 2, 3), dtype=np.float32)
    t0 = np.zeros((1, 1, 2))
    block = _store.layered_block(
        data,
        source_depths=[1.0],
        receiver_depths=[0.0],
        distances=[0.0, 1.0],
        components=["ZEX", "REX"],
        dt=0.1,
        t0=t0,
        static=np.zeros((1, 1, 2, 2)),
        frequency_max=1.0,
        lead=0.0,
    )
    store = greens.Store([block], engine="x")
    data[...] = 7.0
    t0[...] = 9.0
    [b] = store
    assert not b.data.any() and not b.get_array("t0").any()
    for held in (b.data, b.get_array("t0"), b.get_array("static")):
        with pytest.raises(ValueError):
            held[...] = 1.0
    with pytest.raises(TypeError):
        b.attrs["engine"] = "changed"


def test_store_ids_see_the_whole_grid():
    medium = {"velocity_p": 6000.0, "velocity_s": 3000.0, "density": 2700.0}
    a = greens.wholespace.compute(
        **medium,
        source_depths=[100.0, 200.0, 500.0],
        distances=[6300.0],
        sampling_rate=50.0,
    )
    b = greens.wholespace.compute(
        **medium,
        source_depths=[100.0, 250.0, 500.0],
        distances=[6300.0],
        sampling_rate=50.0,
    )
    assert a.store_id != b.store_id
    assert a.index["grid_id"].iloc[0] != b.index["grid_id"].iloc[0]


def test_to_xarray_rejects_overlapping_blocks():
    store = small_store(distances=[100.0, 200.0, 300.0, 400.0])
    with pytest.raises(ValueError, match="overlap"):
        store.select(distance=[[100.0, 400.0], [100.0, 200.0]]).to_xarray()
    with pytest.raises(ValueError, match="overlap"):
        store.select(distance=[[100.0, 200.0], [200.0, 400.0]]).to_xarray()
    tiles = store.select(distance=[[100.0, 200.0], [300.0, 400.0]]).to_xarray()
    assert tiles.sizes["distance"] == 4


def test_blocks_need_explicit_coordinates():
    block = small_store()[0]
    coords = {n: (block.coords.dim_map[n], c) for n, c in block.coords.items()}
    bare = {n: c for n, c in coords.items() if n != "distance"}
    with pytest.raises(ValueError, match="no coordinate"):
        greens.Store(
            [seis.Patch(block.data, bare, block.dims, block.attrs)], engine="x"
        )
    coords["time"] = ("time", [0.0, 0.0, 0.1])
    uneven = seis.Patch(block.data[..., :3], coords, block.dims, block.attrs)
    with pytest.raises(ValueError, match="evenly"):
        greens.Store([uneven], engine="x")


def test_empty_selections():
    store = small_store()
    assert len(store.select(distance=np.empty((0, 2)))) == 0
    with pytest.raises(ValueError, match="sampling_rate"):
        store.traces(source_depth=3000.0, distance=0.0, sampling_rate=0.0)


def test_row_inputs_are_checked():
    store = small_store()
    args = {
        "source_depth": 3000.0,
        "receiver_depth": 0.0,
        "distance": 2000.0,
        "azimuth": 0.0,
    }
    # Rows of moment tensors at one geometry give one output each.
    with _quiet():
        out = seismograms_arrays(
            store,
            **args,
            moment_tensor=[M_ISO, [0, 0, 0, 1e15, 0, 0]],
            interpolation="nearest",
        )
    assert out["data"].shape[0] == 2
    # A source depth per receiver (one source seen from different datums).
    two = {**args, "distance": [2000.0, 2000.0]}
    with _quiet():
        g = basis_arrays(store, **{**two, "source_depth": [3e3, 4e3]})
        one = basis_arrays(store, **{**args, "source_depth": 4e3})
    np.testing.assert_array_equal(
        g["data"][1, ..., : one["data"].shape[-1]], one["data"][0]
    )
    with pytest.raises(ValueError, match="one value per row"):
        basis_arrays(
            store, **{**args, "source_depth": [3e3, 4e3, 3e3], "distance": [0.0, 1.0]}
        )


def test_basis_on_a_given_time_axis():
    # start and npts put every receiver on one axis from the origin time
    store = small_store()
    args = {
        "source_depth": 3000.0,
        "receiver_depth": 0.0,
        "distance": [2000.0, 4000.0],
        "azimuth": 0.0,
        "elements": ["Mrr", "Mtp"],
    }
    with _quiet():
        own = basis_arrays(store, **args)
        same = basis_arrays(store, **args, start=own["t0"], npts=own["data"].shape[-1])
        axis = basis_arrays(store, **args, start=0.0, npts=400)
    # the store's own axis reproduces the default
    np.testing.assert_allclose(same["data"], own["data"], rtol=1e-12, atol=0.0)
    dt = 1.0 / own["sampling_rate"]
    assert axis["data"].shape[-1] == 400
    np.testing.assert_array_equal(axis["t0"], [0.0, 0.0])
    for r in range(2):
        lag = int(own["t0"][r] / dt)
        assert lag > 0
        # nothing before the store's trace, its final values after it
        assert not axis["data"][r, ..., :lag].any()
        np.testing.assert_allclose(
            axis["data"][r, ..., -1], own["data"][r, ..., -1], rtol=1e-12
        )
    # velocity and acceleration of a window are the slice of a longer
    # trace, also at its first and last sample (differentiated with their
    # neighbours, not one-sided), down to a window of one sample
    for quantity in ("velocity", "acceleration"):
        with _quiet():
            long = basis_arrays(store, **args, quantity=quantity)
            peak = int(np.argmax(np.abs(long["data"][0, 0, 0])))
            for first, n in ((5, 25), (peak, 1)):
                part = basis_arrays(
                    store,
                    **args,
                    quantity=quantity,
                    start=long["t0"] + first * dt,
                    npts=n,
                )
                np.testing.assert_allclose(
                    part["data"],
                    long["data"][..., first : first + n],
                    rtol=1e-9,
                    atol=1e-12 * np.abs(long["data"]).max(),
                )
                assert np.abs(part["data"]).max() > 0
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="npts"):
            basis_arrays(store, **args, npts=bad)
    with pytest.raises(ValueError, match="start"):
        basis_arrays(store, **args, start=[0.0, 1.0, 2.0])


def test_basis_from_an_event_without_a_mechanism():
    origin = Origin(latitude=0.0, longitude=0.0, depth=3000.0, time=0.0)
    ev = Event(origins=[origin])
    with _quiet():
        g = greens.basis_seismograms(small_store(), ev, stations([0.0], [0.01]))
    assert g.shape[2] == 9


def test_origin_clock_does_not_change_the_output():
    store = small_store()
    rows = {
        "source_depth": 3000.0,
        "receiver_depth": 0.0,
        "distance": 2000.0,
        "azimuth": 0.0,
        "moment_tensor": M_ISO,
        "group": [0, 0],
        "interpolation": "nearest",
    }
    with _quiet():
        a = seismograms_arrays(store, **rows, origin_time=[0.0, 0.14])
        b = seismograms_arrays(store, **rows, origin_time=[1.7e9, 1.7e9 + 0.14])
    assert a["n"][0] == b["n"][0]
    np.testing.assert_allclose(b["start"] - 1.7e9, a["start"], atol=1e-6)
    np.testing.assert_allclose(a["data"], b["data"], rtol=1e-9, atol=1e-30)


def test_upsampled_traces_reach_their_static_values():
    store = greens.wholespace.compute(
        velocity_p=6000.0,
        velocity_s=3000.0,
        density=2700.0,
        source_depths=[0.0],
        distances=[6000.0],
        sampling_rate=50.0,
    )
    with _quiet():
        out = seismograms_arrays(
            store,
            source_depth=0.0,
            receiver_depth=0.0,
            distance=6000.0,
            azimuth=0.0,
            sampling_rate=1000.0,
            moment_tensor=[0, 0, 0, 0, 0, 1e15],
            components="ZRT",
        )
    t = out["data"][0, 2, : out["n"][0]]
    assert abs(t[-1] - out["last"][0, 2]) < 1e-3 * np.abs(t).max()


def test_coarse_warning_with_a_step_and_a_smooth_source():
    store = small_store()
    t = 0.0
    step = greens.source(0.0, 0.0, 3000.0, t, moment_tensor=M_ISO)
    smooth = greens.source(
        0.0,
        0.0,
        3000.0,
        t,
        moment_tensor=M_ISO,
        source_time_function="triangle",
        duration=3.0,
    )
    with pytest.warns(RiskySettingWarning):
        greens.seismograms(store, [step, smooth], stations([0.0], [0.01]))


def test_a_moment_tensor_between_depths_in_different_layers():
    """Its seismograms jump at the top of a layer. A store with a depth on each
    side of it warns; with one more depth 1 mm above it they are right."""
    model = pd.DataFrame(
        {
            "depth": [0.0, 2000.0],
            "vp": [4500.0, 6000.0],
            "vs": [2600.0, 3460.0],
            "density": [2400.0, 2700.0],
            "qp": [200.0, 600.0],
            "qs": [100.0, 300.0],
        }
    )

    def velocity(depths, warned=False, **radiator):
        grid = dict(source_depths=depths, distances=[20000.0], duration=15.0)
        store = greens.qseis.compute(model, **grid, sampling_rate=5.0)
        pulse = dict(source_time_function="triangle", duration=2.0)
        src = greens.source(0.0, 0.0, 1900.0, 0.0, **radiator, **pulse)
        at = stations([0.0], [np.degrees(20000.0 / 6378137.0)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            [patch] = greens.seismograms(store, src, at, quantity="velocity")
        assert len(caught) == warned
        for w in caught:
            assert w.category is RiskySettingWarning
            assert re.search("1900 m .* 1800 and 2000 m, .* at 2000 m", str(w.message))
        return patch.data[:, :80]

    def off(got, want):
        return np.abs(got - want).max() / np.abs(want).max()

    dip_slip = dict(moment_tensor=[1e15, 0.0, -1e15, 0.0, 0.0, 0.0])
    want = velocity([1900.0], **dip_slip)
    assert off(velocity([1800.0, 2000.0], warned=True, **dip_slip), want) > 0.15
    assert off(velocity([1800.0, 1999.999, 2000.0], **dip_slip), want) < 0.03
    force = dict(force=[1e12] * 3)  # does not jump
    got = velocity([1800.0, 2000.0], **force)
    assert off(got, velocity([1900.0], **force)) < 0.03


def test_which_depths_in_different_layers_warn():
    def store(ratio, vp=6000.0, **kwargs):
        """One of a whole space that says it has a layer from 3500 m."""
        layers = {"depth": [0.0, 3500.0], "vs": [3464.0] * 2, "vp": [6000.0, vp]}
        layers |= {
            "density": [2700.0, 2700.0 * ratio],
            "qp": [9e9] * 2,
            "qs": [9e9] * 2,
        }
        blocks = list(small_store(distances=[0.0, 50.0], **kwargs))
        return greens.Store(blocks, velocity_model=pd.DataFrame(layers), engine="x")

    def warned(store, depth, **settings):
        src = greens.source(0.0, 0.0, depth, 0.0, moment_tensor=M_ISO)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            greens.seismograms(store, src, stations([0.0], [0.0]), settings=settings)
        return any("a layer begins at 3500 m" in str(w.message) for w in caught)

    apart = store(2.0)
    assert warned(apart, 3400.0) and warned(apart, 3600.0)
    assert not warned(apart, 3000.0)  # at a depth of the store
    assert not warned(store(1.05), 3400.0)  # 2.5 % off
    assert warned(store(1.0, vp=7000.0), 3400.0)  # vs alone doesn't tell it
    assert warned(store(2.0, source_depths=[3000.0, 3500.0]), 3490.0)
    # on the top of the layer but for a rounding error
    on = store(2.0, source_depths=[3000.0, 3500.0])
    assert not warned(on, float(np.nextafter(3500.0, 0.0)))
    # the nearest depth can be in another layer too
    assert warned(on, 3400.0, interpolation="nearest")
    assert not warned(on, 3200.0, interpolation="nearest")


def test_sources_too_far_apart_for_one_record():
    store = small_store()

    def record(*times):
        sources = [
            greens.source(0.0, 0.0, 3000.0, t, moment_tensor=M_ISO) for t in times
        ]
        return greens.seismograms(store, sources, stations([0.0], [0.0]))[0]

    assert record("2024-01-01T00:00", "2024-01-01T00:10").shape[1] > 600 * 50
    with pytest.raises(ValueError, match=r"sources: .* 31 days at 50 Hz are too long"):
        record("2024-01-01", "2024-02-01")


def test_a_store_without_the_band_used_is_refused():
    store = small_store()
    highest = float(store.index["frequency_max"].min())
    at = dict(source_depth=3000.0, receiver_depth=0.0, distance=1000.0, azimuth=0.0)
    with pytest.raises(ValueError, match=f"one holds up to {highest:g} Hz"):
        basis_arrays(store, **at, highest=1.1 * highest)


def test_finely_sampled_histories_warn():
    store = small_store()
    src = greens.source(
        0.0,
        0.0,
        3000.0,
        0.0,
        force=[[0.0, 0.0, 0.0], [0.0, 0.0, 1e9], [0.0, 0.0, 0.0]],
        sampling_rate=100.0,
    )
    with pytest.warns(RiskySettingWarning, match="more finely"):
        greens.seismograms(
            store,
            src,
            stations([0.0], [0.01]),
            sampling_rate=10.0,
            settings={"interpolation": "nearest"},
        )


def test_points_between_blocks_are_bounded(monkeypatch):
    a = small_store(distances=[0.0, 1000.0])
    b = small_store(distances=[2000.0, 3000.0])
    joined = greens.concat([a, b])
    far = small_store(distances=[10000.0, 11000.0])
    args = {
        "source_depth": 3500.0,
        "receiver_depth": 0.0,
        "distance": 1500.0,
        "azimuth": 0.0,
        "moment_tensor": M_ISO,
    }
    with _quiet():
        # A block away from the points adds no nodes between the blocks.
        np.testing.assert_array_equal(
            seismograms_arrays(joined, **args)["data"],
            seismograms_arrays(greens.concat([a, far, b]), **args)["data"],
        )
    monkeypatch.setattr(_synth, "_MAX_LATTICE", 3)
    with pytest.raises(ValueError, match="span"):
        seismograms_arrays(
            joined,
            source_depth=3500.0,
            receiver_depth=0.0,
            distance=1500.0,
            azimuth=0.0,
            moment_tensor=M_ISO,
        )


def test_points_outside_report_the_store_range():
    joined = greens.concat(
        [
            small_store(distances=[1000.0, 2000.0]),
            small_store(distances=[2500.0, 3000.0]),
        ]
    )
    args = {
        "source_depth": 3500.0,
        "receiver_depth": 0.0,
        "azimuth": 0.0,
        "moment_tensor": M_ISO,
    }
    for d in (3500.0, 999.0):
        with pytest.raises(ValueError, match=r"distance .* \(1000.0 to 3000.0\)"):
            seismograms_arrays(joined, distance=d, **args)


def test_depths_are_measured_from_one_datum():
    store = small_store(
        source_depths=[3000.0, 4000.0, 5000.0], receiver_depths=[0.0, 500.0]
    )
    high = stations([0.0], [0.02])
    high["elevation"] = [1000.0]
    high["depth"] = [0.0]
    src = greens.source(0.0, 0.0, 3000.0, 0.0, moment_tensor=M_ISO)
    with _quiet():
        got = greens.seismograms(store, src, high)
        # The model below the station: the source 3 km below sea level is
        # 4 km below the station's ground.
        want = greens.seismograms(
            store, src.replace(depth=4000.0), high, datum=0.0, receiver_depth=0.0
        )
        np.testing.assert_array_equal(got[0].data, want[0].data)
        # A datum of 1500 m: source 4.5 km below the top, receiver 500 m.
        mid = greens.seismograms(store, src, high, datum=1500.0)
        ref = greens.seismograms(
            store, src.replace(depth=4500.0), high, datum=0.0, receiver_depth=500.0
        )
        np.testing.assert_array_equal(mid[0].data, ref[0].data)
        b = greens.basis_seismograms(store, src, high, datum=1500.0)
        c = greens.basis_seismograms(
            store, src.replace(depth=4500.0), high, datum=0.0, receiver_depth=500.0
        )
        np.testing.assert_array_equal(b.data, c.data)
    with pytest.raises(ValueError, match="above the model's top"):
        greens.seismograms(store, src, high, datum=500.0)
    with pytest.raises(ValueError, match="datum: must be finite"):
        greens.seismograms(store, src, high, datum=float("nan"))


@pytest.mark.parametrize("stf", [None, "triangle"])
def test_sources_at_different_distances_sum_causally(stf):
    store = small_store(distances=np.arange(0.0, 4001.0, 500.0))
    rows = {
        "source_depth": 3000.0,
        "receiver_depth": 0.0,
        "distance": [2000.0, 3000.0],
        "azimuth": 0.0,
        "moment_tensor": M_ISO,
        "group": [0, 0],
        "interpolation": "nearest",
        "components": "ZRT",
    }
    if stf:
        rows.update(source_time_function=stf, duration=0.1)
    with _quiet():
        both = seismograms_arrays(store, **rows)
        far = seismograms_arrays(store, **{**rows, "distance": 3000.0, "group": None})
        near = seismograms_arrays(store, **{**rows, "distance": 2000.0, "group": None})
    # The second source starts a fraction of a sample after a whole one.
    dt = 1 / both["sampling_rate"]
    offset = (far["start"][0] - both["start"][0]) / dt
    assert abs(offset - round(offset)) > 0.1
    n = both["n"][0]
    m = near["n"][0]
    alone = np.concatenate(
        [near["data"][0, :, :m], np.repeat(near["last"][0][:, None], n - m, axis=1)],
        axis=1,
    )
    rest = both["data"][0, :, :n] - alone
    # Nothing of the far source before its first sample (no precursor) ...
    first = int(np.floor(offset))
    assert np.abs(rest[:, :first]).max() == 0.0
    # ... no overshoot beyond its own range, and its final value exact.
    peak = np.abs(far["data"][0]).max()
    assert np.abs(rest).max() <= peak * (1 + 1e-12)
    np.testing.assert_allclose(
        both["last"][0], near["last"][0] + far["last"][0], rtol=1e-12
    )
    np.testing.assert_allclose(
        both["data"][0, :, n - 1], both["last"][0], rtol=1e-6, atol=1e-30
    )
