"""Edge cases of seis.greens found in review: sampling ties, alignment
across rates, immutability, store ids, input shapes and clocks."""

from __future__ import annotations

import contextlib
import os
import warnings

import numpy as np
import pytest
from greens_helpers import small_store, stations
from obspy.core.event import Event, Origin

from seis import greens
from seis.greens import _synth

M_ISO = [1e15, 1e15, 1e15, 0.0, 0.0, 0.0]


@contextlib.contextmanager
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", greens.GreensWarning)
        yield


def test_an_s_impulse_on_a_sample_edge_keeps_its_area():
    # ts = 2.1 s falls on an interval edge at 50 Hz: the TSS impulse is
    # split between two samples, not lost (nor doubled).
    medium = {"vp": 6000.0, "vs": 3000.0, "density": 2700.0}
    tie = greens.wholespace.compute_arrays(
        **medium,
        source_depths=[0.0],
        distances=[6300.0],
        sampling_rate=50,
        components=["TSS"],
    )
    off = greens.wholespace.compute_arrays(
        **medium,
        source_depths=[0.0],
        distances=[6300.001],
        sampling_rate=50,
        components=["TSS"],
    )
    a, b = tie["data"].ravel(), off["data"].ravel()
    # The near field adds a smooth part: compare the jumps' areas.
    jump = lambda x: np.abs(np.diff(x)).max()  # noqa: E731
    assert jump(a) > 0.4 * jump(b)
    np.testing.assert_allclose(a.sum(), b.sum(), rtol=1e-3)


def test_traces_at_different_rates_align_on_the_p_time():
    store = greens.wholespace.compute(
        vp=6000.0,
        vs=3000.0,
        density=2700.0,
        source_depths=[0.0],
        distances=[5999.0, 6001.0],
        sampling_rate=[(0.0, 100.0), (6000.0, 10.0)],
    )
    assert np.ptp(store.index["time_step"]) > 0
    with _quiet():
        out = greens.seismograms_arrays(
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
    st = store.traces(source_depth=3000.0, distance=2000.0, sampling_rate=25.0)
    node = store.blocks()[1].sel(source_depth=3000.0, distance=2000.0)
    np.testing.assert_array_equal(st[0].data, node.isel(receiver_depth=0, component=0))


def test_stores_cannot_be_changed_through_their_parts(tmp_path):
    data = np.zeros((1, 1, 2, 2, 3), dtype=np.float32)
    t0 = np.zeros((1, 1, 2))
    block = greens.layered_block(
        data,
        source_depths=[1.0],
        receiver_depths=[0.0],
        distances=[0.0, 1.0],
        components=["ZEX", "REX"],
        dt=0.1,
        t0=t0,
        static=np.zeros((1, 1, 2, 2)),
        max_frequency=1.0,
    )
    view = xr_with_writable(block)
    raw = block.copy(data=np.frombuffer(bytes(48), np.float32).reshape(block.shape))
    store = greens.Store([block, view, raw], engine="x")
    data[...] = 7.0
    t0[...] = 9.0
    view.values[...] = 5.0
    for b in store.blocks():
        assert not b.values.any() and not b["t0"].values.any()
        with pytest.raises(ValueError):
            b["t0"].values[0] = 1.0
        b.attrs["engine"] = "changed"
    assert "engine" not in store.blocks()[0].attrs
    # A store read from disk: its values are new arrays each time.
    import seis.io as sio

    sio.write_greens(small_store(), tmp_path / "s.zarr")
    lazy = sio.read_greens(tmp_path / "s.zarr")
    loaded = lazy.blocks()[0].load()
    loaded.values[...] = 1.0
    assert lazy.blocks()[0].values[0, 0, 0, 0, 0] == 0.0
    with pytest.raises(ValueError):
        lazy.blocks()[0]["static"].values[...] = 1.0
    # Lazy blocks make a new store as they are.
    again = greens.Store(lazy.blocks(), engine="x")
    assert again.blocks()[0].identical(lazy.blocks()[0])


def xr_with_writable(block):
    """``block`` with writable values of its own (a caller's array)."""
    return block.copy(data=np.array(block.values))


def test_lazy_stores_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    import seis.io as sio

    monkeypatch.chdir(tmp_path)
    sio.write_greens(small_store(), "s.zarr")
    lazy = sio.read_greens("s.zarr")
    os.mkdir("elsewhere")
    monkeypatch.chdir("elsewhere")
    greens.check(lazy)


def test_store_ids_see_the_whole_grid():
    medium = {"vp": 6000.0, "vs": 3000.0, "density": 2700.0}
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
    block = small_store().blocks()[0]
    with pytest.raises(ValueError, match="no coordinate"):
        greens.Store([block.drop_vars("distance")], engine="x")
    with pytest.raises(ValueError, match="evenly"):
        greens.Store(
            [block.isel(time=[0, 0, 1]).assign_coords(time=[0.0, 0.0, 0.1])], engine="x"
        )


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
    with pytest.raises(ValueError, match="moment_tensor must have 6"):
        greens.seismograms_arrays(store, **args, moment_tensor=1.0)
    with pytest.raises(ValueError, match="force must have 3"):
        greens.seismograms_arrays(store, **args, force=1.0)
    with pytest.raises(ValueError, match="one row per row"):
        greens.seismograms_arrays(
            store,
            **{**args, "distance": [0.0, 2000.0, 4000.0]},
            moment_tensor=np.ones((2, 6)),
        )
    # Rows of moment tensors at one geometry give one output each.
    with _quiet():
        out = greens.seismograms_arrays(
            store,
            **args,
            moment_tensor=[M_ISO, [0, 0, 0, 1e15, 0, 0]],
            interpolation="nearest",
        )
    assert out["data"].shape[0] == 2
    with pytest.raises(ValueError, match="one depth"):
        greens.basis_seismograms_arrays(store, **{**args, "source_depth": [3e3, 4e3]})


def test_basis_from_an_event_without_a_mechanism():
    origin = Origin(latitude=0.0, longitude=0.0, depth=3000.0, time=0.0)
    ev = Event(origins=[origin])
    with _quiet():
        g = greens.basis_seismograms(small_store(), ev, stations([0.0], [0.01]))
    assert g.sizes["element"] == 9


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
        a = greens.seismograms_arrays(store, **rows, origin_time=[0.0, 0.14])
        b = greens.seismograms_arrays(store, **rows, origin_time=[1.7e9, 1.7e9 + 0.14])
    assert a["n"][0] == b["n"][0]
    np.testing.assert_allclose(b["start"] - 1.7e9, a["start"], atol=1e-6)
    np.testing.assert_allclose(a["data"], b["data"], rtol=1e-9, atol=1e-30)


def test_upsampled_traces_reach_their_static_values():
    store = greens.wholespace.compute(
        vp=6000.0,
        vs=3000.0,
        density=2700.0,
        source_depths=[0.0],
        distances=[6000.0],
        sampling_rate=50.0,
    )
    with _quiet():
        out = greens.seismograms_arrays(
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
    with pytest.warns(greens.CoarseStoreWarning):
        greens.seismograms(store, [step, smooth], stations([0.0], [0.01]))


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
    with pytest.warns(greens.ShortSourceWarning, match="more finely"):
        greens.seismograms(
            store,
            src,
            stations([0.0], [0.01]),
            sampling_rate=10.0,
            interpolation="nearest",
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
            greens.seismograms_arrays(joined, **args)["data"],
            greens.seismograms_arrays(greens.concat([a, far, b]), **args)["data"],
        )
    monkeypatch.setattr(_synth, "_MAX_LATTICE", 3)
    with pytest.raises(ValueError, match="span"):
        greens.seismograms_arrays(
            joined,
            source_depth=3500.0,
            receiver_depth=0.0,
            distance=1500.0,
            azimuth=0.0,
            moment_tensor=M_ISO,
        )
