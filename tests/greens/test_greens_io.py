"""Green's-function stores as zarr stores: round trip and lazy reads."""

from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pytest
import xarray as xr
from greens_helpers import small_store
from shared import slow

import seis.io as sio
from seis import greens
from seis.warnings import CoarseStoreWarning, SeisWarning

pytest.importorskip("zarr")


def test_round_trip(tmp_path):
    a = small_store(
        distances=[0.0, 1000.0, 2000.0], sampling_rate=[(0.0, 50.0), (1500.0, 25.0)]
    )
    path = tmp_path / "store.zarr"
    sio.write_greens(a, path)
    b = sio.read_greens(path)
    assert b.store_id == a.store_id
    assert dict(b.manifest) == dict(a.manifest)
    assert list(b.index["location"]) == ["blocks/0", "blocks/1"]
    assert b.index.drop(columns="location").equals(a.index.drop(columns="location"))
    for x, y in zip(a.blocks(), b.blocks(), strict=True):
        assert x.identical(y.load())
    greens.check(b)
    with pytest.raises(FileExistsError):
        sio.write_greens(a, path)


def test_reads_are_lazy(tmp_path, monkeypatch):
    store = small_store(
        distances=np.arange(0.0, 4001.0, 500.0),
        sampling_rate=[(0.0, 50.0), (2000.0, 25.0)],
    )
    path = tmp_path / "store.zarr"
    sio.write_greens(store, path)
    opened = []
    real = xr.open_dataset

    def spy(*args, **kwargs):
        opened.append(kwargs.get("group"))
        return real(*args, **kwargs)

    monkeypatch.setattr(xr, "open_dataset", spy)
    lazy = sio.read_greens(path)
    assert opened == []
    sub = lazy.select(distance=(0.0, 1000.0))
    assert opened == ["blocks/0"]
    assert len(sub) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoarseStoreWarning)
        got = greens.seismograms_arrays(
            lazy,
            source_depth=3500.0,
            receiver_depth=0.0,
            distance=700.0,
            azimuth=10.0,
            moment_tensor=[1.0] * 6,
        )
        want = greens.seismograms_arrays(
            store,
            source_depth=3500.0,
            receiver_depth=0.0,
            distance=700.0,
            azimuth=10.0,
            moment_tensor=[1.0] * 6,
        )
    np.testing.assert_array_equal(got["data"], want["data"])
    # Only the block that holds the point opens, once.
    assert opened == ["blocks/0"]


def test_not_a_store(tmp_path):
    with pytest.raises(ValueError, match="directory"):
        sio.read_greens(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="not a zarr store"):
        sio.read_greens(tmp_path / "empty")
    import zarr

    zarr.open_group(str(tmp_path / "other.zarr"), mode="w")
    with pytest.raises(ValueError, match="conventions"):
        sio.read_greens(tmp_path / "other.zarr")
    with pytest.raises(TypeError, match="Store"):
        sio.write_greens(1, tmp_path / "x.zarr")


def test_3d_round_trip(tmp_path):
    from test_greens_store import block_3d

    s = greens.Store(
        [block_3d(), block_3d("XX.B.")], engine="specfem", projection="utm:11N"
    )
    sio.write_greens(s, tmp_path / "s.zarr")
    b = sio.read_greens(tmp_path / "s.zarr")
    greens.check(b)
    assert list(b.select(station="XX.B*").index["station"]) == ["XX.B."]
    assert b.manifest["projection"] == "utm:11N"


@slow
def test_lazy_select_and_seismograms_timing(tmp_path):
    """The timing the store's design targets: a lazy select plus
    seismograms for 1,000 receivers on a store of 100 depths x 1,000
    distances (printed; run with -s to see it)."""
    depths = np.linspace(1000.0, 20800.0, 100)
    distances = np.linspace(1000.0, 100900.0, 1000)
    parts = [
        greens.wholespace.compute(
            vp=6000.0,
            vs=3464.0,
            density=2700.0,
            source_depths=depths[i : i + 10],
            distances=distances,
            sampling_rate=2.0,
            duration=15.0,
            components=greens.MOMENT_COMPONENTS,
        )
        for i in range(0, 100, 10)
    ]
    path = tmp_path / "big.zarr"
    sio.write_greens(greens.concat(parts), path)
    store = sio.read_greens(path)
    rng = np.random.default_rng(1)
    n = 1000
    d = rng.uniform(5000.0, 95000.0, n)
    az = rng.uniform(0, 360, n)
    start = time.perf_counter()
    sub = store.select(
        source_depth=(9000.0, 11000.0), distance=np.column_stack([d - 200.0, d + 200.0])
    )
    mid = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        out = greens.seismograms_arrays(
            sub,
            source_depth=10000.0,
            receiver_depth=0.0,
            distance=d,
            azimuth=az,
            moment_tensor=[1e15, -1e15, 0, 0, 0, 0],
        )
    end = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        direct = greens.seismograms_arrays(
            sio.read_greens(path),
            source_depth=10000.0,
            receiver_depth=0.0,
            distance=d,
            azimuth=az,
            moment_tensor=[1e15, -1e15, 0, 0, 0, 0],
        )
    last = time.perf_counter()
    print(
        f"select {mid - start:.3f} s, seismograms {end - mid:.3f} s; "
        f"seismograms on the whole store {last - end:.3f} s"
    )
    assert out["data"].shape[0] == n
    np.testing.assert_array_equal(out["data"], direct["data"])
    np.testing.assert_array_equal(out["start"], direct["start"])


def test_lazy_blocks_are_new_arrays_each_read(tmp_path):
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


def test_lazy_stores_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sio.write_greens(small_store(), "s.zarr")
    lazy = sio.read_greens("s.zarr")
    os.mkdir("elsewhere")
    monkeypatch.chdir("elsewhere")
    greens.check(lazy)


def test_stores_of_lazy_blocks_own_their_attributes(tmp_path):
    sio.write_greens(small_store(), tmp_path / "s.zarr")
    lazy = xr.open_dataset(
        tmp_path / "s.zarr",
        engine="zarr",
        group="blocks/0",
        chunks=None,
        consolidated=False,
    )["data"]
    store = greens.Store([lazy], engine="x")
    lazy.attrs["geometry"] = "3d"
    lazy.attrs["max_frequency"] = 0.25
    block = store.blocks()[0]
    assert block.attrs["geometry"] == "layered"
    assert not isinstance(block.variable._data, np.ndarray)
    with pytest.raises(ValueError):
        block["t0"].values[...] = 1.0
    greens.check(store)
