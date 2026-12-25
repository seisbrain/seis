"""Green's-function stores as zarr stores: round trip and lazy reads."""

from __future__ import annotations

import math
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from greens_helpers import check, seismograms_arrays, small_store
from shared import slow

import seis.io as sio
from seis import greens
from seis.greens import _io
from seis.warnings import RiskySettingWarning, SeisWarning

zarr = pytest.importorskip("zarr")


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
    for x, y in zip(a, b, strict=True):
        assert x == y and x.data.tobytes() == y.data.tobytes()
        assert x.get_coord("time").step == y.get_coord("time").step
    check(b)
    with pytest.raises(FileExistsError):
        sio.write_greens(a, path)


def test_reads_are_lazy(tmp_path, monkeypatch):
    store = small_store(
        distances=np.arange(0.0, 4001.0, 500.0),
        sampling_rate=[(0.0, 50.0), (2000.0, 25.0)],
    )
    path = tmp_path / "store.zarr"
    sio.write_greens(store, path)
    opened, chunks = [], []
    open_block, get = _io._open_block, zarr.storage.LocalStore.get

    def open_spy(root, location):
        opened.append(location)
        return open_block(root, location)

    async def get_spy(self, key, *args, **kwargs):
        if "/data/c/" in key:
            chunks.append(key)
        return await get(self, key, *args, **kwargs)

    monkeypatch.setattr(_io, "_open_block", open_spy)
    monkeypatch.setattr(zarr.storage.LocalStore, "get", get_spy)
    lazy = sio.read_greens(path)
    assert opened == []
    sub = lazy.select(distance=(0.0, 1000.0), source_depth=(4000.0, None))
    assert opened == ["blocks/0"]
    assert len(sub) == 1 and chunks == []
    assert (
        sub[0] == store.select(distance=(0.0, 1000.0), source_depth=(4000.0, None))[0]
    )
    # (a chunk is one source depth)
    assert set(chunks) == {"blocks/0/data/c/1/0/0/0/0"}
    chunks.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RiskySettingWarning)
        got = seismograms_arrays(
            lazy,
            source_depth=3500.0,
            receiver_depth=0.0,
            distance=700.0,
            azimuth=10.0,
            moment_tensor=[1.0] * 6,
        )
        want = seismograms_arrays(
            store,
            source_depth=3500.0,
            receiver_depth=0.0,
            distance=700.0,
            azimuth=10.0,
            moment_tensor=[1.0] * 6,
        )
    np.testing.assert_array_equal(got["data"], want["data"])
    # Only the block that holds the point opens, once, and is read there.
    assert opened == ["blocks/0"]
    assert set(chunks) == {f"blocks/0/data/c/{i}/0/0/0/0" for i in (0, 1)}


def test_stations_of_many_depths_read_only_their_chunks(tmp_path, monkeypatch):
    """Traces at n receiver depths and n distances: the samples held at a time
    are those of a chunk, not of n by n traces."""
    n = 40
    depths, distances = np.arange(n) * 10.0, np.arange(n) * 500.0
    store = small_store(
        source_depths=[3000.0],
        receiver_depths=depths,
        distances=distances,
        duration=5.0,
    )
    sio.write_greens(store, tmp_path / "s.zarr")
    sizes = []
    get = zarr.Array.__getitem__

    def spy(self, at):
        out = get(self, at)
        if self.name.endswith("/data"):
            sizes.append(out.size)
        return out

    lazy = sio.read_greens(tmp_path / "s.zarr")
    where = {"source_depth": 3000.0, "receiver_depth": depths, "distance": distances}
    source = {"azimuth": 10.0, "moment_tensor": [1.0] * 6, "interpolation": "nearest"}
    monkeypatch.setattr(zarr.Array, "__getitem__", spy)
    got = seismograms_arrays(lazy, **where, **source)
    chunk = n * _io.CHUNK_DISTANCES * math.prod(store[0].shape[3:])
    assert len(sizes) == 3 and max(sizes) == chunk
    want = seismograms_arrays(store, **where, **source)
    np.testing.assert_array_equal(got["data"], want["data"])
    # a part of a block, cut within a chunk
    part = {"receiver_depth": (50.0, 300.0), "distance": (1500.0, 12000.0)}
    node = {"source_depth": 3000.0, "receiver_depth": 200.0, "distance": 9000.0}
    for held in (lazy, store):
        got = seismograms_arrays(held.select(**part), **node, **source)
        np.testing.assert_array_equal(got["data"][0, :, 0], want["data"][0, :, 0])


def test_not_a_store(tmp_path):
    with pytest.raises(ValueError, match="directory"):
        sio.read_greens(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="not a zarr store"):
        sio.read_greens(tmp_path / "empty")
    other = zarr.open_group(str(tmp_path / "other.zarr"), mode="w")
    with pytest.raises(ValueError, match="not a Green's-function store"):
        sio.read_greens(tmp_path / "other.zarr")
    other.attrs["conventions"] = "seis-greens-1"
    with pytest.raises(ValueError, match=r"of another version .*: compute it again"):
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
    check(b)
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
            velocity_p=6000.0,
            velocity_s=3464.0,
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
        out = seismograms_arrays(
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
        direct = seismograms_arrays(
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


def test_blocks_are_new_arrays_each_read(tmp_path):
    sio.write_greens(small_store(), tmp_path / "s.zarr")
    lazy = sio.read_greens(tmp_path / "s.zarr")
    one, two = lazy[0], lazy[-1]
    assert one == two and not np.shares_memory(one.data, two.data)
    for held in (one.data, one.get_array("static")):
        with pytest.raises(ValueError):
            held[...] = 1.0
    with pytest.raises(IndexError, match="a store of 1 blocks"):
        lazy[1]
    # The blocks make a new store as they are.
    again = greens.Store(lazy, engine="x")
    assert again[0] == lazy[0]


def test_lazy_stores_do_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sio.write_greens(small_store(), "s.zarr")
    lazy = sio.read_greens("s.zarr")
    os.mkdir("elsewhere")
    monkeypatch.chdir("elsewhere")
    check(lazy)


def test_a_store_that_xarray_wrote(tmp_path):
    """tests/greens/data/store_zarr.zip, by scripts/xarray_test_files.py with
    seis as it was when xarray wrote the blocks."""
    data = Path(__file__).parent / "data/store_zarr.zip"
    shutil.unpack_archive(data, tmp_path / "old.zarr")
    old = sio.read_greens(tmp_path / "old.zarr")
    check(old)
    new = small_store(
        distances=[0.0, 1000.0, 2000.0],
        sampling_rate=[(0.0, 50.0), (1500.0, 25.0)],
        components=["ZEX", "REX"],
        duration=0.92,
    )
    assert old.index.drop(columns="location").equals(new.index.drop(columns="location"))
    for a, b in zip(old, new, strict=True):
        assert a.dims == b.dims and dict(a.attrs) == dict(b.attrs)
        assert all(coord == b.coords[name] for name, coord in a.coords.items())
        # (computed on another machine, perhaps)
        np.testing.assert_allclose(a.data, b.data, rtol=1e-6, atol=1e-26)
    # and xarray reads what is written now as what it wrote
    xr = pytest.importorskip("xarray")
    sio.write_greens(old, tmp_path / "new.zarr")
    for group in ("blocks/0", "blocks/1"):
        there, here = (
            xr.open_dataset(
                tmp_path / name, engine="zarr", group=group, consolidated=False
            ).load()
            for name in ("old.zarr", "new.zarr")
        )
        xr.testing.assert_identical(there, here)
        assert there["data"].encoding["chunks"] == here["data"].encoding["chunks"]
