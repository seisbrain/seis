"""Patches in NetCDF and zarr files without xarray (`seis.io._netcdf`):
files that xarray wrote (tests/io/data, by scripts/xarray_test_files.py),
and what seis writes, read back by both."""

from __future__ import annotations

import gzip
import io
import shutil
from pathlib import Path

import numpy as np
import pytest
from io_helpers import HAS_HDF5, HAS_ZARR, same_bits

import seis
from seis.io import _netcdf
from seis.io._source import open_source

DATA = Path(__file__).parent / "data"
UNNAMED = "__xarray_dataarray_variable__"

needs_hdf5 = pytest.mark.skipif(not HAS_HDF5, reason="needs seis[io] (h5netcdf)")
needs_zarr = pytest.mark.skipif(not HAS_ZARR, reason="needs seis[io] (zarr)")
FORMATS = [
    "3",
    pytest.param("4", marks=needs_hdf5),
    pytest.param("z", marks=needs_zarr),
]
formats = pytest.mark.parametrize("fmt", FORMATS)


def stored(name: str, fmt: str, tmp_path: Path) -> Path:
    """A file xarray wrote, by its content and its format."""
    if fmt != "z":
        return DATA / f"{name}_{fmt}.nc"
    shutil.unpack_archive(DATA / f"{name}_zarr.zip", tmp_path / f"{name}.zarr")
    return tmp_path / f"{name}.zarr"


def read(source):
    src = open_source(source)
    variables = _netcdf._zarr_variables if src.is_dir else _netcdf._netcdf_variables
    return _netcdf._patches(*variables(src))


def write(patches, fmt: str, tmp_path: Path, attrs=None) -> Path:
    if fmt == "z":
        _netcdf.write_zarr(patches, tmp_path / "new.zarr", attrs=attrs)
        return tmp_path / "new.zarr"
    engine = {"3": "scipy", "4": "h5netcdf"}[fmt]
    _netcdf.write_netcdf(patches, tmp_path / "new.nc", attrs=attrs, engine=engine)
    return tmp_path / "new.nc"


def same(a: dict, b: dict) -> None:
    """The patches of two files are the same, their samples to the bit."""
    assert set(a) == set(b)
    for name, patch in a.items():
        other = b[name]
        assert same_bits(patch.data, other.data)
        assert patch.dims == other.dims and dict(patch.attrs) == dict(other.attrs)
        assert patch.coords.dim_map == other.coords.dim_map
        assert all(coord == other.coords[n] for n, coord in patch.coords.items())


@formats
def test_a_model_that_xarray_wrote(fmt, tmp_path):
    patches, attrs = read(stored("model", fmt, tmp_path))
    vp = np.linspace(5000.0, 7000.0, 24).reshape(2, 3, 4)
    assert attrs == {"projection": "SIMPLE 35.0 -117.0 0.0"}
    assert set(patches) == {"vp", "vs"}
    assert same_bits(patches["vp"].data, vp) and same_bits(
        patches["vs"].data, vp / 1.75
    )
    grid = patches["vp"]
    assert grid.dims == ("x", "y", "depth") and grid.get_coord("depth").units == "m"
    np.testing.assert_array_equal(grid.get_array("y"), [0.0, 1000.0, 2000.0])
    np.testing.assert_array_equal(
        grid.get_array("depth"), [-1000.0, -500.0, 0.0, 500.0]
    )
    assert grid.attrs["data_units"] == "m/s" and "units" not in grid.attrs
    assert grid.attrs["spacing"] == (1000.0, 1000.0, 500.0)
    cut = grid.select(x=(0.0, 0.0), depth=(0.0, None))
    np.testing.assert_array_equal(cut.data, vp[:1, :, 2:])


@formats
def test_packed_angles_keep_every_bit(fmt, tmp_path):
    patches, attrs = read(stored("times", fmt, tmp_path))
    words = np.arange(24, dtype=np.uint32) + 0x7FC00001
    words[1::2] = 0x3F800000 + np.arange(12)
    np.testing.assert_array_equal(patches["angles"].data.view(np.uint32).ravel(), words)
    assert patches["time"].attrs["source"] == (1000.0, 2000.0, 3000.0)
    assert attrs["station"] == "XX_B_"
    again, _ = read(write(patches, fmt, tmp_path))
    np.testing.assert_array_equal(again["angles"].data.view(np.uint32).ravel(), words)


@formats
def test_coordinates_of_every_kind(fmt, tmp_path):
    patches, attrs = read(stored("mixed", fmt, tmp_path))
    assert list(patches) == [UNNAMED] and attrs == {}
    patch = patches[UNNAMED]
    assert patch.data.dtype == np.int32 and patch.data.ravel().tolist() == list(
        range(12)
    )
    assert patch.get_array("component").tolist() == ["ZSS", "R", "é"]
    assert patch.coords.dim_map["t0"] == ("distance", "component")
    np.testing.assert_array_equal(patch.get_array("t0"), np.arange(6.0).reshape(2, 3))
    assert patch.get_array("depth") == 8000.0 and patch.coords.dim_map["depth"] == ()
    assert dict(patch.attrs) == {"count": 3, "lead": 0.5, "station": "XX.A."}
    assert patch.select(distance=(250.0, 250.0)).get_array("t0").tolist() == [[3, 4, 5]]


@formats
def test_a_layered_model_that_xarray_wrote(fmt, tmp_path):
    patches, attrs = read(stored("layered", fmt, tmp_path))
    assert attrs == {"name": "crust"}
    assert patches["vs"].data.tolist() == [3000.0, 3600.0, 4700.0]
    assert patches["vp"].get_array("depth").tolist() == [0.0, 5500.0, 32000.0]


@formats
@pytest.mark.parametrize("name", ["model", "times", "layered", "mixed"])
def test_xarray_and_seis_read_the_same(name, fmt, tmp_path):
    """Both libraries read each other's files, and their own."""
    xr = pytest.importorskip("xarray")
    engine = {"3": "scipy", "4": "h5netcdf", "z": "zarr"}[fmt]
    options = {"consolidated": False} if fmt == "z" else {}

    def through_xarray(path):
        with xr.open_dataset(path, engine=engine, **options) as ds:
            ds.load()
            assert not any("_FillValue" in v.encoding for v in ds.variables.values())
            for held in ds.data_vars.values():  # (its attrs of several values)
                arrays = {k: v for k, v in held.attrs.items() if np.ndim(v)}
                held.attrs |= {
                    k: tuple(np.asarray(v).tolist()) for k, v in arrays.items()
                }
            return {n: seis.Patch.from_xarray(ds[n]) for n in patches}, dict(ds.attrs)

    path = stored(name, fmt, tmp_path)
    patches, attrs = read(path)
    theirs, their_attrs = through_xarray(path)
    same(patches, theirs)
    assert attrs == their_attrs
    new = write(patches, fmt, tmp_path, attrs)
    same(patches, read(new)[0])
    assert read(new)[1] == attrs
    theirs, their_attrs = through_xarray(new)
    same(patches, theirs)
    assert attrs == their_attrs


def patch(data=None, **coords) -> seis.Patch:
    data = np.arange(3.0) if data is None else data
    return seis.Patch(data, {"x": [0.0, 1.0, 5.0]} | coords, "x")


def test_netcdf_from_bytes_and_compressed(tmp_path):
    for fmt in ("3", "4") if HAS_HDF5 else ("3",):
        content = stored("model", fmt, tmp_path).read_bytes()
        want, _ = read(stored("model", fmt, tmp_path))
        same(want, read(content)[0])
        same(want, read(io.BytesIO(gzip.compress(content)))[0])


def test_the_default_format(tmp_path, monkeypatch):
    path = tmp_path / "p.nc"
    _netcdf.write_netcdf({"a": patch()}, path)
    assert path.read_bytes().startswith(b"\x89HDF" if HAS_HDF5 else b"CDF")
    monkeypatch.setattr(_netcdf, "_installed", lambda *modules: False)
    _netcdf.write_netcdf({"a": patch()}, path)  # replaces the file
    assert path.read_bytes().startswith(b"CDF")
    same({"a": patch()}, read(path)[0])


@formats
def test_what_a_file_cannot_hold(fmt, tmp_path):
    for bad, message in [
        ({"a": patch(np.zeros(3, complex))}, "a: these files hold numbers"),
        ({"a": patch(t=("x", np.zeros(3, "M8[ns]")))}, "t: these files hold numbers"),
        ({"a": patch(), "b": seis.Patch([1.0], {"x": [9.0]}, "x")}, "x differs"),
        ({"x": patch()}, "x names a coordinate too"),
    ]:
        with pytest.raises(ValueError, match=message):
            write(bad, fmt, tmp_path)
    assert not list(tmp_path.iterdir())
    # attrs of None are left out, and a dimension may have no labels
    bare = seis.Patch(
        np.zeros((2, 3)), {}, ("y", "x"), {"none": None, "names": ["a", "b"]}
    )
    if fmt == "3":
        bare = seis.Patch(bare.data, {}, bare.dims, {"none": None})
    [got] = read(write({"a": bare}, fmt, tmp_path))[0].values()
    assert got == bare and "none" not in got.attrs
    assert got.attrs.get("names") == bare.attrs.get("names")


def test_integers_in_netcdf3(tmp_path):
    [got] = read(write({"a": patch(np.array([1, 2, -3]))}, "3", tmp_path))[0].values()
    assert got.data.dtype == np.int32 and got.data.tolist() == [1, 2, -3]
    with pytest.raises(ValueError, match="too large for NetCDF 3"):
        write({"a": patch(np.array([1, 2, 2**40]))}, "3", tmp_path)


@formats
def test_axes_without_samples(fmt, tmp_path):
    full = seis.Patch(
        np.ones((2, 3)), {"x": [0.0, 1.0], "y": [0.0, 1.0, 2.0]}, ("x", "y")
    )
    for axes in ({"x": (0, 0)}, {"y": (0, 0)}, {"x": (0, 0), "y": (0, 0)}):
        empty = full.select(**axes, samples=True)
        if fmt == "3":
            message = f"{min(axes)}: NetCDF 3 has no axis without samples; write NetCDF"
            with pytest.raises(ValueError, match=message):
                write({"a": empty}, fmt, tmp_path)
            assert not list(tmp_path.iterdir())
        else:
            path = write({"a": empty}, fmt, tmp_path)
            same({"a": empty}, read(path)[0])
            shutil.rmtree(path) if path.is_dir() else path.unlink()


def test_a_netcdf3_axis_that_grows_may_be_empty(tmp_path):
    from scipy.io import netcdf_file

    with netcdf_file(tmp_path / "f.nc", "w") as file:
        file.createDimension("x", None)
        file.createDimension("y", 3)
        file.createVariable("v", "f8", ("x", "y"))
    [got] = read(tmp_path / "f.nc")[0].values()
    assert got.dims == ("x", "y") and got.shape == (0, 3)


@pytest.mark.parametrize(
    "attrs",
    [
        {"scale_factor": 0.1},
        {"_Unsigned": "true"},
        {"_FillValue": np.array(2.0, ">f8")},
        {"units": "days since 2020-01-01"},
    ],
)
def test_values_that_stand_for_others_are_refused(tmp_path, attrs):
    from scipy.io import netcdf_file

    def make(attrs):
        with netcdf_file(tmp_path / "f.nc", "w") as file:
            file.createDimension("x", 3)
            held = file.createVariable("v", "f8", ("x",))
            held[:] = np.arange(3.0)
            for name, value in attrs.items():
                setattr(held, name, value)
        return tmp_path / "f.nc"

    with pytest.raises(ValueError, match=r"f\.nc: .* v holds packed values"):
        read(make(attrs))
    # the fill value xarray writes by itself, which is none of the values
    [got] = read(make({"_FillValue": np.array(np.nan, ">f8")}))[0].values()
    assert got.data.tolist() == [0.0, 1.0, 2.0] and dict(got.attrs) == {}


@needs_zarr
def test_zarr_2_stores(tmp_path):
    import zarr

    group = zarr.open_group(str(tmp_path / "old.zarr"), mode="w", zarr_format=2)
    for name in ("x", "v"):
        array = group.create_array(name, data=np.array([0.0, 2.0, 5.0]))
        array.attrs["_ARRAY_DIMENSIONS"] = ["x"]
    patches, _ = read(tmp_path / "old.zarr")
    assert list(patches) == ["v"] and patches["v"].dims == ("x",)
    # (zarr's own fill value of 0 does not make a 0 missing)
    assert patches["v"].get_array("x").tolist() == [0.0, 2.0, 5.0]
    assert patches["v"].data.tolist() == [0.0, 2.0, 5.0]


@needs_zarr
@pytest.mark.parametrize("version", [2, 3])
def test_missing_values_in_zarr(tmp_path, version):
    """Zarr 2 states the value that means none in the array, xarray states it
    in an attr of zarr 3."""
    xr = pytest.importorskip("xarray")

    def stored(name, values, fill):
        held = xr.Dataset({"v": ("x", values)}, {"x": [0, 1, 2]})
        path, encoding = tmp_path / name, {"v": {"_FillValue": fill}}
        held.to_zarr(path, zarr_format=version, consolidated=False, encoding=encoding)
        return path

    for dtype in ("f4", "f8", "i4"):
        values = np.array([1, -999, 3], dtype)
        with pytest.raises(ValueError, match="v holds packed values, missing values"):
            read(stored(f"{dtype}.zarr", values, values[1]))
        [got] = read(stored(f"other_{dtype}.zarr", values, values.dtype.type(7)))[
            0
        ].values()
        assert same_bits(got.data, values) and dict(got.attrs) == {}
    [got] = read(stored("nan.zarr", np.array([0.0, np.nan, 2.0]), np.nan))[0].values()
    np.testing.assert_array_equal(got.data, [0.0, np.nan, 2.0])


@formats
def test_numbers_of_the_other_byte_order(fmt, tmp_path):
    xr = pytest.importorskip("xarray")
    swapped = np.dtype("f4").newbyteorder("S")
    held = xr.Dataset({"v": ("x", np.array([1.5, 2.0], swapped))}, {"x": [1, 3]})
    path = tmp_path / "swapped"
    if fmt == "z":
        held.to_zarr(path, zarr_format=2, consolidated=False)
    else:
        held.to_netcdf(path, engine={"3": "scipy", "4": "h5netcdf"}[fmt])
    [got] = read(path)[0].values()
    assert same_bits(got.data, np.array([1.5, 2.0], np.float32))


@needs_hdf5
def test_text_of_fixed_width_in_netcdf4(tmp_path):
    xr = pytest.importorskip("xarray")
    held = xr.Dataset({"v": ("x", [1.0, 2.0])}, {"x": ["ab", "é"]})
    path = tmp_path / "text.nc"
    held.to_netcdf(path, engine="h5netcdf", encoding={"x": {"dtype": "S1"}})
    [got] = read(path)[0].values()
    assert got.dims == ("x",) and got.get_array("x").tolist() == ["ab", "é"]


def test_bad_files_and_places(tmp_path):
    with pytest.raises(ValueError, match="not a readable file"):
        read(b"CDF\x01garbage")
    with pytest.raises(ValueError, match="uncompressed"):
        _netcdf.write_netcdf({"a": patch()}, tmp_path / "a.nc.gz")
    with pytest.raises(TypeError, match="written to a path"):
        _netcdf.write_netcdf({"a": patch()}, io.BytesIO())
    with pytest.raises(ValueError, match="engine: must be"):
        _netcdf.write_netcdf({"a": patch()}, tmp_path / "a.nc", engine="netcdf4")
    assert not list(tmp_path.iterdir())


@needs_zarr
def test_zarr_errors(tmp_path):
    with pytest.raises(ValueError, match="a zarr store is a directory"):
        _netcdf._zarr_variables(open_source(b"bytes"))
    with pytest.raises(ValueError, match="not a readable file"):
        read(tmp_path)
    _netcdf.write_zarr({"a": patch()}, tmp_path / "a.zarr")
    with pytest.raises(FileExistsError, match="remove it"):
        _netcdf.write_zarr({"a": patch()}, tmp_path / "a.zarr")


def test_missing_libraries_are_named(tmp_path, monkeypatch):
    monkeypatch.setattr(_netcdf, "_installed", lambda *modules: False)
    calls = [
        lambda: read(b"\x89HDF\r\n\x1a\n" + bytes(100)),
        lambda: _netcdf.write_netcdf({"a": patch()}, tmp_path / "a", engine="h5netcdf"),
    ]
    for call in calls:
        with pytest.raises(ImportError, match=r"h5netcdf and h5py.*seis\[io\]"):
            call()
    for call in (read, lambda path: _netcdf.write_zarr({}, path)):
        with pytest.raises(ImportError, match=r"zarr package.*seis\[io\]"):
            call(tmp_path)
