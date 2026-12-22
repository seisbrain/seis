"""
NetCDF and zarr: grids and 3D velocity models as xarray objects
(`seis.core.grid`, `seis.core.velocity`).

Reading is lazy: `read_netcdf()` and `read_zarr()` open the file
with `xarray.open_dataset()` (no dask), and values are read when first
used. Call ``.load()`` before passing a grid to a function that checks it
(`seis.core.grid.check_grid()` refuses lazy values), and ``.close()``
(or use a ``with`` block) to release the file, which on Windows cannot be
replaced or deleted while open. A 1D velocity model, which older files may
hold, is read whole, as its table; new ones are CSV or Parquet files.

The grid attrs that are tuples (``spacing``, ``source``) come back as
tuples of floats (NetCDF stores them as arrays and zarr as lists), so a
grid written and read back passes `~~seis.core.grid.check_grid()` as it
did. Values are written without a fill value, so every bit pattern (NaN
payloads of packed angle words included) reads back unchanged. A grid
DataArray is stored as a file of one variable.

NetCDF 3 files are read and written with scipy (always installed). NetCDF 4
(HDF5) files need h5netcdf and h5py, and zarr stores the zarr package: the
optional extra ``pip install 'seis[io]'`` installs them. Without an
``engine=``, xarray writes NetCDF 4 when h5netcdf (or netCDF4) is
installed and NetCDF 3 otherwise; both read back the same.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from seis.core.velocity import check_layered_model, check_velocity_model, is_layered
from seis.io._format import Format
from seis.io._source import (
    COMPRESSIONS,
    Source,
    creating_directory,
    open_source,
    replacing,
    require_path,
)

__all__ = ["read_netcdf", "read_zarr", "write_netcdf", "write_zarr"]

#: Grid attrs that are tuples of floats.
_TUPLES = ("spacing", "source")

#: xarray's variable name for a DataArray without a name.
_UNNAMED = "__xarray_dataarray_variable__"

_HDF5 = b"\x89HDF\r\n\x1a\n"
_NETCDF3 = (b"CDF\x01", b"CDF\x02", b"CDF\x05")
_ZARR_FILES = ("zarr.json", ".zgroup", ".zarray", ".zattrs", ".zmetadata")
_EXTRA = "pip install 'seis[io]'"


def _installed(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


def _attrs_in(attrs: dict) -> dict:
    """Attrs as read: tuple attrs as tuples of floats, numpy scalars as
    Python ones."""
    out = {}
    for key, value in attrs.items():
        if key in _TUPLES and isinstance(value, list | tuple | np.ndarray):
            with contextlib.suppress(TypeError, ValueError):  # (text kept as is)
                value = tuple(float(v) for v in np.ravel(value))
        elif isinstance(value, np.generic):
            value = value.item()
        out[key] = value
    return out


def _normalized(ds: xr.Dataset) -> xr.Dataset:
    ds.attrs = _attrs_in(ds.attrs)
    for var in ds.variables.values():
        var.attrs = _attrs_in(var.attrs)
    return ds


def _to_write(data) -> xr.Dataset:
    """A shallow copy of a grid (DataArray) or Dataset to write: a
    DataArray as a Dataset of one variable, None-valued attrs left out."""
    if isinstance(data, xr.DataArray):
        data = data.to_dataset(name=_UNNAMED if data.name is None else data.name)
    elif not isinstance(data, xr.Dataset):
        raise TypeError(
            f"an xarray.DataArray or Dataset is written, not {type(data).__name__}"
        )
    else:
        data = data.copy(deep=False)
    data.attrs = {k: v for k, v in data.attrs.items() if v is not None}
    for var in data.variables.values():
        var.attrs = {k: v for k, v in var.attrs.items() if v is not None}
    return data


def _encoding(ds: xr.Dataset) -> dict:
    # (no fill value: no value is masked, every bit pattern reads back)
    return {name: {"_FillValue": None} for name in ds.variables}


def _open(target, name: str, **kwargs) -> xr.Dataset:
    try:
        ds = xr.open_dataset(target, **kwargs)
    except Exception as e:  # (the backends raise many kinds on bad files)
        raise ValueError(
            f"{name}: not a readable {kwargs.get('engine') or 'NetCDF'} file: {e}"
        ) from e
    try:
        return _normalized(ds)
    except BaseException:
        ds.close()
        raise


def _open_netcdf(src: Source, engine: str | None) -> xr.Dataset:
    if (
        engine is None
        and src.prefix().startswith(_HDF5)
        and not (_installed("h5netcdf", "h5py") or _installed("netCDF4"))
    ):
        raise ImportError(
            f"{src.name} is a NetCDF 4 (HDF5) file, which needs h5netcdf and h5py: "
            f"{_EXTRA}"
        )
    target = src.path if src.path is not None else io.BytesIO(src.data())
    return _open(target, src.name, engine=engine)


def read_netcdf(source=None, *, engine: str | None = None) -> xr.Dataset:
    """
    Read a NetCDF file as a lazily loaded Dataset.

    NetCDF 3 is always read; NetCDF 4 needs the ``seis[io]`` extra.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, bytes or a file object, compressed or not.
    engine : str, optional
        Passed to `xarray.open_dataset()`.

    Returns
    -------
    xarray.Dataset
        The file's contents, loaded lazily, with its attrs normalized (see the
        module docstring).

    Raises
    ------
    ValueError
        If it cannot be read.
    ImportError
        For a NetCDF 4 (HDF5) file without ``engine`` when h5netcdf and h5py
        (or netCDF4) are not installed.
    """
    return _open_netcdf(open_source(source), engine)


def write_netcdf(data, path, *, engine: str | None = None) -> None:
    """
    Write a grid (DataArray) or a Dataset to a NetCDF file, atomically.

    The file is written as a temporary file next to ``path`` and renamed over
    it.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The grid or Dataset to write.
    path : str or os.PathLike
        The NetCDF file. NetCDF 4 compresses internally, so ``path`` takes no
        compression suffix.
    engine : str, optional
        Passed to `xarray.Dataset.to_netcdf()`.

    Raises
    ------
    ValueError
        If ``path`` has a compression suffix.
    TypeError
        If ``path`` is not a path, or ``data`` is not a DataArray or Dataset.
    """
    dest = require_path(path, "NetCDF")
    if dest.suffix.lower() in COMPRESSIONS:
        raise ValueError(
            f"NetCDF files are written uncompressed, not as {dest.name} (NetCDF 4 "
            "compresses variables internally)"
        )
    ds = _to_write(data)
    with replacing(dest) as tmp:
        options: dict[str, Any] = {"engine": engine}  # (xarray types the names)
        ds.to_netcdf(tmp, encoding=_encoding(ds), **options)


def _require_zarr() -> None:
    if not _installed("zarr"):
        raise ImportError(f"zarr stores need the zarr package: {_EXTRA}")


def _open_zarr(src: Source) -> xr.Dataset:
    _require_zarr()
    if not src.is_dir:
        raise ValueError(f"a zarr store is a directory, not {src.name}")
    return _open(src.path, src.name, engine="zarr", chunks=None, consolidated=False)


def read_zarr(path) -> xr.Dataset:
    """
    Read a zarr store as a lazily loaded Dataset.

    Needs the ``seis[io]`` extra.

    Parameters
    ----------
    path : str or os.PathLike
        The zarr store, a directory.

    Returns
    -------
    xarray.Dataset
        The store's contents, loaded lazily, with its attrs normalized (see
        the module docstring).

    Raises
    ------
    ImportError
        If the zarr package is not installed.
    ValueError
        If ``path`` is not a directory or cannot be read as a zarr store.
    """
    return _open_zarr(open_source(path))


def write_zarr(data, path) -> None:
    """
    Write a grid (DataArray) or a Dataset as a new zarr store.

    Needs the ``seis[io]`` extra. The store is written next to ``path`` and
    renamed into place when complete, so ``path`` is never a part of one.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The grid or Dataset to write.
    path : str or os.PathLike
        The new zarr store (a directory).

    Raises
    ------
    FileExistsError
        If ``path`` exists: a directory cannot be replaced in one step on
        every platform, and a store opened lazily elsewhere would read the
        new chunks with its old metadata.
    ImportError
        If the zarr package is not installed.
    """
    _require_zarr()
    dest = require_path(path, "a zarr store")
    ds = _to_write(data)
    with creating_directory(dest) as tmp:
        ds.to_zarr(tmp, mode="w-", consolidated=False, encoding=_encoding(ds))


# ------------------------------------------------------------------- kinds


def _as_kind(ds: xr.Dataset, kind: str, name: str):
    """A grid file of one variable as its DataArray (as written), of
    several as the Dataset; a 1D velocity model as its table, checked
    (`seis.core.velocity.check_layered_model()`), a 3D one as the Dataset
    after the checks that need no values (they stay lazy; see
    `seis.core.velocity.check_velocity_grid()` for the rest)."""
    if kind == "velocity_model" and tuple(ds.dims) == ("depth",):
        with ds:
            layered = {n: v for n, v in ds.variables.items() if v.dims == ("depth",)}
            columns = {str(n): v.values for n, v in layered.items()}
        try:
            model = pd.DataFrame(columns)
            model.attrs["name"] = str(ds.attrs.get("name", "seis"))
            return check_layered_model(model)
        except ValueError as e:
            raise ValueError(f"{name}: not a 1D velocity model: {e}") from e
    if kind == "velocity_model":
        problem = _model_problem(ds)
        if problem:
            ds.close()
            raise ValueError(f"{name}: not a 3D velocity model: {problem}")
    if kind == "grid" and len(ds.data_vars) == 1:
        (var,) = ds.data_vars
        da = ds[var].rename(None) if var == _UNNAMED else ds[var]
        da.set_close(ds.close)  # (closing the grid closes the file)
        return da
    return ds


def _model_problem(ds: xr.Dataset) -> str:
    """What makes ``ds`` (not on the dim depth alone) no 3D velocity model,
    judged without its values ("" if nothing)."""
    names = set(map(str, ds.data_vars))
    if "vp" not in names or names - {"vp", "vs"}:
        return f"its variables are {sorted(names)}, not vp and an optional vs"
    if not isinstance(ds.attrs.get("projection"), str):
        return "it has no projection attr"
    if any(ds[v].ndim != 3 for v in names):
        return "vp and vs must be 3D grids"
    return ""


def _check_kind(data, kind: str):
    """``data`` to write as ``kind``: a 3D velocity model as checked, a grid
    as given."""
    if kind != "velocity_model":
        return data
    if is_layered(data):
        raise ValueError(
            "a 1D velocity model is a table, written as csv or parquet; netcdf and "
            "zarr hold 3D models"
        )
    return check_velocity_model(data)


def _read_netcdf(src: Source, kind: str, engine: str | None = None):
    return _as_kind(_open_netcdf(src, engine), kind, src.name)


def _write_netcdf(data, dest, kind: str, engine: str | None = None) -> None:
    write_netcdf(_check_kind(data, kind), dest, engine=engine)


def _read_zarr(src: Source, kind: str):
    return _as_kind(_open_zarr(src), kind, src.name)


def _write_zarr(data, dest, kind: str) -> None:
    write_zarr(_check_kind(data, kind), dest)


def _sniff_zarr(src: Source, kind: str | None) -> bool:
    path = src.path
    return (
        path is not None
        and path.is_dir()
        and any((path / f).exists() for f in _ZARR_FILES)
    )


_KINDS = ("velocity_model", "grid")

_FORMATS = (
    Format(
        name="netcdf",
        module="seis.io.xarray",
        description="NetCDF 3 or 4 (HDF5) grids and 3D velocity models",
        reads=_KINDS,
        writes=_KINDS,
        read=_read_netcdf,
        write=_write_netcdf,
        sniff=lambda src, kind: src.prefix().startswith((_HDF5, *_NETCDF3)),
        extensions=(".nc", ".nc4", ".cdf", ".netcdf", ".h5", ".hdf5"),
        aliases=("nc",),
        read_options=("engine",),
        write_options=("engine",),
    ),
    Format(
        name="zarr",
        module="seis.io.xarray",
        description="zarr store (a directory) of grids and 3D velocity models",
        reads=_KINDS,
        writes=_KINDS,
        read=_read_zarr,
        write=_write_zarr,
        sniff=_sniff_zarr,
        extensions=(".zarr",),
    ),
)
