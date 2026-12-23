"""
NetCDF and zarr files of patches, in the layout that xarray writes and opens,
and those of them that hold grids and 3D velocity models (`seis.core.grid`,
`seis.core.velocity`).

A file holds each patch as a variable with a name, the coordinates of all of
them as variables too, and attrs of its own. Patches of one file share their
coordinates. A coordinate that is no dimension is named in the attr
``coordinates`` of each variable it belongs to, and the units of samples and
labels are the attr ``units``. Samples are read whole, and written without a
fill value, so every bit pattern (NaN payloads of packed angle words included)
reads back unchanged.

NetCDF 3 is read and written with scipy, which is always installed, NetCDF 4
(HDF5) with h5netcdf and h5py, and zarr with zarr: ``pip install 'seis[io]'``.
"""

from __future__ import annotations

import importlib.util
import io
from base64 import b64decode
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool, get_coord
from seis._patch._convert import labelled, of_labelled
from seis.core.grid import geometry
from seis.core.velocity import check_velocity_model, is_layered
from seis.io._format import Format
from seis.io._source import (
    COMPRESSIONS,
    Source,
    creating_directory,
    open_source,
    replacing,
    require_path,
)

HDF5 = b"\x89HDF\r\n\x1a\n"
_CDF = (b"CDF\x01", b"CDF\x02", b"CDF\x05")
_ZARR_FILES = ("zarr.json", ".zgroup", ".zarray", ".zattrs", ".zmetadata")
_EXTRA = "pip install 'seis[io]'"

#: Attrs that say how the values of a variable are stored.
_FILLS = ("_FillValue", "missing_value")
_PACKINGS = ("scale_factor", "add_offset", "_Unsigned")

#: The integers NetCDF 3 lacks, and those that xarray writes in their place.
_NETCDF3 = {
    "int64": "int32",
    "uint64": "int32",
    "uint32": "int32",
    "uint16": "int16",
    "uint8": "int8",
}


class Variable(NamedTuple):
    """A variable of a file."""

    dims: tuple[str, ...]
    values: Any  # (an array, or a zarr array that is not read yet)
    attrs: dict


def _installed(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


def require_zarr() -> None:
    """Raise unless zarr is installed."""
    if not _installed("zarr"):
        raise ImportError(f"zarr stores need the zarr package: {_EXTRA}")


def _require_netcdf4(what: str) -> None:
    if not _installed("h5netcdf", "h5py"):
        raise ImportError(f"{what} needs h5netcdf and h5py: {_EXTRA}")


# ---------------------------------------------------------------- patches


def split(variables: dict[str, Variable], attrs: dict) -> tuple[dict, dict]:
    """The variables of a file that hold samples, and its coordinates: those
    named as their dimension, and those an attr ``coordinates`` names."""
    named = {name for name, v in variables.items() if v.dims == (name,)}
    for held in (attrs, *(v.attrs for v in variables.values())):
        named |= set(str(held.get("coordinates", "")).split())
    coords = {name: v for name, v in variables.items() if name in named}
    return {n: v for n, v in variables.items() if n not in named}, coords


def patch_of(variable: Variable, coords: dict[str, Variable]) -> Patch:
    """The patch of a variable, with the coordinates along its dimensions."""
    own = {n: c for n, c in coords.items() if set(c.dims) <= set(variable.dims)}
    attrs = {k: v for k, v in variable.attrs.items() if k != "coordinates"}
    return of_labelled(Patch, variable.values, variable.dims, own, attrs)


def _patches(variables: dict[str, Variable], attrs: dict) -> tuple[dict, dict]:
    samples, coords = split(variables, attrs)
    patches = {name: patch_of(v, coords) for name, v in samples.items()}
    return patches, {k: v for k, v in attrs.items() if k != "coordinates"}


def _plain(name: str, variable: Variable) -> Variable:
    """A variable whose values are what they say, in this machine's byte order
    and texts of characters joined, without the attrs that said so."""
    dims, values, attrs = variable
    if values.dtype == "S1":  # (the last dimension counts the bytes of a text)
        dims, width = dims[:-1], values.shape[-1]
        joined = np.ascontiguousarray(values).view(f"S{width}")
        values = np.strings.decode(joined[..., 0], "utf-8")
        attrs = {k: v for k, v in attrs.items() if k != "_Encoding"}
    if not values.dtype.isnative:
        values = values.astype(values.dtype.newbyteorder("="))
    fills = [attrs[k] for k in _FILLS if k in attrs]
    if (
        any(k in attrs for k in _PACKINGS)
        or " since " in str(attrs.get("units"))
        or any(np.any(values == fill) for fill in fills)
    ):
        raise ValueError(
            f"{name} holds packed values, missing values or dates, which are not "
            "read: write the values as numbers without a _FillValue"
        )
    return Variable(dims, values, {k: v for k, v in attrs.items() if k not in _FILLS})


def variables_of(patches: Mapping[str, Patch]) -> dict[str, Variable]:
    """The variables that hold patches by name, their coordinates first."""
    coords: dict[str, Variable] = {}
    samples = {}
    for name, patch in patches.items():
        own, attrs = labelled(patch)
        for key, given in own.items():
            coord = Variable(*given)
            there = coords.setdefault(key, coord)
            if there.dims != coord.dims or not np.array_equal(
                there.values, coord.values
            ):
                raise ValueError(f"{key} differs between the patches of one file")
        beside = sorted(set(own) - set(patch.dims))
        if beside:
            attrs["coordinates"] = " ".join(beside)
        samples[name] = Variable(patch.dims, patch.data, attrs)
    for name in coords.keys() & samples.keys():
        raise ValueError(f"{name} names a coordinate too: give the patch another name")
    variables = coords | samples
    for name, variable in variables.items():
        dtype = variable.values.dtype
        if dtype.kind not in "iufU":
            raise ValueError(f"{name}: these files hold numbers and text, not {dtype}")
    return variables


def _attr(value):
    """An attr as read: numbers and text as Python's, several as a tuple."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray | np.generic):
        value = value.tolist()
    return tuple(value) if isinstance(value, list) else value


def _attrs(attrs: Mapping) -> dict:
    return {name: _attr(value) for name, value in attrs.items()}


# ----------------------------------------------------------------- NetCDF


def _read_netcdf3(target) -> tuple[dict[str, Variable], dict]:
    from scipy.io import netcdf_file

    with netcdf_file(target, "r", mmap=False) as file:
        variables = {}
        for name, held in file.variables.items():
            attrs = _attrs(held._attributes)
            variables[name] = Variable(tuple(held.dimensions), held.data, attrs)
        return variables, _attrs(file._attributes)


def _write_netcdf3(path, variables: dict[str, Variable], attrs: dict) -> None:
    from scipy.io import netcdf_file

    with netcdf_file(path, "w", version=2) as file:
        for name, (dims, values, own) in variables.items():
            own = dict(own)
            if values.dtype.kind == "U":
                values = np.strings.encode(values, "utf-8")
                width = values.dtype.itemsize
                values = values[..., None].view("S1")
                dims, own["_Encoding"] = (*dims, f"string{width}"), "utf-8"
            else:
                values = _netcdf3(name, values)
            for dim, size in zip(dims, values.shape, strict=True):
                if not size:  # (0 says that an axis grows, only the first may)
                    raise ValueError(
                        f"{dim}: NetCDF 3 has no axis without samples; write NetCDF 4"
                    )
                if dim not in file.dimensions:
                    file.createDimension(dim, size)
            held = file.createVariable(name, values.dtype, dims)
            held.data[...] = values
            _set_netcdf3(held, own)
        _set_netcdf3(file, attrs)


def _netcdf3(name: str, values: np.ndarray) -> np.ndarray:
    """Numbers in a type NetCDF 3 has."""
    out = values.astype(_NETCDF3.get(values.dtype.name, values.dtype), copy=False)
    if out is not values and not np.array_equal(out, values):
        raise ValueError(f"{name}: integers too large for NetCDF 3; write NetCDF 4")
    return out


def _set_netcdf3(held, attrs: dict) -> None:
    for name, value in attrs.items():
        if not isinstance(value, str):
            value = _netcdf3(name, np.atleast_1d(value))
        setattr(held, name, value)


def _read_netcdf4(target) -> tuple[dict[str, Variable], dict]:
    import h5netcdf

    with h5netcdf.File(target, "r", decode_vlen_strings=True) as file:
        variables = {
            name: Variable(tuple(v.dimensions), np.asarray(v[...]), _attrs(v.attrs))
            for name, v in file.variables.items()
        }
        return variables, _attrs(file.attrs)


def _hdf5_attr(value):
    """An attr as h5netcdf takes it: several texts of any length each."""
    import h5py

    if isinstance(value, tuple) and all(isinstance(v, str) for v in value):
        return np.array(value, dtype=h5py.string_dtype())
    return value


def _write_netcdf4(path, variables: dict[str, Variable], attrs: dict) -> None:
    import h5netcdf
    import h5py

    with h5netcdf.File(path, "w") as file:
        for name, (dims, values, own) in variables.items():
            for dim, size in zip(dims, values.shape, strict=True):
                if dim not in file.dimensions:
                    file.dimensions[dim] = size
            text = values.dtype.kind == "U"
            dtype = h5py.string_dtype() if text else values.dtype
            held = file.create_variable(name, dims, dtype)
            held[...] = values.astype(object) if text else values
            held.attrs.update({k: _hdf5_attr(v) for k, v in own.items()})
        file.attrs.update({k: _hdf5_attr(v) for k, v in attrs.items()})


def _netcdf_variables(src: Source) -> tuple[dict[str, Variable], dict]:
    target = src.path if src.path is not None else io.BytesIO(src.data())
    if src.prefix().startswith(HDF5):
        _require_netcdf4(f"{src.name} is a NetCDF 4 (HDF5) file, which")
        return _read(_read_netcdf4, target, src.name)
    return _read(_read_netcdf3, target, src.name)


def _read(read: Callable, target, name: str) -> tuple[dict[str, Variable], dict]:
    try:
        variables, attrs = read(target)
        return {n: _plain(n, v) for n, v in variables.items()}, attrs
    except Exception as e:  # (the libraries raise many kinds on bad files)
        raise ValueError(f"{name}: not a readable file of patches: {e}") from e


def read_netcdf(source) -> tuple[dict[str, Patch], dict]:
    """
    Read a NetCDF file, version 3 or 4.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object
        The file, compressed or not.

    Returns
    -------
    patches : dict of str to seis.Patch
        The patches by the names of their variables.
    attrs : dict
        The attrs of the file.

    Raises
    ------
    ImportError
        For NetCDF 4 without h5netcdf and h5py.
    ValueError
        If it cannot be read.
    """
    return _patches(*_netcdf_variables(open_source(source)))


def write_netcdf(
    patches: Mapping[str, Patch],
    path,
    *,
    attrs: Mapping | None = None,
    engine: str | None = None,
) -> None:
    """
    Write patches to a NetCDF file, atomically.

    Parameters
    ----------
    patches : mapping of str to seis.Patch
        The patches by the names of their variables. Coordinates of one name
        must be the same.
    path : str or os.PathLike
        The file.
    attrs : mapping, optional
        The attrs of the file.
    engine : {"h5netcdf", "scipy"}, optional
        What writes it: NetCDF 4 or 3. NetCDF 4 where h5netcdf is installed
        if None.

    Raises
    ------
    ImportError
        For NetCDF 4 without h5netcdf and h5py.
    ValueError
        If ``path`` has a compression suffix, or the format cannot hold the
        patches.
    """
    dest = require_path(path, "NetCDF")
    if dest.suffix.lower() in COMPRESSIONS:
        raise ValueError(
            f"NetCDF files are written uncompressed, not as {dest.name} (NetCDF 4 "
            "compresses variables internally)"
        )
    if engine is None:
        engine = "h5netcdf" if _installed("h5netcdf", "h5py") else "scipy"
    if engine not in ("h5netcdf", "scipy"):
        raise ValueError(f"engine: must be 'h5netcdf' or 'scipy', got {engine!r}")
    if engine == "h5netcdf":
        _require_netcdf4("NetCDF 4")
    write = _write_netcdf4 if engine == "h5netcdf" else _write_netcdf3
    variables = variables_of(patches)
    with replacing(dest) as tmp:
        write(tmp, variables, dict(attrs or {}))


# ------------------------------------------------------------------- zarr


def zarr_variables(group) -> dict[str, Variable]:
    """The variables of a zarr group, their values not read yet."""
    variables = {}
    for name, array in sorted(group.arrays()):
        attrs = _attrs(array.attrs)
        if array.metadata.zarr_format == 2:
            dims = attrs.pop("_ARRAY_DIMENSIONS", ())
            if array.fill_value:  # (0 is what zarr gives where nothing was said)
                attrs["_FillValue"] = array.fill_value
        else:
            dims = array.metadata.dimension_names or ()
            fill = attrs.get("_FillValue")
            if isinstance(fill, str) and array.dtype.kind == "f":  # (as xarray says it)
                attrs["_FillValue"] = np.frombuffer(b64decode(fill), "<f8")[0]
        variables[name] = Variable(tuple(dims), array, attrs)
    return variables


def loaded(variable: Variable) -> Variable:
    """A variable of `zarr_variables()` with its values read."""
    return variable._replace(values=np.asarray(variable.values[...]))


def write_zarr_group(
    group, variables: dict[str, Variable], chunks: Mapping | None = None
) -> None:
    """Write variables to an empty zarr group, in chunks of the shape given by
    name or else of zarr's choice."""
    chunks = chunks or {}
    for name, (dims, values, attrs) in variables.items():
        array = group.create_array(
            name,
            shape=values.shape,
            dtype=str if values.dtype.kind == "U" else values.dtype,
            chunks=chunks.get(name, "auto"),
            dimension_names=dims or None,
            attributes=attrs,
            # (a chunk of the fill value alone would lose a NaN's payload)
            config={"write_empty_chunks": True},
        )
        array[...] = values


def read_zarr(path) -> tuple[dict[str, Patch], dict]:
    """
    Read a zarr store.

    Parameters
    ----------
    path : str or os.PathLike
        The store, a directory.

    Returns
    -------
    patches, attrs
        As `read_netcdf()`.

    Raises
    ------
    ImportError
        If zarr is not installed.
    ValueError
        If ``path`` is not a directory or cannot be read.
    """
    return _patches(*_zarr_variables(open_source(path)))


def _zarr_variables(src: Source) -> tuple[dict[str, Variable], dict]:
    require_zarr()
    if not src.is_dir:
        raise ValueError(f"a zarr store is a directory, not {src.name}")
    return _read(_read_zarr, src.path, src.name)


def _read_zarr(path) -> tuple[dict[str, Variable], dict]:
    import zarr

    group = zarr.open_group(str(path), mode="r")
    variables = {name: loaded(v) for name, v in zarr_variables(group).items()}
    return variables, _attrs(group.attrs)


def write_zarr(
    patches: Mapping[str, Patch], path, *, attrs: Mapping | None = None
) -> None:
    """
    Write patches as a new zarr store, complete or not at all.

    Parameters
    ----------
    patches : mapping of str to seis.Patch
        As `write_netcdf()`.
    path : str or os.PathLike
        The new store, a directory.
    attrs : mapping, optional
        The attrs of the store.

    Raises
    ------
    FileExistsError
        If ``path`` exists.
    ImportError
        If zarr is not installed.
    """
    require_zarr()
    import zarr

    dest = require_path(path, "a zarr store")
    variables = variables_of(patches)
    with creating_directory(dest) as tmp:
        group = zarr.open_group(str(tmp), mode="w-", attributes=dict(attrs or {}))
        write_zarr_group(group, variables)


# ------------------------------------------------ grids and velocity models

#: The names of travel-time grids and their take-off angles in a file. Those
#: of a model are its quantities, and any other grid has xarray's name for an
#: array without one.
_NAMES = {"TIME": "time", "TIME2D": "time", "ANGLE": "angles", "ANGLE2D": "angles"}
_UNNAMED = "__xarray_dataarray_variable__"

#: The attrs that a file states for all its grids too.
_SHARED = ("projection", "nll_transform", "station", "source", "phase", "x0", "dx")


def _of_kind(variables: dict[str, Variable], attrs: dict, kind: str, name: str):
    """The spool of the grids of a file, or its velocity model, checked: a
    spool, or a table for the 1D models that older files hold."""
    model: pd.DataFrame | Spool
    dims = {v.dims for v in variables.values() if v.dims}
    if kind == "velocity_model" and dims == {("depth",)}:
        model = pd.DataFrame({n: v.values for n, v in variables.items() if v.dims})
        model.attrs["name"] = str(attrs.get("name", "seis"))
    else:
        patches, attrs = _patches(variables, attrs)
        # (zarr lists its arrays in any order: times before angles, vp before vs)
        names = sorted(patches, key=lambda name: (name == "angles", name))
        model = Spool([_grid(name, patches[name], attrs) for name in names])
    if kind == "grid":
        return model
    try:
        return check_velocity_model(model)
    except ValueError as e:
        dimensions = "1D" if is_layered(model) else "3D"
        raise ValueError(f"{name}: not a {dimensions} velocity model: {e}") from e


def _grid(name: str, patch: Patch, shared: dict) -> Patch:
    """The grid that a variable holds, on nodes of the spacing it states where
    its labels have that spacing (those of a part taken with a step have not)."""
    attrs = shared | dict(patch.attrs)
    if name in ("vp", "vs"):
        velocity = {"grid_type": "VELOCITY_METERS", "data_units": "m/s"}
        attrs = {"quantity": name} | velocity | attrs
    coords = {n: (patch.coords.dim_map[n], c) for n, c in patch.coords.items()}
    for dim, step in zip(patch.dims, attrs.pop("spacing", ()), strict=False):
        held = patch.get_coord(dim)
        even = get_coord(start=held.min(), step=step, shape=len(held), units=held.units)
        if np.allclose(even.values, held.values, rtol=0, atol=1e-5 * abs(float(step))):
            coords[dim] = ((dim,), even)
    return Patch(patch.data, coords, patch.dims, attrs)


def _named(grids, kind: str) -> tuple[dict[str, Patch], dict]:
    """The patches and attrs of a file of grids."""
    if kind == "velocity_model":
        if is_layered(grids):
            raise ValueError(
                "a 1D velocity model is a table, written as csv or parquet; netcdf "
                "and zarr hold 3D models"
            )
        check_velocity_model(grids)
    if not isinstance(grids, Patch | Spool | list | tuple):
        raise TypeError(
            f"a grid is a seis.Patch or a seis.Spool, not {type(grids).__name__}"
        )
    named: dict[str, Patch] = {}
    attrs: dict = {}
    for grid in [grids] if isinstance(grids, Patch) else grids:
        spacing = geometry(grid)[1]
        attrs = {k: v for k in _SHARED if (v := grid.attrs.get(k)) is not None}
        name = _NAMES.get(grid.attrs["grid_type"], _UNNAMED)
        name = grid.attrs.get("quantity") or name
        if name in named:
            raise ValueError(
                "a file holds one grid, one travel-time grid and its angles, or one "
                "3D model: select the grids of one station and phase"
            )
        named[name] = grid.update_attrs(spacing=spacing, quantity=None)
    return named, attrs


def _write_netcdf(data, dest, kind: str, engine: str | None = None) -> None:
    patches, attrs = _named(data, kind)
    write_netcdf(patches, dest, attrs=attrs, engine=engine)


def _write_zarr(data, dest, kind: str) -> None:
    patches, attrs = _named(data, kind)
    write_zarr(patches, dest, attrs=attrs)


def _sniff_zarr(src: Source, kind: str | None) -> bool:
    path = src.path
    return (
        path is not None
        and path.is_dir()
        and any((path / name).exists() for name in _ZARR_FILES)
    )


_KINDS = ("velocity_model", "grid")

_FORMATS = (
    Format(
        name="netcdf",
        module="seis.io",
        description="NetCDF 3 or 4 (HDF5) grids and 3D velocity models",
        reads=_KINDS,
        writes=_KINDS,
        read=lambda src, kind: _of_kind(*_netcdf_variables(src), kind, src.name),
        write=_write_netcdf,
        sniff=lambda src, kind: src.prefix().startswith((HDF5, *_CDF)),
        extensions=(".nc", ".nc4", ".cdf", ".netcdf", ".h5", ".hdf5"),
        aliases=("nc",),
        write_options=("engine",),
    ),
    Format(
        name="zarr",
        module="seis.io",
        description="zarr store (a directory) of grids and 3D velocity models",
        reads=_KINDS,
        writes=_KINDS,
        read=lambda src, kind: _of_kind(*_zarr_variables(src), kind, src.name),
        write=_write_zarr,
        sniff=_sniff_zarr,
        extensions=(".zarr",),
    ),
)
