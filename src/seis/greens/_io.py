"""
Green's-function stores as zarr v3 groups (`seis.io.read_greens()`,
`seis.io.write_greens()`).

Layout: the manifest in the root group's attributes; ``model``, a group of
one array per model column; ``index``, a group of one array per index
column (``shape`` as text); ``blocks/<i>``, one group per block, written
by xarray (the block as the variable ``data``, with its coordinates and
attributes).
"""

from __future__ import annotations

import ast
import functools
import os
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import xarray as xr

if TYPE_CHECKING:
    import zarr

from seis.greens._store import (
    CONVENTIONS,
    MODEL_COLUMNS,
    Store,
    _frozen,
    _index_columns,
)

#: Blocks are chunked by one source depth (or source z) and this many
#: distances (or source x), whole along the other dims.
CHUNK_DISTANCES = 16

_TEXT_COLUMNS = (
    "geometry",
    "quantity",
    "source",
    "station",
    "components",
    "grid_id",
    "location",
)


def _require_zarr() -> None:
    from seis.io.xarray import _require_zarr as require

    require()


def _chunks(block: xr.DataArray) -> tuple[int, ...]:
    chunks = list(block.shape)
    if block.attrs.get("geometry") == "layered":
        chunks[0] = 1
        chunks[2] = min(CHUNK_DISTANCES, chunks[2])
    else:
        chunks[2] = 1
        chunks[4] = min(CHUNK_DISTANCES, chunks[4])
    return tuple(chunks)


def write_greens(store: Store, path) -> None:
    """
    Write a Green's-function store as a new zarr v3 store.

    Needs the ``seis[io]`` extra. The store is written next to ``path``
    and renamed into place when complete.

    Parameters
    ----------
    store : seis.greens.Store
        The store.
    path : str or os.PathLike
        The new zarr store (a directory).

    Raises
    ------
    FileExistsError
        If ``path`` exists.
    ImportError
        If zarr is not installed.
    TypeError
        If ``store`` is not a `seis.greens.Store`.
    """
    import zarr

    from seis.io._source import creating_directory, require_path

    if not isinstance(store, Store):
        raise TypeError(
            f"write_greens takes a seis.greens.Store, not {type(store).__name__}"
        )
    _require_zarr()
    dest = require_path(path, "a zarr store")
    index = store._index.copy()
    index["location"] = [f"blocks/{i}" for i in range(len(store))]
    with creating_directory(dest) as tmp:
        root = zarr.open_group(str(tmp), mode="w-", zarr_format=3)
        manifest = dict(store.manifest)
        root.attrs.update({k: v for k, v in manifest.items()})
        model = root.create_group("model")
        for col in MODEL_COLUMNS:
            values = store._model[col].to_numpy(np.float64)
            model.create_array(col, data=values)
        group = root.create_group("index")
        for col in index.columns:
            values = index[col]
            if col == "shape":
                values = values.map(lambda s: repr(tuple(s)))
            if col in (*_TEXT_COLUMNS, "shape"):
                group.create_array(col, data=np.array(values.tolist(), dtype=str))
            else:
                group.create_array(col, data=values.to_numpy(np.float64))
        root.create_group("blocks")
        for i in range(len(store)):
            block = store._block(i).load()
            ds = block.to_dataset(name="data")
            encoding = {name: {"_FillValue": None} for name in ds.variables}
            encoding["data"]["chunks"] = _chunks(block)
            ds.to_zarr(
                str(tmp),
                group=f"blocks/{i}",
                mode="w-",
                consolidated=False,
                zarr_format=3,
                encoding=encoding,
            )


def _open_block(path: str, group: str) -> xr.DataArray:
    # Uncached: each read of the values is a new array, so no caller can
    # change what the store reads next.
    ds = xr.open_dataset(
        path,
        engine="zarr",
        group=group,
        chunks=None,
        consolidated=False,
        cache=False,
    )
    block = ds["data"].rename(None)
    block.attrs = {
        k: (v.item() if isinstance(v, np.generic) else v)
        for k, v in block.attrs.items()
    }
    names = [
        d
        for d in ("component", "source_component", "receiver_component")
        if d in block.dims
    ]
    coords: dict[str, Any] = {d: block[d].values.astype(object) for d in names}
    for name in ("t0", "static"):
        coords[name] = (
            block[name].dims,
            _frozen(block[name].values, block[name].dtype),
        )
    return block.assign_coords(coords)


def _column(root, group: str, name: str) -> np.ndarray:
    array = cast("zarr.Array", root[f"{group}/{name}"])
    return np.asarray(array[:])


def read_greens(path) -> Store:
    """
    Open a Green's-function store written by `write_greens()`, lazily.

    Needs the ``seis[io]`` extra. The manifest, model and index are read
    at once; a block is opened when it is used, and only the parts of it
    used are read.

    Parameters
    ----------
    path : str or os.PathLike
        The zarr store (a directory).

    Returns
    -------
    seis.greens.Store
        The store; its index's ``location`` is each block's group.

    Raises
    ------
    ImportError
        If zarr is not installed.
    ValueError
        If ``path`` is not a store of the conventions `CONVENTIONS`.
    """
    import zarr

    _require_zarr()
    # Absolute: blocks open later, whatever the working directory is then.
    path = os.path.abspath(os.fspath(path))
    if not os.path.isdir(path):
        raise ValueError(f"a Green's-function store is a directory, not {path}")
    try:
        root = zarr.open_group(path, mode="r")
    except Exception as e:  # (zarr raises several kinds on bad stores)
        raise ValueError(f"{path}: not a zarr store: {e}") from e
    attrs = dict(root.attrs)
    if attrs.get("conventions") != CONVENTIONS:
        raise ValueError(
            f"{path}: not a Green's-function store of conventions {CONVENTIONS!r}"
        )
    model = pd.DataFrame({c: _column(root, "model", c) for c in MODEL_COLUMNS})
    columns = {}
    for col in _index_columns():
        values = _column(root, "index", col)
        if col == "shape":
            columns[col] = [ast.literal_eval(str(v)) for v in values]
        elif col in _TEXT_COLUMNS:
            columns[col] = [str(v) for v in values]
        else:
            columns[col] = values.astype(np.float64)
    index = pd.DataFrame(columns, columns=_index_columns())
    handles = [
        functools.cache(functools.partial(_open_block, path, loc))
        for loc in index["location"]
    ]
    manifest = {
        key: attrs.get(key)
        for key in (
            "engine",
            "engine_version",
            "parameters",
            "seis_version",
            "projection",
            "conventions",
            "store_id",
        )
    }
    return Store._from_parts(handles, index, manifest, model)
