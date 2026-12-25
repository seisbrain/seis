"""
Green's-function stores as zarr v3 groups (`seis.io.read_greens()`,
`seis.io.write_greens()`).

Layout: the manifest in the root group's attributes; ``model``, a group of
one array per model column; ``index``, a group of one array per index
column (``shape`` as text); ``blocks/<i>``, one group per block, laid out
as xarray does (the block as the variable ``data``, with its coordinates
and attributes).
"""

from __future__ import annotations

import ast
import functools
import importlib
import math
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from seis._patch import Patch, get_coord
from seis._patch._coords import as_given
from seis.greens._store import (
    _ALL_DIMS,
    CONVENTIONS,
    MODEL_COLUMNS,
    Store,
    _index_columns,
    _step,
    labels,
)
from seis.io import _netcdf
from seis.io._netcdf import Variable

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


def _zarr() -> Any:
    """The zarr module (an optional dependency, the ``io`` extra)."""
    _netcdf.require_zarr()
    return importlib.import_module("zarr")


def _chunks(block: Patch) -> tuple[int, ...]:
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
    from seis.io._source import creating_directory, require_path

    if not isinstance(store, Store):
        raise TypeError(
            f"write_greens takes a seis.greens.Store, not {type(store).__name__}"
        )
    zarr = _zarr()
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
        blocks = root.create_group("blocks")
        for i, block in enumerate(store):
            variables = _netcdf.variables_of({"data": block})
            for dim in set(block.dims) & set(_ALL_DIMS):
                exact = labels(store._handles[i], dim)
                variables[dim] = variables[dim]._replace(values=exact)
            _netcdf.write_zarr_group(
                blocks.create_group(str(i)), variables, {"data": _chunks(block)}
            )


class StoredBlock:
    """
    A block in a zarr store. Its labels and attrs are read when first used
    (``read`` keeps them), and its samples each time. It has the names of
    a `seis.Patch`, which `patch()` makes of it. ``window`` is the part of
    each dimension that it is, where not all.
    """

    def __init__(
        self,
        read: Callable[[], tuple[Variable, dict[str, Variable]]],
        window: dict[str, slice] | None = None,
    ):
        self._read = read
        self._window = window or {}

    def _part(self, dims: tuple[str, ...]) -> tuple[slice, ...]:
        return tuple(self._window.get(dim, slice(0, None)) for dim in dims)

    @property
    def dims(self) -> tuple[str, ...]:
        """The name of each axis."""
        return self._read()[0].dims

    @property
    def attrs(self) -> dict:
        """The metadata of the whole block."""
        return self._read()[0].attrs

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of samples along each dimension."""
        sizes = self._read()[0].values.shape
        parts = zip(sizes, self._part(self.dims), strict=True)
        return tuple(len(range(size)[part]) for size, part in parts)

    def get_array(self, name: str) -> np.ndarray:
        """The labels of a coordinate."""
        coord = self._read()[1][name]
        return coord.values[self._part(coord.dims)]

    def select(self, *, samples: bool, **ranges: tuple[int, int]) -> StoredBlock:
        """The part within a (start, stop) of the samples of each dimension."""
        assert samples
        window = dict(self._window)
        for dim, (start, stop) in ranges.items():
            first = window.get(dim, slice(0, None)).start
            window[dim] = slice(first + start, first + stop)
        return StoredBlock(self._read, window)

    def traces(self, nodes: np.ndarray) -> np.ndarray:
        """The traces at the nodes of a layered block
        (`seis.greens._store.traces()`), of which one chunk is held at a
        time."""
        nodes = nodes + [part.start for part in self._part(self.dims)[:3]]
        samples = self._read()[0].values
        size = samples.chunks[:3]
        chunks, held_by = np.unique(nodes // size, axis=0, return_inverse=True)
        out = np.empty((len(nodes), *self.shape[3:]), dtype=np.float32)
        for i, first in enumerate(chunks * size):
            rows = np.flatnonzero(held_by == i)
            box = tuple(slice(a, a + n) for a, n in zip(first, size, strict=True))
            out[rows] = samples[box][tuple((nodes[rows] - first).T)]
        return out

    def patch(self) -> Patch:
        """The block, read whole."""
        (dims, samples, attrs), coords = self._read()
        coords = {n: c._replace(values=self.get_array(n)) for n, c in coords.items()}
        for dim in set(dims) & set(_ALL_DIMS):
            coords[dim] = coords[dim]._replace(values=as_given(coords[dim].values))
        lags = self.get_array("time")
        step = _step(lags)
        if not math.isnan(step):  # (the step itself, not one found again)
            even = get_coord(start=lags[0], step=step, shape=len(lags))
            coords["time"] = coords["time"]._replace(values=even)
        read = Variable(dims, np.asarray(samples[self._part(dims)]), attrs)
        return _netcdf.patch_of(read, coords)


def _open_block(root, location: str) -> tuple[Variable, dict[str, Variable]]:
    samples, coords = _netcdf.split(_netcdf.zarr_variables(root[location]), {})
    return samples["data"], {name: _netcdf.loaded(c) for name, c in coords.items()}


def _column(root, group: str, name: str) -> np.ndarray:
    return np.asarray(root[f"{group}/{name}"][:])


def read_greens(path) -> Store:
    """
    Open a Green's-function store written by `write_greens()`, lazily.

    Needs the ``seis[io]`` extra. The manifest, model and index are read
    at once. A block is opened when it is first used: ``store[i]`` reads it
    whole, and `seis.greens.seismograms()` the traces it needs.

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
        If ``path`` is not a store, or one of another version of seis: compute
        that again.
    """
    zarr = _zarr()
    # Absolute: blocks open later, whatever the working directory is then.
    path = os.path.abspath(os.fspath(path))
    if not os.path.isdir(path):
        raise ValueError(f"a Green's-function store is a directory, not {path}")
    try:
        root = zarr.open_group(path, mode="r")
    except Exception as e:  # (zarr raises several kinds on bad stores)
        raise ValueError(f"{path}: not a zarr store: {e}") from e
    attrs = dict(root.attrs)
    held = str(attrs.get("conventions"))
    if not held.startswith("seis-greens-"):
        raise ValueError(f"{path}: not a Green's-function store")
    if held != CONVENTIONS:
        raise ValueError(
            f"{path}: a Green's-function store of another version of seis, with "
            f"other names ({held}, not {CONVENTIONS}): compute it again"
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
        StoredBlock(functools.cache(functools.partial(_open_block, root, loc)))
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
