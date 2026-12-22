"""
The Green's-function store: blocks of basis traces, a block index and a
manifest (`Store`), with `layered_block()`, `concat()` and
`check()`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import operator
import types
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from seis._patch import Patch, get_coord
from seis._patch._coords import as_given

if TYPE_CHECKING:
    from seis.greens._io import StoredBlock

CONVENTIONS = "seis-greens-1"
"""The conventions a store follows (`Store.manifest`)."""

LAYERED_DIMS = ("source_depth", "receiver_depth", "distance", "component", "time")
"""The dims of a layered block, in order."""

DIMS_3D = (
    "receiver_component",
    "source_component",
    "source_z",
    "source_y",
    "source_x",
    "time",
)
"""The dims of a 3D block, in order."""

MOMENT_COMPONENTS = (
    "ZSS",
    "RSS",
    "TSS",
    "ZDS",
    "RDS",
    "TDS",
    "ZDD",
    "RDD",
    "ZEX",
    "REX",
)
"""The basis components of moment tensors in a layered block."""

FORCE_COMPONENTS = ("ZVF", "RVF", "ZHF", "RHF", "THF")
"""The basis components of forces in a layered block."""

RECEIVER_COMPONENTS_3D = ("E", "N", "Z")
"""The receiver components of a 3D block (x east, y north, z up)."""

SOURCE_COMPONENTS_3D = ("Mxx", "Myy", "Mzz", "Mxy", "Mxz", "Myz", "Fx", "Fy", "Fz")
"""The source components of a 3D block (x east, y north, z up)."""

MODEL_COLUMNS = ("top", "vp", "vs", "density", "qp", "qs")
"""The columns of a store's model (`Store.model`): m, m/s, kg/m³."""

BLOCK_ATTRS = ("geometry", "lead", "max_frequency", "quantity", "source")
"""The block attributes every block has."""

_SPATIAL = {
    "layered": ("source_depth", "receiver_depth", "distance"),
    "3d": ("source_z", "source_y", "source_x"),
}
_ALL_DIMS = (*_SPATIAL["layered"], *_SPATIAL["3d"], "time")
_ATTR_COLUMNS = (
    "geometry",
    "lead",
    "max_frequency",
    "quantity",
    "source",
    "station",
    "receiver_x",
    "receiver_y",
    "receiver_z",
    "components",
)


#: What a store keeps of a block: a patch, or a block on disk.
type _Handle = Patch | StoredBlock


# ------------------------------------------------------------------ blocks


def layered_block(
    data,
    *,
    source_depths,
    receiver_depths,
    distances,
    components: Sequence[str],
    dt: float,
    t0,
    static,
    max_frequency: float,
    lead: float,
) -> Patch:
    """
    Build one block of a layered store.

    Parameters
    ----------
    data : array_like
        Displacement for a step source (m per N·m, m per N for forces):
        shape (source depth, receiver depth, distance, component, time).
    source_depths, receiver_depths, distances : array_like of float
        The grid (m; depths positive down from the model's top, distance
        horizontal), each strictly increasing.
    components : sequence of str
        The basis components of the data's fourth axis (see
        `MOMENT_COMPONENTS` and `FORCE_COMPONENTS`).
    dt : float
        Sampling interval (s).
    t0 : array_like of float
        Time of each trace's first sample after the origin time (s):
        shape (source depth, receiver depth, distance).
    static : array_like of float
        The value after each trace's last sample (the static
        displacement): shape (source depth, receiver depth, distance,
        component).
    max_frequency : float
        The highest frequency the traces are accurate to (Hz), at most
        the Nyquist frequency.
    lead : float
        Time from each trace's first sample to the arrival its ``t0`` is
        set by (s, e.g. two samples before P), the same for every block
        of a store: interpolation aligns node traces on their first
        samples, so equal leads align their arrivals.

    Returns
    -------
    seis.Patch
        The block: float32, with dims `LAYERED_DIMS`, ``time`` the lag
        from ``t0`` (``0, dt, ...``), the coordinates ``t0`` and
        ``static`` along the dimensions they depend on, and the attrs
        ``geometry="layered"``, ``lead``, ``max_frequency``,
        ``quantity="displacement"`` and ``source="step"``.

    Raises
    ------
    ValueError
        If the shapes or values do not form a block (see `check()`).
    """
    values = np.array(data, dtype=np.float32)  # (a copy: the caller may write to data)
    if values.ndim != 5:
        raise ValueError(
            f"data must have 5 dims {LAYERED_DIMS}, not shape {values.shape}"
        )
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be positive and finite, not {dt}")
    spatial = LAYERED_DIMS[:3]
    block = Patch(
        values,
        coords={
            "source_depth": as_given(np.asarray(source_depths, dtype=np.float64)),
            "receiver_depth": as_given(np.asarray(receiver_depths, dtype=np.float64)),
            "distance": as_given(np.asarray(distances, dtype=np.float64)),
            "component": list(components),
            "time": get_coord(start=0.0, step=dt, shape=values.shape[-1]),
            "t0": (spatial, np.asarray(t0, dtype=np.float64)),
            "static": (LAYERED_DIMS[:4], np.asarray(static, dtype=np.float32)),
        },
        dims=LAYERED_DIMS,
        attrs={
            "geometry": "layered",
            "lead": float(lead),
            "max_frequency": float(max_frequency),
            "quantity": "displacement",
            "source": "step",
        },
    )
    _raise(_block_problems(block))
    return block


def _single(block: Patch) -> Patch:
    """The block with float32 samples."""
    if block.dtype == np.float32:
        return block
    return block.update(data=block.data.astype(np.float32))


def labels(block: _Handle, dim: str) -> np.ndarray:
    """The numbers that label a dimension. Lags are multiples of their step,
    from which the labels of a patch differ by rounding: the digests of
    stores and the output rate need the step itself."""
    if dim == "time" and isinstance(block, Patch):
        step = block.get_coord(dim).step
        if step is not None:
            return np.arange(block.shape[-1]) * float(step)
    return np.asarray(block.get_array(dim), dtype=np.float64)


def names(block: _Handle, dim: str) -> list[str]:
    """The text that labels a dimension."""
    return [str(name) for name in block.get_array(dim)]


def traces(block: _Handle, nodes: np.ndarray) -> np.ndarray:
    """The traces (node, component, time) at ``nodes``, rows of the indices of
    a source depth, a receiver depth and a distance."""
    if isinstance(block, Patch):
        return block.data[tuple(nodes.T)]
    return block.traces(nodes)


def _step(values: np.ndarray) -> float:
    """The step of evenly spaced values (NaN if not, or fewer than 2)."""
    if len(values) < 2:
        return math.nan
    d = np.diff(values)
    if np.allclose(d, d[0], rtol=1e-9, atol=0.0):
        return float(d[0])
    return math.nan


def _geometry(block: _Handle) -> str:
    return str(block.attrs.get("geometry", ""))


def _block_problems(block, where: str = "the block") -> list[str]:
    """What makes ``block`` no block of a store (structure, coordinates,
    attributes; values are not read)."""
    if not isinstance(block, Patch):
        return [f"{where} must be a seis.Patch, not {type(block).__name__}"]
    geometry = _geometry(block)
    if geometry not in _SPATIAL:
        return [f"{where}: geometry must be 'layered' or '3d', not {geometry!r}"]
    dims = LAYERED_DIMS if geometry == "layered" else DIMS_3D
    if block.dims != dims:
        return [f"{where}: dims must be {dims}, not {block.dims}"]
    coords = [(d, block.coords[d]) for d in dims]
    missing = [d for d, coord in coords if len(coord) and coord._raw.is_blank]
    if missing:
        return [f"{where}: it has no coordinate for {missing}"]
    problems = []
    if block.dtype != np.float32:
        problems.append(f"{where}: values must be float32, not {block.dtype}")
    if 0 in block.shape:
        problems.append(f"{where}: no dim may be empty (shape {block.shape})")
    for dim in _SPATIAL[geometry]:
        values = np.asarray(block.get_array(dim), dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0):
            problems.append(f"{where}: {dim} must be finite and increase strictly")
    if geometry == "layered" and np.any(block.get_array("distance") < 0):
        problems.append(f"{where}: distance must not be negative")
    time = np.asarray(block.get_array("time"), dtype=np.float64)
    if len(time) and time[0] != 0:
        problems.append(f"{where}: time is the lag from t0 and must start at 0")
    step = _step(time)
    if len(time) > 1 and not (step > 0):
        problems.append(f"{where}: time must be evenly sampled")
    if geometry == "layered":
        allowed = {"component": MOMENT_COMPONENTS + FORCE_COMPONENTS}
    else:
        allowed = {
            "receiver_component": RECEIVER_COMPONENTS_3D,
            "source_component": SOURCE_COMPONENTS_3D,
        }
    for dim, known in allowed.items():
        problems += _names(names(block, dim), known, f"{where}: {dim}")
    spatial = _SPATIAL[geometry]
    static_dims = (*spatial, "component") if geometry == "layered" else block.dims[:-1]
    for name, want in (("t0", spatial), ("static", static_dims)):
        if name not in block.coords:
            problems.append(f"{where}: it has no {name} coordinate")
        elif block.coords.dim_map[name] != tuple(want):
            problems.append(f"{where}: {name} must have dims {tuple(want)}")
    attrs = block.attrs
    for key in BLOCK_ATTRS:
        if key not in attrs:
            problems.append(f"{where}: it has no {key} attribute")
    if attrs.get("quantity", "displacement") != "displacement":
        problems.append(f"{where}: quantity must be 'displacement'")
    if attrs.get("source", "step") != "step":
        problems.append(f"{where}: source must be 'step'")
    lead = attrs.get("lead", 0.0)
    if not (isinstance(lead, int | float) and math.isfinite(lead) and lead >= 0):
        problems.append(f"{where}: lead must be finite and at least 0, not {lead!r}")
    fmax = attrs.get("max_frequency", 1.0)
    nyquist = 0.5 / step if step > 0 else math.inf
    if not (isinstance(fmax, int | float) and 0 < fmax <= nyquist * (1 + 1e-9)):
        problems.append(
            f"{where}: max_frequency must be positive and at most the Nyquist "
            f"frequency ({nyquist} Hz), not {fmax!r}"
        )
    if geometry == "3d":
        if not isinstance(attrs.get("station"), str) or not attrs["station"]:
            problems.append(
                f"{where}: a 3D block needs a station attribute (NET.STA.LOC)"
            )
        for key in ("receiver_x", "receiver_y", "receiver_z"):
            value = attrs.get(key)
            if not (isinstance(value, int | float) and math.isfinite(value)):
                problems.append(f"{where}: a 3D block needs a finite {key} attribute")
    return problems


def _names(given: list[str], allowed: tuple, what: str) -> list[str]:
    problems = []
    unknown = [n for n in given if n not in allowed]
    if unknown:
        problems.append(f"{what}: unknown names {unknown}; allowed are {list(allowed)}")
    if len(set(given)) != len(given):
        problems.append(f"{what}: names repeat")
    return problems


def _raise(problems: list[str]) -> None:
    if problems:
        raise ValueError("; ".join(problems))


# ------------------------------------------------------------------- index


def _index_row(block: _Handle, location: str) -> dict:
    row: dict[str, Any] = {}
    for dim in _ALL_DIMS:
        if dim in block.dims:
            values = labels(block, dim)
            row[f"{dim}_min"] = float(values[0])
            row[f"{dim}_max"] = float(values[-1])
            row[f"{dim}_step"] = _step(values)
        else:
            row[f"{dim}_min"] = row[f"{dim}_max"] = row[f"{dim}_step"] = math.nan
    attrs = block.attrs
    geometry = _geometry(block)
    row["geometry"] = geometry
    row["lead"] = float(attrs["lead"])
    row["max_frequency"] = float(attrs["max_frequency"])
    row["quantity"] = str(attrs["quantity"])
    row["source"] = str(attrs["source"])
    row["station"] = str(attrs.get("station", "")) if geometry == "3d" else ""
    for key in ("receiver_x", "receiver_y", "receiver_z"):
        row[key] = float(attrs[key]) if geometry == "3d" else math.nan
    dim = "component" if geometry == "layered" else "source_component"
    row["components"] = ",".join(names(block, dim))
    row["grid_id"] = _grid_id(block)
    row["shape"] = tuple(int(n) for n in block.shape)
    row["location"] = location
    return row


def _grid_id(block: _Handle) -> str:
    """BLAKE2b digest (hex) of a block's grid: its spatial coordinates,
    component names and time sampling (the index keeps only their ends
    and steps)."""
    h = hashlib.blake2b(digest_size=16)
    for dim in block.dims:
        h.update(dim.encode())
        if dim in _ALL_DIMS:
            h.update(labels(block, dim).tobytes())
        else:
            h.update(repr(names(block, dim)).encode())
    return h.hexdigest()


def _index_columns() -> list[str]:
    cols = [f"{d}_{s}" for d in _ALL_DIMS for s in ("min", "max", "step")]
    return [*cols, *_ATTR_COLUMNS, "grid_id", "shape", "location"]


def _index(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=_index_columns())
    for col in _index_columns():
        numeric = col.endswith(("_min", "_max", "_step")) or col.startswith("receiver_")
        if numeric or col in ("lead", "max_frequency"):
            df[col] = df[col].astype(np.float64)
    return df


def _check_leads(index: pd.DataFrame) -> None:
    """Raise unless every block has one lead: interpolation between blocks
    aligns their traces on their first samples."""
    leads = sorted(set(index["lead"].tolist()))
    if len(leads) > 1 and leads[-1] - leads[0] > 1e-9 * max(leads[-1], 1e-9):
        raise ValueError(
            f"the blocks have different leads ({', '.join(map(str, leads))} s): "
            "interpolation between them would misalign their arrivals; compute "
            f"the stores with one lead (e.g. greens.wholespace.compute(..., "
            f"lead={leads[-1]}))"
        )


# ------------------------------------------------------------------- model


def _model_table(model) -> pd.DataFrame:
    if model is None:
        return pd.DataFrame({c: np.empty(0) for c in MODEL_COLUMNS})
    if not isinstance(model, pd.DataFrame):
        raise TypeError(
            "model must be a DataFrame of layers (seis.core.velocity.layered_model()), "
            f"not {type(model).__name__}"
        )
    missing = [c for c in MODEL_COLUMNS if c not in model.columns]
    if missing:
        raise ValueError(f"model: it has no column {', '.join(missing)}")
    out = pd.DataFrame(
        {c: model[c].to_numpy(dtype=np.float64, copy=True) for c in MODEL_COLUMNS}
    )
    if np.any(np.isnan(out.to_numpy())):
        raise ValueError("model: values must not be NaN")
    top = out["top"].to_numpy()
    if np.any(np.diff(top) <= 0):
        raise ValueError("model: top must increase strictly")
    return out


# ---------------------------------------------------------------- store id


def _store_id(index: pd.DataFrame, model: pd.DataFrame, manifest: Mapping) -> str:
    """BLAKE2b digest (hex) of the index (the blocks' grids included,
    their locations not), the model, and the manifest's engine, engine
    version, parameters and projection."""
    h = hashlib.blake2b(digest_size=16)
    for key in ("engine", "engine_version", "parameters", "projection"):
        h.update(f"{key}={manifest.get(key)!r};".encode())
    for col in index.columns:
        if col == "location":
            continue
        h.update(col.encode())
        h.update(repr(index[col].tolist()).encode())
    for col in MODEL_COLUMNS:
        h.update(col.encode())
        h.update(np.ascontiguousarray(model[col].to_numpy(np.float64)).tobytes())
    return h.hexdigest()


def _parameters_json(parameters) -> str:
    if parameters is None:
        parameters = {}
    if isinstance(parameters, str):
        parameters = json.loads(parameters)
    if not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a mapping (JSON-serializable)")
    try:
        return json.dumps(dict(parameters), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ValueError(f"parameters must be JSON-serializable: {e}") from e


# ------------------------------------------------------------------- store


class Store:
    """
    An immutable Green's-function store: blocks of basis traces, their
    index and a manifest.

    A block is a `seis.Patch` of float32 displacement for a step source,
    in a layered geometry (dims `LAYERED_DIMS`, built with
    `layered_block()`) or a 3D one (dims `DIMS_3D`, one block per
    station; provisional, and may change in a later version). ``store[i]``
    is a block, ``len(store)`` their number, and a loop over the store
    gives each. A block of a store on disk is read whole each time, and
    `seis.greens.seismograms()` reads only the traces it uses. The index
    has one row per block: ``{dim}_min``, ``{dim}_max`` and ``{dim}_step``
    for every dimensional coordinate (NaN where it does not apply or is
    uneven), the block attributes, the block's ``shape`` and its
    ``location`` in storage. Engines build stores
    (`seis.greens.wholespace.compute()`); `seis.io.read_greens()` opens a
    stored one lazily.

    Parameters
    ----------
    blocks : sequence of seis.Patch
        The blocks (see `check()` for the rules), kept as float32. As for
        any patch, the arrays they were made of must not change.
    model : pandas.DataFrame, optional
        The model as a table, one row per layer, with the columns
        `MODEL_COLUMNS` (``top`` m, ``vp`` and ``vs`` m/s, ``density``
        kg/m³, ``qp``, ``qs``).
    engine : str
        The program that computed the blocks.
    engine_version : str, optional
        Its version.
    parameters : mapping, optional
        The engine's parameters (JSON-serializable).
    projection : str, optional
        The projection of a 3D store (see `seis.core.proj`).

    Raises
    ------
    ValueError
        If a block or the model is malformed.

    Examples
    --------
    ```python
    from seis import greens

    store = greens.wholespace.compute(
        vp=6000.0, vs=3464.0, density=2700.0,
        source_depths=[5000.0], distances=[1000.0, 2000.0], sampling_rate=50.0,
    )
    store.index[["distance_min", "distance_max", "time_step"]]
    store[0].select(distance=(1000.0, 1000.0), component="ZSS")
    ```
    """

    __slots__ = ("_handles", "_index", "_manifest", "_model")

    def __init__(
        self,
        blocks: Iterable[Patch],
        *,
        model=None,
        engine: str,
        engine_version: str = "",
        parameters=None,
        projection: str | None = None,
    ):
        import seis

        blocks = [_single(b) if isinstance(b, Patch) else b for b in blocks]
        problems = []
        for i, b in enumerate(blocks):
            problems += _block_problems(b, f"blocks[{i}]")
        _raise(problems)
        if not isinstance(engine, str) or not engine:
            raise ValueError("engine must be a non-empty str")
        table = _model_table(model)
        index = _index([_index_row(b, "") for b in blocks])
        params = _parameters_json(parameters)
        manifest = {
            "engine": engine,
            "engine_version": str(engine_version),
            "parameters": params,
            "seis_version": seis.__version__,
            "projection": projection,
            "conventions": CONVENTIONS,
        }
        manifest["store_id"] = _store_id(index, table, manifest)
        self._set(blocks, index, manifest, table)

    def _set(self, handles, index, manifest, model) -> None:
        _check_leads(index)
        object.__setattr__(self, "_handles", tuple(handles))
        object.__setattr__(self, "_index", index)
        object.__setattr__(self, "_manifest", types.MappingProxyType(dict(manifest)))
        object.__setattr__(self, "_model", model)

    @classmethod
    def _from_parts(cls, handles, index, manifest, model) -> Store:
        store = object.__new__(cls)
        store._set(handles, index, manifest, model)
        return store

    def __setattr__(self, name, value):
        raise AttributeError(
            "a Store is immutable; select() and concat() make new ones"
        )

    def __delattr__(self, name):
        raise AttributeError("a Store is immutable")

    def __len__(self) -> int:
        return len(self._handles)

    def __repr__(self) -> str:
        geometries = sorted(set(self._index["geometry"])) or ["empty"]
        return (
            f"<seis.greens.Store {self.store_id[:12]}: {len(self)} blocks, "
            f"{'/'.join(geometries)}, engine {self._manifest['engine']}>"
        )

    @property
    def index(self) -> pd.DataFrame:
        """The block index: a new DataFrame (changing it changes no store)."""
        return self._index.copy()

    @property
    def manifest(self) -> Mapping[str, Any]:
        """
        The store-wide metadata, read-only: ``engine``, ``engine_version``,
        ``parameters`` (JSON text), ``seis_version``, ``projection``,
        ``conventions`` (`CONVENTIONS`) and ``store_id``.
        """
        return self._manifest

    @property
    def model(self) -> pd.DataFrame:
        """The model as a table (`MODEL_COLUMNS`): a new DataFrame."""
        return self._model.copy()

    @property
    def store_id(self) -> str:
        """BLAKE2b digest (hex) of the index (with each block's grid), the
        model, the engine and its parameters, and the projection."""
        return str(self._manifest["store_id"])

    def __getitem__(self, i: int) -> Patch:
        i = operator.index(i)
        if not -len(self) <= i < len(self):
            raise IndexError(f"index {i} of a store of {len(self)} blocks")
        block = self._handles[i]
        return block if isinstance(block, Patch) else block.patch()

    def __iter__(self) -> Iterator[Patch]:
        return (self[i] for i in range(len(self)))

    def select(self, **kwargs) -> Store:
        """
        Return a new store of the blocks (and parts of blocks) selected.

        Selection works as a DASCore spool's: the index is filtered first,
        then each matching block is trimmed lazily.

        Parameters
        ----------
        **kwargs
            A dimensional coordinate (``source_depth``, ``receiver_depth``,
            ``distance``, ``source_x``, ``source_y``, ``source_z``) takes
            one ``(start, stop)`` range, inclusive (None or NaN is open), or
            an ``(n, 2)`` array of ranges: row ``i`` of every array (they
            need one row count) forms one box, and each box selects its own
            pieces, in row order. An attribute (``geometry``,
            ``station``, ``max_frequency``, ``quantity``, ``source``,
            ``components``) takes a value, a glob pattern for text
            (``station="XX.A*"``) or a list of values.

        Returns
        -------
        Store
            The selected blocks, trimmed, with a new index and ``store_id``.

        Raises
        ------
        TypeError
            For an unknown name, or ``time`` (blocks keep their whole
            traces).
        ValueError
            For a malformed range or ranges of different row counts.
        """
        coords, attrs = {}, {}
        for name, value in kwargs.items():
            if name in _ALL_DIMS and name != "time":
                coords[name] = value
            elif name in _ATTR_COLUMNS:
                attrs[name] = value
            elif name == "time":
                raise TypeError("time cannot be selected: blocks keep whole traces")
            else:
                raise TypeError(f"select: unknown name {name!r}")
        keep = np.ones(len(self), dtype=bool)
        for name, value in attrs.items():
            keep &= _attr_match(self._index[name], value)
        boxes = _boxes(coords)
        handles, rows = [], []
        for box in boxes:
            for i in np.flatnonzero(keep & _overlaps(self._index, box)):
                piece = _trim(self._handles[i], box, self._index.iloc[i])
                if piece is None:
                    continue
                handle, row = piece
                handles.append(handle)
                rows.append(row)
        index = _index(rows) if rows else self._index.iloc[:0].reset_index(drop=True)
        return self._derived(handles, index)

    def _derived(self, handles, index) -> Store:
        manifest = dict(self._manifest)
        manifest["store_id"] = _store_id(index, self._model, manifest)
        return Store._from_parts(handles, index, manifest, self._model)

    def traces(
        self,
        *,
        source_depth: float,
        distance: float,
        receiver_depth: float | None = None,
        interpolation: str = "nearest",
        sampling_rate: float | None = None,
    ) -> Patch:
        """
        Return the basis traces at one point of a layered store.

        Parameters
        ----------
        source_depth, distance : float
            The point (m).
        receiver_depth : float, optional
            The receiver depth (m); the store's only one if None.
        interpolation : str
            ``"nearest"`` (the default) or ``"linear"``.
        sampling_rate : float, optional
            The output rate (Hz); the lowest rate of the traces used if
            None.

        Returns
        -------
        seis.Patch
            A ``(channel, time)`` patch with a channel per basis component
            the nodes all have, labelled by its name (``ZSS``):
            ``patch.select(channel="ZSS")``. The displacement for a step
            source at the origin time 1970-01-01 (m per N·m for a moment
            tensor's components, m per N for a force's), from the
            interpolated ``t0``.

        Raises
        ------
        ValueError
            If the point is outside the store, or the store is not layered.
        """
        from seis.greens._synth import point_traces

        return point_traces(
            self,
            source_depth=source_depth,
            distance=distance,
            receiver_depth=receiver_depth,
            interpolation=interpolation,
            sampling_rate=sampling_rate,
        )

    def to_xarray(self):
        """
        Return the store as one xarray array, if its blocks form one.

        Needs xarray.

        Returns
        -------
        xarray.DataArray
            The blocks combined by their coordinates.

        Raises
        ------
        ValueError
            If the store is empty, or its blocks differ in geometry,
            components, sampling or length, or do not tile one grid.
        """
        import xarray as xr

        if not len(self):
            raise ValueError("the store is empty")
        index = self._index
        same = ["geometry", "components", "time_step", "time_max", "station"]
        if any(index[c].nunique(dropna=False) > 1 for c in same):
            raise ValueError(
                "the blocks differ in geometry, components, sampling or length: "
                "select a uniform subset first"
            )
        blocks = [block.to_xarray() for block in self]
        if len(blocks) == 1:
            return blocks[0]
        try:
            ds = xr.combine_by_coords(
                [b.to_dataset(name="data") for b in blocks],
                combine_attrs="drop_conflicts",
                join="outer",
            )
        except ValueError as e:
            raise ValueError(f"the blocks do not tile one grid: {e}") from e
        da = ds["data"].transpose(*blocks[0].dims)
        spatial = _SPATIAL[str(index["geometry"].iloc[0])]
        nodes = sum(math.prod(b.sizes[d] for d in spatial) for b in blocks)
        grid = math.prod(da.sizes[d] for d in spatial)
        if nodes > grid or not all(da.indexes[d].is_unique for d in spatial):
            raise ValueError("the blocks do not tile one grid (they overlap)")
        if nodes < grid:
            raise ValueError("the blocks do not tile one grid (it has holes)")
        da.attrs = dict(blocks[0].attrs)
        return da


def _attr_match(column: pd.Series, value) -> np.ndarray:
    if isinstance(value, list | tuple | set | np.ndarray):
        out = np.zeros(len(column), dtype=bool)
        for v in value:
            out |= _attr_match(column, v)
        return out
    if isinstance(value, str):
        return np.array(
            [fnmatch.fnmatchcase(str(x), value) for x in column], dtype=bool
        )
    return (column == value).to_numpy(dtype=bool)


def _range(value, name: str) -> np.ndarray:
    """A selector as an (n, 2) float array (NaN open), or (1, 2)."""
    if value is None:
        return np.array([[np.nan, np.nan]])
    arr = np.array(value, dtype=object)
    if arr.ndim == 1 and len(arr) == 2:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"{name}: give a (start, stop) range or an (n, 2) array of them"
        )
    out = np.array(
        [[np.nan if v is None else float(v) for v in row] for row in arr],
        dtype=np.float64,
    ).reshape(-1, 2)
    lo, hi = out[:, 0], out[:, 1]
    if np.any(lo > hi):
        raise ValueError(f"{name}: a range starts after it stops")
    return out


def _boxes(coords: dict) -> list[dict]:
    ranges = {name: _range(v, name) for name, v in coords.items()}
    if any(len(r) == 0 for r in ranges.values()):
        return []
    counts = {len(r) for r in ranges.values() if len(r) > 1}
    if len(counts) > 1:
        raise ValueError("the (n, 2) range arrays of select() need one row count")
    n = counts.pop() if counts else 1
    return [
        {name: r[i if len(r) > 1 else 0] for name, r in ranges.items()}
        for i in range(n)
    ]


def _overlaps(index: pd.DataFrame, box: dict) -> np.ndarray:
    keep = np.ones(len(index), dtype=bool)
    for name, (lo, hi) in box.items():
        bmin = index[f"{name}_min"].to_numpy()
        bmax = index[f"{name}_max"].to_numpy()
        inside = ~np.isnan(bmin)
        if not np.isnan(lo):
            inside &= bmax >= lo
        if not np.isnan(hi):
            inside &= bmin <= hi
        keep &= inside
    return keep


def _trim(block: _Handle, box: dict, row: pd.Series):
    """The part of a block in ``box`` (lazily) and its index row, or
    None if empty."""
    sel = {}
    for name, (lo, hi) in box.items():
        values = labels(block, name)
        mask = np.ones(len(values), dtype=bool)
        if not np.isnan(lo):
            mask &= values >= lo
        if not np.isnan(hi):
            mask &= values <= hi
        which = np.flatnonzero(mask)
        if not len(which):
            return None
        if len(which) < len(values):
            sel[name] = (int(which[0]), int(which[-1]) + 1)
    piece = _cut(block, sel) if sel else block
    return piece, _index_row(piece, str(row["location"]))


def _cut(block: _Handle, ranges: dict[str, tuple[int, int]]) -> _Handle:
    """The samples (start, stop) of spatial dimensions. Those of a patch keep
    their labels, which its own `select` would make even again."""
    piece = block.select(samples=True, **ranges)
    if not isinstance(piece, Patch):
        return piece
    coords = {n: (piece.coords.dim_map[n], c) for n, c in piece.coords.items()}
    for name in ranges:
        coords[name] = ((name,), as_given(labels(block, name)[slice(*ranges[name])]))
    return Patch(piece.data, coords, piece.dims, piece.attrs)


def concat(stores: Iterable[Store]) -> Store:
    """
    Merge stores into one.

    For example a high-rate near-field store with a long-period one, or the
    stores of more stations. Where several blocks hold one grid node,
    `seis.greens.seismograms()` uses the one of the highest sampling rate.
    The stores must share one ``lead`` (see `layered_block()`), so that
    interpolation between their blocks aligns arrivals: compute them with
    the same ``lead=``.

    Parameters
    ----------
    stores : iterable of Store
        Stores of one model and conventions (and one projection).

    Returns
    -------
    Store
        Their blocks in order. The engine and parameters are kept where
        all agree; otherwise ``engine`` joins the names with ``+`` and
        ``parameters`` lists each store's.

    Raises
    ------
    ValueError
        If there are no stores, their models, conventions, projections
        or leads differ, or stores of one engine have different
        ``engine_version``.

    Examples
    --------
    ```python
    from seis import greens

    medium = {"vp": 6000.0, "vs": 3500.0, "density": 2700.0}
    near = greens.wholespace.compute(
        **medium, source_depths=[5000.0], distances=[0.0, 1000.0, 2000.0],
        sampling_rate=100.0, lead=0.2,
    )
    far = greens.wholespace.compute(
        **medium, source_depths=[5000.0], distances=[3000.0, 6000.0],
        sampling_rate=10.0, lead=0.2,
    )
    both = greens.concat([near, far])
    ```
    """
    stores = list(stores)
    if not stores:
        raise ValueError("concat needs at least one store")
    if not all(isinstance(s, Store) for s in stores):
        raise TypeError("concat takes Stores")
    first = stores[0]
    for s in stores[1:]:
        if not s._model.equals(first._model):
            raise ValueError("the stores have different models")
        for key in ("conventions", "projection"):
            if s._manifest[key] != first._manifest[key]:
                raise ValueError(f"the stores have different {key}")
    versions: dict[str, str] = {}
    for s in stores:
        engine, version = s._manifest["engine"], s._manifest["engine_version"]
        if versions.setdefault(engine, version) != version:
            raise ValueError(
                f"the stores come from different versions of {engine} "
                f"(engine_version {versions[engine]!r} and {version!r}), whose "
                "samples can differ: compute the older store again"
            )
    manifest = dict(first._manifest)
    for key in ("engine", "engine_version", "parameters"):
        values = [s._manifest[key] for s in stores]
        if len(set(values)) > 1:
            if key == "parameters":
                manifest[key] = json.dumps(
                    {"stores": [json.loads(v) for v in values]}, sort_keys=True
                )
            else:
                manifest[key] = "+".join(dict.fromkeys(values))
    handles = [h for s in stores for h in s._handles]
    index = pd.concat([s._index for s in stores], ignore_index=True)
    manifest["store_id"] = _store_id(index, first._model, manifest)
    return Store._from_parts(handles, index, manifest, first._model)


def check(store: Store) -> None:
    """
    Validate a store, reading every block.

    Checks each block's dims, coordinates (finite and strictly
    increasing; ``time`` from 0 at an even step), component names,
    attributes, ``t0`` and ``static`` (their dims, finite values) and
    values (float32, finite), that the index describes the blocks, and
    the manifest. Layered and 3D geometries are both checked; only layered
    stores give seismograms so far.

    Parameters
    ----------
    store : Store
        The store.

    Raises
    ------
    ValueError
        Listing every problem found.
    """
    if not isinstance(store, Store):
        raise TypeError(f"check takes a Store, not {type(store).__name__}")
    problems = []
    rows = []
    for i in range(len(store)):
        where = f"block {i}"
        block = store[i]
        found = _block_problems(block, where)
        problems += found
        if found:
            continue
        for name in ("t0", "static"):
            if not np.all(np.isfinite(block.get_array(name))):
                problems.append(f"{where}: {name} must be finite")
        if not np.all(np.isfinite(block.data)):
            problems.append(f"{where}: values must be finite")
        location = str(store._index["location"].iloc[i])
        rows.append(_index_row(store._handles[i], location))
    if not problems:
        index = _index(rows) if rows else store._index.iloc[:0]
        if not index.equals(store._index.reset_index(drop=True)):
            problems.append("the index does not describe the blocks")
    manifest = store.manifest
    if manifest.get("conventions") != CONVENTIONS:
        problems.append(f"conventions must be {CONVENTIONS!r}")
    for key in ("engine", "store_id", "seis_version"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            problems.append(f"the manifest has no {key}")
    try:
        params = _parameters_json(manifest.get("parameters"))
    except (TypeError, ValueError) as e:
        problems.append(f"manifest parameters: {e}")
        params = None
    if (
        params is not None
        and not problems
        and manifest["store_id"] != _store_id(store._index, store._model, manifest)
    ):
        problems.append(
            "store_id does not match the index, model, engine and parameters"
        )
    if (store._index["geometry"] == "3d").any() and not isinstance(
        manifest.get("projection"), str
    ):
        problems.append("a 3D store needs a projection in its manifest")
    _raise(problems)
