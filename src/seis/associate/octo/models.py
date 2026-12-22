"""
Travel-time models of the associator, in SI units (m, m/s, s): tables
built from seis 1D velocity models (`seis.core.velocity.layered_model()`)
by seis's 2D eikonal solvers (`travel_time_table()`), and one table per
station (`station_tables()`, `StationTables`). PyOcto's model classes,
in its km and km/s, are in `seis.associate.octo.compat`.
"""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import seis.io as sio
from seis._seis import octo as _po
from seis.citations import cite
from seis.citations._bib import EIKONAL
from seis.core._keys import keys
from seis.core.stations import (
    StationsLike,
    channel_table,
    receiver_elevation,
    warn_split_positions,
)
from seis.core.velocity import require_1d, velocity_at

#: A 1D travel-time table (`seis._seis.octo.TravelTimeTable`):
#: P and S times on ``nx`` x ``nz`` nodes spaced ``grid_spacing`` m by epicentral
#: distance and depth below the station. ``TravelTimeTable.read(path)``
#: and ``table.write(path)`` use PyOcto's binary file format.
TravelTimeTable = _po.TravelTimeTable

#: A model of the associator (`seis._seis.octo.TravelTimeModel`):
#: ``TravelTimeModel.homogeneous``, ``.table`` or ``.station_tables``.
TravelTimeModel = _po.TravelTimeModel


#: What to do instead of giving Octo a 3D velocity model.
_THREE_D_ALTERNATIVE = "give a 1D model, a (vp, vs) pair or travel-time tables"


def _check_extent(**values: float) -> None:
    """``ValueError`` unless every value is positive and finite."""
    for name, v in values.items():
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be positive and finite, not {v}")


#: Relative rounding allowed in node counts (``extent / grid_spacing``).
_ROUNDING = 1e-9


def _nodes(grid_spacing: float, extent: float) -> int:
    """
    Nodes ``grid_spacing`` apart along a table axis that covers ``[0, extent]``
    inclusively: the interpolation needs a node beyond any point it serves
    (the last node itself is not served), so the axis ends at the first node
    past ``extent``. A ratio within rounding of a whole number counts as
    that number, so the binding's conversion to km cannot put ``extent``
    on the last node.
    """
    return math.floor(extent / grid_spacing + _ROUNDING) + 2


def _as_model(model, function: str):
    """A path read as a 1D velocity model file; a Dataset checked as 1D;
    a DataFrame as given (its columns are checked when sampled)."""
    if isinstance(model, str | os.PathLike):
        model = sio.as_velocity_model(
            model, program="Octo", only_1d=_THREE_D_ALTERNATIVE
        )
    if isinstance(model, xr.Dataset):
        require_1d(model, "Octo", _THREE_D_ALTERNATIVE)
    elif not isinstance(model, pd.DataFrame):
        raise TypeError(
            f"{function}: velocity_model must be a 1D seis velocity model (an "
            "xarray.Dataset or its file) or a DataFrame with depth, vp and vs "
            f"columns, not {type(model).__name__}"
        )
    return model


@cite(*EIKONAL)
def travel_time_table(
    velocity_model: xr.Dataset | pd.DataFrame | str | os.PathLike,
    *,
    grid_spacing: float = 1000.0,
    max_distance: float,
    max_depth: float,
    solver: str = "plfd",
) -> TravelTimeTable:
    """
    The travel-time table of a 1D model, computed by a 2D eikonal solver.

    The table serves every epicentral distance from 0 to ``max_distance`` and every
    depth from 0 to ``max_depth`` below the datum (depth 0 of the model),
    both included: it ends at the first node past each extent, since
    travel times are interpolated between a node and the next. The station
    is at the datum.

    Parameters
    ----------
    velocity_model : xarray.Dataset, pandas.DataFrame, str or os.PathLike
        A 1D seis model (a Dataset, `seis.core.velocity.layered_model()`),
        whose cells take the velocity at their centre, a DataFrame with
        depth (m), vp and vs (m/s) columns (velocities linear between rows,
        as PyOcto's ``create_model`` reads them), or a file of a 1D model
        (`seis.io.read_velocity_model()`).
    grid_spacing : float, default 1000.0
        Node spacing (m).
    max_distance : float
        Largest epicentral distance the table serves (m).
    max_depth : float
        Largest depth the table serves (m below the datum).
    solver : str, default "plfd"
        The 2D eikonal solver: ``"plfd"`` (Podvin-Lecomte) or ``"fmm"``
        (fast marching).

    Returns
    -------
    TravelTimeTable
        P and S times on ``floor(max_distance / grid_spacing) + 2`` by
        ``floor(max_depth / grid_spacing) + 2`` nodes. Times are stored in single
        precision by the solvers.

    Raises
    ------
    ValueError
        If ``grid_spacing``, ``max_distance`` or ``max_depth`` is not positive and
        finite, the model (or the file's) is not 1D, or the DataFrame lacks a column or
        has decreasing depths.
    TypeError
        If ``velocity_model`` is neither a Dataset, a DataFrame nor a path.
    """
    return _velocity_table(
        velocity_model, grid_spacing, max_distance, max_depth, solver=solver
    )


def _velocity_table(
    model,
    grid_spacing: float,
    max_distance: float,
    max_depth: float,
    *,
    solver: str,
    shift: float = 0.0,
    function: str = "travel_time_table",
) -> TravelTimeTable:
    """`travel_time_table()` with table depth ``z`` at model depth
    ``z - shift``."""
    model = _as_model(model, function)
    _check_extent(
        grid_spacing=grid_spacing, max_distance=max_distance, max_depth=max_depth
    )
    nx, nz = _nodes(grid_spacing, max_distance), _nodes(grid_spacing, max_depth)
    return _table(
        model, grid_spacing, nx, nz, (nz - 1) * grid_spacing, solver=solver, shift=shift
    )


def _adjust_depth_velocity(depth1, depth2, vp1, vp2, vs1, vs2, max_depth):
    """PyOcto's ``VelocityModel1D._adjust_depth_velocity``: the interval
    clipped to ``[0, max_depth]``, with the velocities interpolated linearly."""
    slope_p = (vp2 - vp1) / (depth2 - depth1)
    slope_s = (vs2 - vs1) / (depth2 - depth1)
    d1 = min(max(depth1, 0), max_depth)
    d2 = min(max(depth2, 0), max_depth)
    return (
        d1,
        d2,
        vp1 + (d1 - depth1) * slope_p,
        vp1 + (d2 - depth1) * slope_p,
        vs1 + (d1 - depth1) * slope_s,
        vs1 + (d2 - depth1) * slope_s,
    )


def _cell_velocities(
    model: pd.DataFrame | xr.Dataset,
    grid_spacing: float,
    nz: int,
    max_depth: float,
    shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    P and S velocities of the ``nz - 1`` cells between the depth nodes of
    a table whose depth ``z`` is model depth ``z - shift``. A 1D seis
    model (Dataset) gives the velocity at each cell's centre. A DataFrame
    (``depth``, ``vp``, ``vs``) gives node velocities as PyOcto's
    ``create_model`` samples it down to ``max_depth`` (`_node_velocities()`),
    and a cell takes the harmonic mean of its two nodes (their mean
    slowness).
    """
    if isinstance(model, xr.Dataset):
        centres = (np.arange(nz - 1) + 0.5) * grid_spacing - shift
        return velocity_at(model, centres, "P"), velocity_at(model, centres, "S")
    missing = {"depth", "vp", "vs"} - set(model.columns)
    if missing:
        raise ValueError(f"velocity model is missing columns {sorted(missing)}")
    depth = model["depth"].to_numpy(float) + shift
    if len(depth) == 0 or np.any(np.diff(depth) < 0):
        raise ValueError("velocity model depths must be given and not decrease")

    def cells(v: str) -> np.ndarray:
        at = _node_velocities(
            depth, model[v].to_numpy(float), grid_spacing, nz, max_depth
        )
        return 2.0 / (1.0 / at[:-1] + 1.0 / at[1:])

    return cells("vp"), cells("vs")


def _node_velocities(depth, values, grid_spacing: float, nz: int, max_depth: float):
    """
    Velocities at ``nz`` depth nodes ``grid_spacing`` apart of a profile linear
    between rows (``depth`` in table depth), sampled as PyOcto's
    ``create_model`` does: each interval, clipped to ``[0, max_depth]``, fills
    nodes ``int(top / grid_spacing)`` to ``int(bottom / grid_spacing)`` (exclusive) with
    evenly spaced values, and the last value fills the nodes below. Nodes
    the original leaves at its initial 1 km/s (above the first row in
    ``VelocityModel1D.create_model``, and its last node when the profile
    reaches below ``max_depth``) take the nearest sampled velocity instead.
    """
    nodes = np.full(nz, np.nan)
    for i in range(len(depth) - 1):
        d1, d2, v1, v2 = depth[i], depth[i + 1], values[i], values[i + 1]
        if d2 > d1:
            d1, d2, v1, v2, _, _ = _adjust_depth_velocity(
                d1, d2, v1, v2, 0, 0, max_depth
            )
        else:  # a step: no nodes inside, nor a slope
            d1 = d2 = min(max(d1, 0.0), max_depth)
        k1, k2 = int(d1 / grid_spacing), int(d2 / grid_spacing)
        nodes[k1:k2] = np.linspace(v1, v2, k2 - k1, endpoint=False)
        if i == len(depth) - 2:
            nodes[k2:] = v2
    if len(depth) == 1:
        nodes[:] = values[0]
    return pd.Series(nodes).bfill().ffill().to_numpy()


def _table(
    model: pd.DataFrame | xr.Dataset,
    grid_spacing: float,
    nx: int,
    nz: int,
    max_depth: float,
    *,
    solver: str,
    shift: float = 0.0,
    source: int = 0,
) -> TravelTimeTable:
    """
    The ``nx`` x ``nz`` travel-time table of a checked 1D model (a
    Dataset, or a DataFrame in m and m/s sampled down to ``max_depth``),
    whose depth ``z`` is model depth ``z - shift``, with the station at
    depth node ``source``.
    """
    vp, vs = _cell_velocities(model, grid_spacing, nz, max_depth, shift)
    return TravelTimeTable.from_velocities(
        np.ascontiguousarray(vp, dtype=float),
        np.ascontiguousarray(vs, dtype=float),
        grid_spacing,
        nx,
        nz,
        source=source,
        solver=solver,
    )


def _write_padding(path: Path, n_padding: int) -> None:
    """The ``n_padding`` file of a directory of station tables."""
    (path / "n_padding").write_bytes(struct.pack("<i", n_padding))


class StationTables:
    """
    One travel-time table per station, each starting ``n_padding`` nodes
    above its station, so that sources above the station have travel times.

    Build them with `station_tables()`; `associate()` and
    `resolve_model()` take them as a velocity model and pick each station's
    table by its id. ``read`` and ``write`` use PyOcto's directory of
    station tables (``<id>.pyocto`` per station and ``n_padding``, a 4-byte
    integer), as ``StationSpecificVelocityModel1D.create_model`` of
    `seis.associate.octo.compat` writes it.

    Parameters
    ----------
    tables : mapping of str to TravelTimeTable
        The table of each station id (``NET.STA.LOC`` for `associate()`).
    n_padding : int
        The station's depth node in every table: the nodes above it.

    Raises
    ------
    ValueError
        If ``n_padding`` is negative.
    """

    def __init__(self, tables: Mapping[str, TravelTimeTable], n_padding: int):
        if int(n_padding) < 0:
            raise ValueError(f"n_padding must not be negative, not {n_padding}")
        self.tables = dict(tables)
        self.n_padding = int(n_padding)

    def __repr__(self) -> str:
        return f"StationTables({len(self.tables)} stations, n_padding={self.n_padding})"

    @classmethod
    def read(
        cls, path: str | os.PathLike, station_ids: Sequence[str] | None = None
    ) -> StationTables:
        """
        Read a directory of station tables.

        Parameters
        ----------
        path : str or os.PathLike
            The directory: ``<id>.pyocto`` per station and ``n_padding``.
        station_ids : sequence of str, optional
            Read only the tables of these stations (those in the directory);
            default every table.

        Returns
        -------
        StationTables
            The tables, by station id.

        Raises
        ------
        ValueError
            If ``path`` is not a directory, or the ``n_padding`` file is
            missing or invalid.
        """
        path = Path(path)
        if not path.is_dir():
            raise ValueError(f"{path} must be a directory of travel-time tables")
        padding = path / "n_padding"
        if not padding.is_file():
            raise ValueError(
                f'{padding}: the file "n_padding" with the number of padding nodes '
                "is missing"
            )
        data = padding.read_bytes()
        if len(data) < 4:
            raise ValueError(f"{padding} does not hold a 4-byte integer")
        (n_padding,) = struct.unpack("<i", data[:4])
        if n_padding < 0:
            raise ValueError(f"{padding} holds a negative padding ({n_padding})")
        if station_ids is None:
            files = sorted(path.glob("*.pyocto"))
        else:
            files = [path / f"{s}.pyocto" for s in dict.fromkeys(station_ids)]
        tables = {
            f.name.removesuffix(".pyocto"): TravelTimeTable.read(str(f))
            for f in files
            if f.is_file()
        }
        return cls(tables, n_padding)

    def write(self, path: str | os.PathLike) -> None:
        """
        Write the tables into a directory, created if needed, replacing the
        tables already there: those of other stations are removed, so that
        `read()` never mixes them with these.

        Parameters
        ----------
        path : str or os.PathLike
            The directory: ``<id>.pyocto`` per station and ``n_padding``.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        names = {f"{sid}.pyocto" for sid in self.tables}
        for f in path.glob("*.pyocto"):
            if f.name not in names:
                f.unlink()
        for sid, table in self.tables.items():
            table.write(str(path / f"{sid}.pyocto"))
        _write_padding(path, self.n_padding)

    def model(
        self,
        station_ids: Sequence[str],
        tolerance: float,
        max_station_distance: float | None = None,
    ) -> TravelTimeModel:
        """
        The model of the given stations' tables, in station order.

        Parameters
        ----------
        station_ids : sequence of str
            The station ids, in station order.
        tolerance : float
            Tolerance of the arrival windows (s).
        max_station_distance : float, optional
            Only stations up to this epicentral distance (m) take part in
            the octree search; None for no cutoff.

        Returns
        -------
        TravelTimeModel
            A model of one table per station.

        Raises
        ------
        ValueError
            If a station has no table.
        """
        missing = [s for s in station_ids if s not in self.tables]
        if missing:
            raise ValueError(f"no travel-time table for station(s) {missing}")
        return TravelTimeModel.station_tables(
            [self.tables[s] for s in station_ids],
            self.n_padding,
            float(tolerance),
            max_station_distance=max_station_distance,
        )


#: The message for a projected station table in PyOcto's columns, whose
#: ``depth``, if any, is another depth.
_Z_RENAMED = (
    "stations: the receiver's depth in m below sea level is the column 'depth', "
    "not 'z'; rename z (and drop a burial depth first)"
)


def _station_depths(stations) -> tuple[list[str], np.ndarray]:
    """The ids and depths (m below sea level) of the stations of
    `station_tables()`: a projected table's id and depth, else one
    receiver per network, station and location code of a channel table
    (any table with latitude or longitude columns, whose depth is a burial
    depth)."""
    cols = set(stations.columns) if isinstance(stations, pd.DataFrame) else set()
    if {"id", "z"} <= cols:
        raise ValueError(_Z_RENAMED)
    projected = {"id", "depth"} <= cols and not {"latitude", "longitude"} & cols
    if projected:
        ids = stations["id"].astype(str).tolist()
        depth = stations["depth"].to_numpy(dtype=float)
    else:
        channels = channel_table(stations)
        key = keys(channels, "network", "station", "location")
        warn_split_positions(key, channels, "network, station and location")
        first = channels.assign(_key=key).drop_duplicates("_key")
        ids = [k.replace("\x00", ".") for k in first["_key"]]
        depth = -receiver_elevation(first)
    if len(set(ids)) != len(ids):
        raise ValueError("station ids must be unique")
    if np.isnan(depth).any():
        what = "a depth" if projected else "an elevation"
        raise ValueError(f"every station needs {what} for its table")
    return ids, depth


@cite(*EIKONAL)
def station_tables(
    velocity_model: xr.Dataset | pd.DataFrame | str | os.PathLike,
    stations: StationsLike,
    *,
    max_distance: float,
    depth_range: tuple[float, float],
    grid_spacing: float = 1000.0,
    solver: str = "plfd",
) -> StationTables:
    """
    One travel-time table per station of a 1D model, each reaching from
    ``depth_range[0]`` to ``depth_range[1]`` m below sea level at every
    station.

    A table per station gives sources above a station their travel times
    (one table moves every station to its top). Each table starts the same
    whole number of nodes above its station, enough for the highest
    ``depth_range[0]`` above the deepest station; that padding takes the model's
    velocities there (the first layer's above the model's top).

    Parameters
    ----------
    velocity_model : xarray.Dataset, pandas.DataFrame, str or os.PathLike
        A 1D model, as for `travel_time_table()` (depths below sea level).
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        The stations of `associate()` (`seis.core.stations.channel_table()`):
        one table per network, station and location code, named
        ``NET.STA.LOC`` as `associate()` names them, at the receiver of its
        first channel (elevation less burial depth); or the stations of
        `associate_tables()`, a DataFrame with id and depth (m below sea
        level of the receiver) columns and no latitude or longitude.
    max_distance : float
        Largest epicentral distance the tables serve (m): past the farthest
        corner of the search area from every station.
    depth_range : tuple of float
        The depths (m below sea level, negative above it) the tables serve
        at every station, both included: those of the search.
    grid_spacing : float, default 1000.0
        Node spacing (m).
    solver : str, default "plfd"
        The 2D eikonal solver, ``"plfd"`` or ``"fmm"``.

    Returns
    -------
    StationTables
        The tables, by station id.

    Raises
    ------
    ValueError
        If ``grid_spacing`` or ``max_distance`` is not positive and finite,
        ``depth_range`` is not an increasing pair of finite depths or does not reach
        below a station, a station has no elevation, station ids repeat, or the model is
        not 1D.
    TypeError
        If ``velocity_model`` is neither a Dataset, a DataFrame nor a path.

    Warns
    -----
    StationPositionWarning
        For stations whose channels are at different positions.

    Examples
    --------
    ```python
    import seis.associate.octo as octo
    from seis import examples

    ex = examples.load()
    tables = octo.station_tables(ex.model, ex.inventory, max_distance=150000.0,
                                 depth_range=(-2000.0, 30000.0))
    ```
    """
    velocity_model = _as_model(velocity_model, "station_tables")
    _check_extent(grid_spacing=grid_spacing, max_distance=max_distance)
    top, bottom = (float(z) for z in depth_range)
    if not (np.isfinite(top) and np.isfinite(bottom) and top < bottom):
        raise ValueError(
            f"depth_range must be an increasing pair of finite depths: {depth_range}"
        )
    ids, depth = _station_depths(stations)
    if (depth >= bottom).any():
        deepest = float(depth.max())
        raise ValueError(
            f"depth_range[1] = {bottom} m does not reach below the deepest station "
            f"({deepest} m below sea level)"
        )
    # Padding nodes above the deepest station: one more than its height
    # over depth_range[0] needs, so the top source stays inside the table whatever
    # the rounding of the binding's conversion to km.
    above = (float(depth.max()) - top) / grid_spacing
    n_padding = math.floor(above + _ROUNDING) + 1 if above > -_ROUNDING else 0
    nx = _nodes(grid_spacing, max_distance)
    tables = {}
    for sid, sz in zip(ids, depth, strict=True):
        above = n_padding * grid_spacing
        nz = _nodes(grid_spacing, above + bottom - sz)
        tables[sid] = _table(
            velocity_model,
            grid_spacing,
            nx,
            nz,
            (nz - 1) * grid_spacing,
            solver=solver,
            shift=above - sz,
            source=n_padding,
        )
    return StationTables(tables, n_padding)


__all__ = [
    "StationTables",
    "TravelTimeModel",
    "TravelTimeTable",
    "station_tables",
    "travel_time_table",
]
