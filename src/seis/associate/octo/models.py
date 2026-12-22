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
from seis.core.velocity import check_layered_model, require_1d, velocity_at

#: A 1D travel-time table (`seis._seis.octo.TravelTimeTable`):
#: P and S times on ``nx`` x ``nz`` nodes spaced ``delta`` m by epicentral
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


#: Relative rounding allowed in node counts (``extent / delta``).
_ROUNDING = 1e-9


def _nodes(delta: float, extent: float) -> int:
    """
    Nodes ``delta`` apart along a table axis that covers ``[0, extent]``
    inclusively: the interpolation needs a node beyond any point it serves
    (the last node itself is not served), so the axis ends at the first node
    past ``extent``. A ratio within rounding of a whole number counts as
    that number, so the binding's conversion to km cannot put ``extent``
    on the last node.
    """
    return math.floor(extent / delta + _ROUNDING) + 2


def _as_model(model) -> pd.DataFrame:
    """A 1D velocity model, or the path of a file of one, checked."""
    model = sio.as_velocity_model(model, program="Octo", only_1d=_THREE_D_ALTERNATIVE)
    require_1d(model, "Octo", _THREE_D_ALTERNATIVE)
    return check_layered_model(model)


@cite(*EIKONAL)
def travel_time_table(
    model: pd.DataFrame | str | os.PathLike,
    *,
    delta: float = 1000.0,
    xdist: float,
    zdist: float,
    solver: str = "plfd",
) -> TravelTimeTable:
    """
    The travel-time table of a 1D model, computed by a 2D eikonal solver.

    The table serves every epicentral distance from 0 to ``xdist`` and every
    depth from 0 to ``zdist`` below the datum (depth 0 of the model),
    both included: it ends at the first node past each extent, since
    travel times are interpolated between a node and the next. The station
    is at the datum.

    Parameters
    ----------
    model : pandas.DataFrame, str or os.PathLike
        A 1D model (`seis.core.velocity.layered_model()`) or a file of one
        (`seis.io.read_velocity_model()`). Its layers are constant: each
        cell of the solver takes the velocity at its centre. (PyOcto reads a
        model's rows as points with velocities linear between them, as
        `seis.associate.octo.compat` does.)
    delta : float, default 1000.0
        Node spacing (m).
    xdist : float
        Largest epicentral distance the table serves (m).
    zdist : float
        Largest depth the table serves (m below the datum).
    solver : str, default "plfd"
        The 2D eikonal solver: ``"plfd"`` (Podvin-Lecomte) or ``"fmm"``
        (fast marching).

    Returns
    -------
    TravelTimeTable
        P and S times on ``floor(xdist / delta) + 2`` by
        ``floor(zdist / delta) + 2`` nodes. Times are stored in single
        precision by the solvers.

    Raises
    ------
    ValueError
        If ``delta``, ``xdist`` or ``zdist`` is not positive and finite, the
        model (or the file's) is not 1D or not valid.
    TypeError
        If ``model`` is neither a table nor a path.
    """
    return _velocity_table(model, delta, xdist, zdist, solver=solver)


def _velocity_table(
    model,
    delta: float,
    xdist: float,
    zdist: float,
    *,
    solver: str,
    shift: float = 0.0,
) -> TravelTimeTable:
    """`travel_time_table()` with table depth ``z`` at model depth
    ``z - shift``."""
    model = _as_model(model)
    _check_extent(delta=delta, xdist=xdist, zdist=zdist)
    nx, nz = _nodes(delta, xdist), _nodes(delta, zdist)
    velocities = _cell_velocities(model, delta, nz, shift)
    return _table(velocities, delta, nx, nz, solver=solver)


def _cell_velocities(
    model: pd.DataFrame, delta: float, nz: int, shift: float
) -> tuple[np.ndarray, np.ndarray]:
    """P and S velocities at the centres of the ``nz - 1`` cells between the
    depth nodes of a table whose depth ``z`` is model depth ``z - shift``."""
    centres = (np.arange(nz - 1) + 0.5) * delta - shift
    return velocity_at(model, centres, "P"), velocity_at(model, centres, "S")


def _table(
    velocities: tuple[np.ndarray, np.ndarray],
    delta: float,
    nx: int,
    nz: int,
    *,
    solver: str,
    source: int = 0,
) -> TravelTimeTable:
    """
    The ``nx`` x ``nz`` travel-time table of the P and S ``velocities`` of
    the cells between its depth nodes, with the station at depth node
    ``source``.
    """
    vp, vs = velocities
    return TravelTimeTable.from_velocities(
        np.ascontiguousarray(vp, dtype=float),
        np.ascontiguousarray(vs, dtype=float),
        delta,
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
        association_cutoff_distance: float | None = None,
    ) -> TravelTimeModel:
        """
        The model of the given stations' tables, in station order.

        Parameters
        ----------
        station_ids : sequence of str
            The station ids, in station order.
        tolerance : float
            Tolerance of the arrival windows (s).
        association_cutoff_distance : float, optional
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
            association_cutoff_distance=association_cutoff_distance,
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
    model: pd.DataFrame | str | os.PathLike,
    stations: StationsLike,
    *,
    xdist: float,
    depth_range: tuple[float, float],
    delta: float = 1000.0,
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
    model : pandas.DataFrame, str or os.PathLike
        A 1D model, as for `travel_time_table()` (depths below sea level).
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        The stations of `associate()` (`seis.core.stations.channel_table()`):
        one table per network, station and location code, named
        ``NET.STA.LOC`` as `associate()` names them, at the receiver of its
        first channel (elevation less burial depth); or the stations of
        `associate_tables()`, a DataFrame with id and depth (m below sea
        level of the receiver) columns and no latitude or longitude.
    xdist : float
        Largest epicentral distance the tables serve (m): past the farthest
        corner of the search area from every station.
    depth_range : tuple of float
        The depths (m below sea level, negative above it) the tables serve
        at every station, both included: those of the search.
    delta : float, default 1000.0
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
        If ``delta`` or ``xdist`` is not positive and finite, ``depth_range`` is not
        an increasing pair of finite depths or does not reach below a
        station, a station has no elevation, station ids repeat, or the
        model is not 1D.
    TypeError
        If ``model`` is neither a table nor a path.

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
    tables = octo.station_tables(ex.model, ex.inventory, xdist=150000.0,
                                 depth_range=(-2000.0, 30000.0))
    ```
    """
    model = _as_model(model)
    _check_extent(delta=delta, xdist=xdist)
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
    above = (float(depth.max()) - top) / delta
    n_padding = math.floor(above + _ROUNDING) + 1 if above > -_ROUNDING else 0
    nx = _nodes(delta, xdist)
    tables = {}
    for sid, sz in zip(ids, depth, strict=True):
        above = n_padding * delta
        nz = _nodes(delta, above + bottom - sz)
        velocities = _cell_velocities(model, delta, nz, above - sz)
        tables[sid] = _table(velocities, delta, nx, nz, solver=solver, source=n_padding)
    return StationTables(tables, n_padding)


__all__ = [
    "StationTables",
    "TravelTimeModel",
    "TravelTimeTable",
    "station_tables",
    "travel_time_table",
]
