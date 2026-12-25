"""
The travel times of the associator, in SI units (m, m/s, s): a table of a 1D
velocity model by seis's 2D eikonal solvers (`eikonal_table()`), and one table
per station (`station_tables()`, `StationTables`). PyOcto's model classes, in
its km and km/s, are in `seis.associate.octo.compat`.
"""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from seis._seis import octo as _po
from seis.core._checks import positive
from seis.core.geo import wrap_longitude
from seis.core.proj import Projection
from seis.core.velocity import velocity_at

#: A 1D travel-time table (`seis._seis.octo.TravelTimeTable`):
#: P and S times on ``nx`` x ``nz`` nodes spaced ``grid_spacing`` m by epicentral
#: distance and depth below the station. ``TravelTimeTable.read(path)``
#: and ``table.write(path)`` use PyOcto's binary file format.
TravelTimeTable = _po.TravelTimeTable

#: A model of the associator (`seis._seis.octo.TravelTimeModel`):
#: ``TravelTimeModel.homogeneous``, ``.table`` or ``.station_tables``.
TravelTimeModel = _po.TravelTimeModel


#: What to do instead of giving Octo a 3D velocity model.
THREE_D_ALTERNATIVE = "give a 1D model or a (vp, vs) pair"


#: The projected area of a search: how much farther than its corners the tables
#: reach, in margins.
_BEYOND = 2.0


def search_area(places: pd.DataFrame, margin: float):
    """
    Where events are searched around the stations ``places``: a map projection
    centred on them, their ``x`` and ``y`` (m), the limits of ``x`` and of ``y``,
    ``margin`` m beyond the outermost stations, and the epicentral
    distance (m) up to which travel times are needed, from any station past
    the farthest corner.

    The projection (WGS84) is a transverse Mercator one about the middle of the
    stations' latitudes and longitudes, across the antimeridian where they
    span more than 180 degrees of longitude (PyOcto's ``get_crs``).
    """
    lat, lon = (places[c].to_numpy(dtype=float) for c in ("latitude", "longitude"))
    west, east = lon.min(), lon.max()
    if east - west > 180:
        west, east = lon[lon > 0].min(), lon[lon < 0].max() + 360
    centre = float(wrap_longitude((west + east) / 2))
    projection = Projection.from_proj(
        "tmerc", "WGS84", (lat.min() + lat.max()) / 2, centre
    )
    x, y = projection.to_xy(lat, lon)
    xlim, ylim = ((float(v.min()) - margin, float(v.max()) + margin) for v in (x, y))
    dx, dy = (
        np.maximum(v - low, high - v) for v, (low, high) in ((x, xlim), (y, ylim))
    )
    reach = float(np.hypot(dx, dy).max()) + _BEYOND * margin
    return projection, x, y, xlim, ylim, reach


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


def eikonal_table(
    model: pd.DataFrame,
    grid_spacing: float,
    distance_max: float,
    depth_max: float,
    *,
    top: float = 0.0,
) -> TravelTimeTable:
    """
    The travel-time table of a 1D ``model`` (`check_layered_model()`), by seis's
    2D eikonal solver, on nodes ``grid_spacing`` m apart, for a station at depth
    ``top`` (m below sea level). It serves every epicentral distance up to
    ``distance_max`` and every depth down to ``depth_max`` below ``top``, both
    included: it ends at the first node past each. The layers are constant: each
    cell of the solver takes the velocity at its centre. (PyOcto reads the rows
    of a model as points with velocities linear between them, as
    `seis.associate.octo.compat` does.)
    """
    positive("delta", grid_spacing)
    nx, nz = _nodes(grid_spacing, distance_max), _nodes(grid_spacing, depth_max)
    velocities = _cell_velocities(model, grid_spacing, nz, -top)
    return _table(velocities, grid_spacing, nx, nz)


def _cell_velocities(
    model: pd.DataFrame, grid_spacing: float, nz: int, shift: float
) -> tuple[np.ndarray, np.ndarray]:
    """P and S velocities at the centres of the ``nz - 1`` cells between the
    depth nodes of a table whose depth ``z`` is model depth ``z - shift``."""
    centres = (np.arange(nz - 1) + 0.5) * grid_spacing - shift
    return velocity_at(model, centres, "P"), velocity_at(model, centres, "S")


def _table(
    velocities: tuple[np.ndarray, np.ndarray],
    grid_spacing: float,
    nx: int,
    nz: int,
    *,
    solver: str = "plfd",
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

    `station_tables()` makes them. ``read`` reads PyOcto's directory of station tables
    (``<id>.pyocto`` per station and ``n_padding``, a 4-byte integer), as
    ``StationSpecificVelocityModel1D.create_model`` of
    `seis.associate.octo.compat` writes it.

    Parameters
    ----------
    tables : mapping of str to TravelTimeTable
        The table of each station id.
    n_padding : int
        The station's depth node in every table: the nodes above it.

    Raises
    ------
    ValueError
        If ``n_padding`` is negative.
    """

    def __init__(self, tables: Mapping[str, TravelTimeTable], n_padding: int):
        if int(n_padding) < 0:
            raise ValueError(f"n_padding: must not be negative, got {n_padding}")
        self.tables = dict(tables)
        self.n_padding = int(n_padding)

    def __repr__(self) -> str:
        return f"StationTables({len(self.tables)} stations, n_padding={self.n_padding})"

    @classmethod
    def read(cls, path: str | os.PathLike, station_ids: Sequence[str]) -> StationTables:
        """
        Read a directory of station tables.

        Parameters
        ----------
        path : str or os.PathLike
            The directory: ``<id>.pyocto`` per station and ``n_padding``.
        station_ids : sequence of str
            The stations; only their tables are read.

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
            raise ValueError(f"{path}: must be a directory of travel-time tables")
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
        files = [path / f"{s}.pyocto" for s in dict.fromkeys(station_ids)]
        tables = {
            f.name.removesuffix(".pyocto"): TravelTimeTable.read(str(f))
            for f in files
            if f.is_file()
        }
        return cls(tables, n_padding)

    def model(
        self,
        station_ids: Sequence[str],
        tolerance: float,
        association_cutoff_distance: float | None = None,
        location_cutoff_distance: float | None = None,
    ) -> TravelTimeModel:
        """
        The travel times of the stations ``station_ids``, in their order, with
        PyOcto's ``tolerance`` (s) and the cutoffs (m) of its other models.
        """
        missing = [s for s in station_ids if s not in self.tables]
        if missing:
            raise ValueError(f"no travel-time table for station(s) {missing}")
        return TravelTimeModel.station_tables(
            [self.tables[s] for s in station_ids],
            self.n_padding,
            tolerance,
            association_cutoff_distance=association_cutoff_distance,
            location_cutoff_distance=location_cutoff_distance,
        )


def station_tables(
    model: pd.DataFrame,
    keys: Sequence[str],
    depth: np.ndarray,
    depth_range: tuple[float, float],
    reach: float,
    grid_spacing: float,
) -> StationTables:
    """
    The travel times of a 1D ``model`` (`check_layered_model()`) for a search
    above stations: a table for each of the stations ``keys`` at ``depth`` (m below
    sea level), on nodes ``grid_spacing`` m apart, over ``depth_range`` (m
    below sea level) and up to ``reach`` m away. Above the model's top its first layer
    counts.
    """
    depth_min, depth_max = depth_range
    # Padding nodes above the deepest station: one more than its height
    # over depth_min needs, so the top source stays inside the table whatever
    # the rounding of the binding's conversion to km.
    above = (float(depth.max()) - depth_min) / grid_spacing
    n_padding = math.floor(above + _ROUNDING) + 1 if above > -_ROUNDING else 0
    nx = _nodes(grid_spacing, reach)
    above = n_padding * grid_spacing
    made = {}  # (stations at one depth share their table)
    for z in np.unique(depth):
        # (a station may be below the range)
        nz = _nodes(grid_spacing, above + max(depth_max - z, 0.0))
        velocities = _cell_velocities(model, grid_spacing, nz, above - z)
        made[z] = _table(velocities, grid_spacing, nx, nz, source=n_padding)
    tables = {key: made[z] for key, z in zip(keys, depth, strict=True)}
    return StationTables(tables, n_padding)
