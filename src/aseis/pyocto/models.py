"""
Velocity models of the associator: travel-time tables built from aseis
1D velocity models (`aseis.core.velocity.layered_model()`), and
PyOcto's model classes (``VelocityModel0D``, ``VelocityModel1D``,
``StationSpecificVelocityModel1D``) with their
``create_model`` table builders, which use aseis's 2D eikonal solvers
instead of pyrocko's and write PyOcto's binary table files.

The tables and `travel_time_table()` are in SI units (m, m/s, s), as is
all of aseis. PyOcto's model classes take PyOcto's km and km/s, so that
PyOcto scripts run unchanged; they convert to metres in `_metres()`.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import overload

import numpy as np
import pandas as pd
import xarray as xr

import aseis.io as aio
from aseis._aseis import pyocto as _po
from aseis.core.velocity import require_1d, velocity_at

#: A 1D travel-time table (:class:`aseis._aseis.pyocto.TravelTimeTable`):
#: P and S times on ``nx`` x ``nz`` nodes spaced ``delta`` m by epicentral
#: distance and depth below the station. ``TravelTimeTable.read(path)``
#: and ``table.write(path)`` use PyOcto's binary file format.
TravelTimeTable = _po.TravelTimeTable

#: A model of the associator (:class:`aseis._aseis.pyocto.TravelTimeModel`):
#: ``TravelTimeModel.homogeneous``, ``.table`` or ``.station_tables``.
TravelTimeModel = _po.TravelTimeModel


#: What to do instead of giving PyOcto a 3D velocity model.
_THREE_D_ALTERNATIVE = "give a 1D model, a (vp, vs) pair or travel-time tables"


def _shape(delta: float, xdist: float, zdist: float) -> tuple[int, int]:
    """Nodes of a table covering ``xdist`` x ``zdist`` (as PyOcto)."""
    for name, v in (("delta", delta), ("xdist", xdist), ("zdist", zdist)):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be positive and finite, not {v}")
    return int(xdist / delta) + 1, int(zdist / delta) + 1


def travel_time_table(
    model: xr.Dataset | pd.DataFrame | str | os.PathLike,
    *,
    delta: float = 1000.0,
    xdist: float,
    zdist: float,
    solver: str = "plfd",
) -> TravelTimeTable:
    """
    The travel-time table of a 1D model, computed by a 2D eikonal solver.

    The table covers epicentral distances up to ``xdist`` and depths up to
    ``zdist`` below the datum (depth 0 of the model); the station is at the
    datum.

    Parameters
    ----------
    model : xarray.Dataset, pandas.DataFrame, str or os.PathLike
        A 1D aseis model (a Dataset, `aseis.core.velocity.layered_model()`),
        whose cells take the velocity at their centre, a DataFrame with
        depth (m), vp and vs (m/s) columns (velocities linear between rows,
        as PyOcto's ``create_model`` reads them), or a file of a 1D model
        (`aseis.io.read_velocity_model()`).
    delta : float, default 1000.0
        Node spacing (m).
    xdist : float
        Largest epicentral distance of the table (m).
    zdist : float
        Largest depth of the table (m below the datum).
    solver : str, default "plfd"
        The 2D eikonal solver: ``"plfd"`` (Podvin-Lecomte) or ``"fmm"``
        (fast marching).

    Returns
    -------
    TravelTimeTable
        P and S times on the nodes. Times are stored in single precision by
        the solvers.

    Raises
    ------
    ValueError
        If ``delta``, ``xdist`` or ``zdist`` is not positive and finite, the
        model (or the file's) is not 1D, or the DataFrame lacks a column or
        has decreasing depths.
    TypeError
        If ``model`` is neither a Dataset, a DataFrame nor a path.
    """
    if isinstance(model, str | os.PathLike):
        model = aio.as_velocity_model(
            model, program="PyOcto", only_1d=_THREE_D_ALTERNATIVE
        )
    return table_of(model, delta, xdist, zdist, solver=solver)


def _adjust_depth_velocity(depth1, depth2, vp1, vp2, vs1, vs2, zdist):
    """PyOcto's ``VelocityModel1D._adjust_depth_velocity``: the interval
    clipped to ``[0, zdist]``, with the velocities interpolated linearly."""
    slope_p = (vp2 - vp1) / (depth2 - depth1)
    slope_s = (vs2 - vs1) / (depth2 - depth1)
    d1 = min(max(depth1, 0), zdist)
    d2 = min(max(depth2, 0), zdist)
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
    delta: float,
    nz: int,
    zdist: float,
    shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    P and S velocities of the ``nz - 1`` cells between the depth nodes of
    a table whose depth ``z`` is model depth ``z - shift``. A 1D aseis
    model (Dataset) gives the velocity at each cell's centre. A PyOcto DataFrame
    (``depth``, ``vp``, ``vs``) gives node velocities as PyOcto's
    ``create_model`` samples it (`_node_velocities()`), and a cell
    takes the harmonic mean of its two nodes (their mean slowness).
    """
    if isinstance(model, xr.Dataset):
        require_1d(model, "PyOcto", _THREE_D_ALTERNATIVE)
        centres = (np.arange(nz - 1) + 0.5) * delta - shift
        return velocity_at(model, centres, "P"), velocity_at(model, centres, "S")
    if not isinstance(model, pd.DataFrame):
        raise TypeError(
            "model must be a DataFrame with depth, vp and vs columns or a 1D aseis "
            f"velocity model (an xarray.Dataset), not {type(model).__name__}"
        )
    missing = {"depth", "vp", "vs"} - set(model.columns)
    if missing:
        raise ValueError(f"velocity model is missing columns {sorted(missing)}")
    depth = model["depth"].to_numpy(float) + shift
    if len(depth) == 0 or np.any(np.diff(depth) < 0):
        raise ValueError("velocity model depths must be given and not decrease")

    def cells(v: str) -> np.ndarray:
        at = _node_velocities(depth, model[v].to_numpy(float), delta, nz, zdist)
        return 2.0 / (1.0 / at[:-1] + 1.0 / at[1:])

    return cells("vp"), cells("vs")


def _node_velocities(depth, values, delta: float, nz: int, zdist: float):
    """
    Velocities at ``nz`` depth nodes ``delta`` apart of a profile linear
    between rows (``depth`` in table depth), sampled as PyOcto's
    ``create_model`` does: each interval, clipped to ``[0, zdist]``, fills
    nodes ``int(top / delta)`` to ``int(bottom / delta)`` (exclusive) with
    evenly spaced values, and the last value fills the nodes below. Nodes
    the original leaves at its initial 1 km/s (above the first row in
    ``VelocityModel1D.create_model``, and its last node when the profile
    reaches below ``zdist``) take the nearest sampled velocity instead.
    """
    nodes = np.full(nz, np.nan)
    for i in range(len(depth) - 1):
        d1, d2, v1, v2 = depth[i], depth[i + 1], values[i], values[i + 1]
        if d2 > d1:
            d1, d2, v1, v2, _, _ = _adjust_depth_velocity(d1, d2, v1, v2, 0, 0, zdist)
        else:  # a step: no nodes inside, nor a slope
            d1 = d2 = min(max(d1, 0.0), zdist)
        k1, k2 = int(d1 / delta), int(d2 / delta)
        nodes[k1:k2] = np.linspace(v1, v2, k2 - k1, endpoint=False)
        if i == len(depth) - 2:
            nodes[k2:] = v2
    if len(depth) == 1:
        nodes[:] = values[0]
    return pd.Series(nodes).bfill().ffill().to_numpy()


def table_of(
    model: pd.DataFrame | xr.Dataset,
    delta: float,
    xdist: float,
    zdist: float,
    *,
    solver: str = "plfd",
    shift: float = 0.0,
    source: int = 0,
) -> TravelTimeTable:
    """
    The travel-time table of a 1D model, with a depth shift and station node.

    Parameters
    ----------
    model : pandas.DataFrame or xarray.Dataset
        A 1D aseis model (a Dataset) or a DataFrame (m, m/s), see
        `travel_time_table()`.
    delta : float
        Node spacing (m).
    xdist : float
        Largest epicentral distance of the table (m).
    zdist : float
        Largest depth of the table (m).
    solver : str, default "plfd"
        The 2D eikonal solver, ``"plfd"`` or ``"fmm"``.
    shift : float, default 0.0
        Depth shift (m): model depth ``z - shift`` is at table depth ``z``.
    source : int, default 0
        The depth node of the station.

    Returns
    -------
    TravelTimeTable
        P and S times on the nodes.
    """
    nx, nz = _shape(delta, xdist, zdist)
    vp, vs = _cell_velocities(model, delta, nz, zdist, shift)
    return TravelTimeTable.from_velocities(
        np.ascontiguousarray(vp, dtype=float),
        np.ascontiguousarray(vs, dtype=float),
        delta,
        nx,
        nz,
        source=source,
        solver=solver,
    )


#: Metres per km: PyOcto's arguments are in km and km/s.
_M_PER_KM = 1000.0


@overload
def _metres(value: None) -> None: ...
@overload
def _metres(value: float) -> float: ...
def _metres(value: float | None) -> float | None:
    """A PyOcto length (km) or velocity (km/s) in m or m/s (None stays)."""
    return None if value is None else float(value) * _M_PER_KM


def _si_frame(model):
    """A PyOcto velocity DataFrame (depth km, vp and vs km/s) in m and m/s;
    anything else as given."""
    if not isinstance(model, pd.DataFrame):
        return model
    columns = [c for c in ("depth", "vp", "vs") if c in model.columns]
    return model.assign(**{c: model[c] * _M_PER_KM for c in columns})


class VelocityModel0D:
    """
    A homogeneous velocity model (PyOcto's ``VelocityModel0D``), in PyOcto's
    units.

    Parameters
    ----------
    p_velocity : float
        P velocity (km/s).
    s_velocity : float
        S velocity (km/s).
    tolerance : float
        Tolerance of the arrival windows (s).
    association_cutoff_distance : float, optional
        Only stations up to this distance (km) take part in the octree
        search; None for no cutoff.
    """

    def __init__(
        self,
        p_velocity: float,
        s_velocity: float,
        tolerance: float,
        association_cutoff_distance: float | None = None,
    ):
        self.p_velocity = p_velocity
        self.s_velocity = s_velocity
        self.tolerance = tolerance
        self.association_cutoff_distance = association_cutoff_distance

    def to_model(self, station_ids: Sequence[str] | None = None) -> TravelTimeModel:
        """
        The model for the associator.

        Parameters
        ----------
        station_ids : sequence of str, optional
            Not used.

        Returns
        -------
        TravelTimeModel
            A homogeneous model.
        """
        return TravelTimeModel.homogeneous(
            _metres(self.p_velocity),
            _metres(self.s_velocity),
            float(self.tolerance),
            association_cutoff_distance=_metres(self.association_cutoff_distance),
        )


class VelocityModel1D:
    """
    A 1D model of a travel-time table (PyOcto's ``VelocityModel1D``), in
    PyOcto's units.

    Parameters
    ----------
    path : str, pathlib.Path or TravelTimeTable
        A table file (``create_model``) or a `TravelTimeTable`.
    tolerance : float
        Tolerance of the arrival windows (s).
    association_cutoff_distance : float, optional
        Only stations up to this epicentral distance (km) take part in the
        octree search; None for no cutoff.
    surface_p_velocity : float, optional
        P velocity of the elevation correction (km/s, default 5.3).
    surface_s_velocity : float, optional
        S velocity of the elevation correction (km/s, default 3.1).
    """

    def __init__(
        self,
        path: str | Path | TravelTimeTable,
        tolerance: float,
        association_cutoff_distance: float | None = None,
        surface_p_velocity: float | None = None,
        surface_s_velocity: float | None = None,
    ):
        self.path = path
        self.tolerance = tolerance
        self.association_cutoff_distance = association_cutoff_distance
        self.surface_p_velocity = surface_p_velocity
        self.surface_s_velocity = surface_s_velocity

    def table(self) -> TravelTimeTable:
        """
        The travel-time table, read from ``path`` unless ``path`` is one.

        Returns
        -------
        TravelTimeTable
            The table of the model.
        """
        if isinstance(self.path, TravelTimeTable):
            return self.path
        return TravelTimeTable.read(str(self.path))

    def to_model(self, station_ids: Sequence[str] | None = None) -> TravelTimeModel:
        """
        The model for the associator.

        Parameters
        ----------
        station_ids : sequence of str, optional
            Not used.

        Returns
        -------
        TravelTimeModel
            A model of the travel-time table (`table()`).
        """
        surface = {
            k: _metres(v)
            for k, v in (
                ("surface_p_velocity", self.surface_p_velocity),
                ("surface_s_velocity", self.surface_s_velocity),
            )
            if v is not None
        }
        return TravelTimeModel.table(
            self.table(),
            float(self.tolerance),
            association_cutoff_distance=_metres(self.association_cutoff_distance),
            **surface,
        )

    @staticmethod
    def create_model(
        model: pd.DataFrame | xr.Dataset,
        delta: float,
        xdist: float,
        zdist: float,
        path: str | Path,
        *,
        solver: str = "plfd",
    ) -> None:
        """
        Write the travel-time table of a 1D velocity model to a file.

        Times come from aseis's 2D eikonal ``solver``, not pyrocko's.

        Parameters
        ----------
        model : pandas.DataFrame or xarray.Dataset
            A DataFrame with columns depth (km), vp and vs (km/s;
            velocities linear between rows, as PyOcto reads it) or a 1D
            aseis model (a Dataset, in m and m/s).
        delta : float
            Node spacing (km).
        xdist : float
            Largest epicentral distance of the table (km).
        zdist : float
            Largest depth of the table (km).
        path : str or pathlib.Path
            The table file to write (PyOcto's binary format).
        solver : str, default "plfd"
            The 2D eikonal solver, ``"plfd"`` or ``"fmm"``.
        """
        table_of(
            _si_frame(model),
            _metres(delta),
            _metres(xdist),
            _metres(zdist),
            solver=solver,
        ).write(str(path))

    _adjust_depth_velocity = staticmethod(_adjust_depth_velocity)


def _station_tables_model(
    path: str | Path,
    station_ids: Sequence[str] | None,
    tolerance: float,
    association_cutoff_distance: float | None = None,
) -> TravelTimeModel:
    """
    The model of a directory of station tables (as
    `StationSpecificVelocityModel1D.create_model()` writes it) for the
    given stations, the cutoff in m: the one place the native API and the
    PyOcto-compatible class (which converts its km) build it.

    Raises
    ------
    ValueError
        If ``station_ids`` is None, ``path`` is not a directory, the
        ``n_padding`` file is missing or invalid, or a station's table is
        missing.
    """
    if station_ids is None:
        raise ValueError("a station-specific model needs the station ids")
    path = Path(path)
    if not path.is_dir():
        raise ValueError(
            f"{path} must be a directory of travel-time tables "
            "(StationSpecificVelocityModel1D.create_model)"
        )
    padding = path / "n_padding"
    if not padding.is_file():
        raise ValueError(
            f'{padding}: the file "n_padding" with the number of padding nodes is '
            "missing; rebuild the model with create_model()"
        )
    data = padding.read_bytes()
    if len(data) < 4:
        raise ValueError(f"{padding} does not hold a 4-byte integer")
    (n_padding,) = struct.unpack("<i", data[:4])
    if n_padding < 0:
        raise ValueError(f"{padding} holds a negative padding ({n_padding})")
    tables = []
    for sid in station_ids:
        f = path / f"{sid}.pyocto"
        if not f.is_file():
            raise ValueError(f"travel-time table of station {sid!r} not found: {f}")
        tables.append(TravelTimeTable.read(str(f)))
    return TravelTimeModel.station_tables(
        tables,
        n_padding,
        float(tolerance),
        association_cutoff_distance=association_cutoff_distance,
    )


class StationSpecificVelocityModel1D:
    """
    One travel-time table per station (PyOcto's ``StationSpecificVelocityModel1D``),
    in PyOcto's units.

    The tables are a directory with ``<id>.pyocto`` for each station id and
    ``n_padding`` (a 4-byte integer, the nodes above each station), as
    ``create_model`` writes it.

    Parameters
    ----------
    path : str or pathlib.Path
        The directory.
    tolerance : float
        Tolerance of the arrival windows (s).
    association_cutoff_distance : float, optional
        Only stations up to this epicentral distance (km) take part in the
        octree search; None for no cutoff.
    """

    def __init__(
        self,
        path: str | Path,
        tolerance: float,
        association_cutoff_distance: float | None = None,
    ):
        self.path = path
        self.tolerance = tolerance
        self.association_cutoff_distance = association_cutoff_distance

    def to_model(self, station_ids: Sequence[str] | None = None) -> TravelTimeModel:
        """
        The model for the associator, with the tables of the given stations.

        Parameters
        ----------
        station_ids : sequence of str
            The station ids, in station order; required despite the default.

        Returns
        -------
        TravelTimeModel
            A model of one table per station.

        Raises
        ------
        ValueError
            If ``station_ids`` is None, ``path`` is not a directory, the
            ``n_padding`` file is missing or invalid, or a station's table is
            missing.
        """
        return _station_tables_model(
            self.path,
            station_ids,
            float(self.tolerance),
            _metres(self.association_cutoff_distance),
        )

    @staticmethod
    def create_model(
        model: pd.DataFrame | xr.Dataset,
        delta: float,
        xdist: float,
        zdist: float,
        z_padding_thickness: float,
        station: pd.DataFrame,
        path: str | Path,
        *,
        solver: str = "plfd",
    ) -> None:
        """
        Write a travel-time table for each station into a directory.

        Each station is ``ceil(z_padding_thickness / delta)`` nodes below
        its table's top, so that events above the station are covered; that
        number goes into the ``n_padding`` file of the directory.

        Parameters
        ----------
        model : pandas.DataFrame or xarray.Dataset
            As for `VelocityModel1D.create_model()` (depths below sea
            level).
        delta : float
            Node spacing (km).
        xdist : float
            Largest epicentral distance of the tables (km).
        zdist : float
            Depth extent of each table below its padding, i.e. below the
            station's node (km).
        z_padding_thickness : float
            Thickness (km) of the padding above each station.
        station : pandas.DataFrame
            The stations: columns id and elevation (m above sea level).
        path : str or pathlib.Path
            The directory, created if needed.
        solver : str, default "plfd"
            The 2D eikonal solver, ``"plfd"`` or ``"fmm"``.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        n_padding = int(np.ceil(z_padding_thickness / delta))
        model = _si_frame(model)
        delta_m, xdist_m = _metres(delta), _metres(xdist)
        zdist_m = _metres(zdist + n_padding * delta)
        for sid, elevation in zip(station["id"], station["elevation"], strict=True):
            shift = float(elevation) + n_padding * delta_m
            table = table_of(
                model,
                delta_m,
                xdist_m,
                zdist_m,
                solver=solver,
                shift=shift,
                source=n_padding,
            )
            table.write(str(path / f"{sid}.pyocto"))
        (path / "n_padding").write_bytes(struct.pack("<i", n_padding))


__all__ = [
    "StationSpecificVelocityModel1D",
    "TravelTimeModel",
    "TravelTimeTable",
    "VelocityModel0D",
    "VelocityModel1D",
    "table_of",
    "travel_time_table",
]
