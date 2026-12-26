"""
PyOcto 0.2.2's interface, computed by Octo, with PyOcto's conventions in
place of seis's ([Conventions](../about/conventions.qmd)): its units (km
and km/s), its names and its tables. Scripts written for PyOcto run unchanged with

```python
import seis.associate.octo.compat as pyocto
```

in place of ``import pyocto``. `OctoAssociator` takes PyOcto's arguments
and returns its ``(events, assignments)`` DataFrames; `VelocityModel0D`,
`VelocityModel1D` and `StationSpecificVelocityModel1D` take PyOcto's and
write its table files, with PyOcto's table sizes and its reading of a
model: velocities linear between the rows. Everything else of
`seis.associate.octo` is in SI units (m, m/s) and reads a model's rows as
constant layers.

Differences: coordinate reference systems are seis
`~~seis.core.proj.Projection` objects (``get_crs`` and ``from_area``
make transverse Mercator ones), and pyproj is not needed; a pyproj ``CRS``
or a PROJ string of a transverse Mercator or UTM projection is converted.
Tables are computed by seis's 2D eikonal solvers instead of pyrocko's.
``n_threads`` and ``node_log_interval`` are accepted and ignored (the
association runs on seis's thread pool, ``RAYON_NUM_THREADS``). Picks of
phases other than P and S, which PyOcto 0.2.2 passes on to be counted as
neither, are left out with a warning. Messages are warnings rather than
log records.

The associator runs on PyOcto's km unconverted (the binding converts at
its boundary), so results match PyOcto exactly; the model classes convert
to metres when they build their `seis.associate.octo.models.TravelTimeModel`.
"""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, overload

import numpy as np
import pandas as pd

from seis._seis import octo as _octo
from seis.associate.octo.models import (
    StationTables,
    TravelTimeModel,
    TravelTimeTable,
    _table,
    _write_padding,
)
from seis.citations import cite
from seis.citations._bib import EIKONAL
from seis.core import _warn
from seis.core._checks import positive, require_columns
from seis.core.geo import wrap_longitude
from seis.core.proj import Projection, as_projection
from seis.core.select import PHASE_CODES
from seis.inventory import Inventory
from seis.warnings import MissingStationWarning, PickSkippedWarning, QualityWarning

#: Metres per km: PyOcto's arguments are in km and km/s.
_M_PER_KM = 1000.0


@overload
def _metres(value: None) -> None: ...
@overload
def _metres(value: float) -> float: ...
def _metres(value: float | None) -> float | None:
    """A PyOcto length (km) or velocity (km/s) in m or m/s (None stays)."""
    return None if value is None else float(value) * _M_PER_KM


def _si_frame(model, function: str) -> pd.DataFrame:
    """A PyOcto velocity DataFrame (depth km, vp and vs km/s) in m and m/s."""
    if not isinstance(model, pd.DataFrame):
        raise TypeError(
            f"{function}: model must be a DataFrame with depth (km), vp and vs (km/s) "
            f"columns, as in PyOcto, not {type(model).__name__}; for a seis velocity "
            "model, use seis.associate.octo.associate()"
        )
    columns = [c for c in ("depth", "vp", "vs") if c in model.columns]
    if "vp" in columns and (model["vp"] >= _M_PER_KM).any():
        raise ValueError(
            f"{function}: vp must be in km/s, as in PyOcto, and this model's looks "
            "like m/s; for a seis velocity model, use "
            "seis.associate.octo.associate()"
        )
    return model.assign(**{c: model[c] * _M_PER_KM for c in columns})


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
    model: pd.DataFrame, delta: float, nz: int, zdist: float, shift: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    P and S velocities of the ``nz - 1`` cells between the depth nodes of a
    table whose depth ``z`` is model depth ``z - shift``: the harmonic mean
    of a cell's two nodes (their mean slowness), whose velocities PyOcto's
    ``create_model`` samples down to ``zdist`` (`_node_velocities()`).
    """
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


def _pyocto_table(
    model: pd.DataFrame,
    delta: float,
    xdist: float,
    zdist: float,
    *,
    solver: str,
    shift: float = 0.0,
    n_padding: int = 0,
) -> TravelTimeTable:
    """The table of a velocity DataFrame (m and m/s), in m, for PyOcto's
    ``delta``, ``xdist`` and ``zdist`` (km), with ``n_padding`` nodes above
    the station, sized as PyOcto sizes it, in km: ``int(extent / delta) +
    1`` nodes, plus the padding (the last node is not served), whose depth
    ``z`` is model depth ``z - shift`` (m)."""
    for name, extent in (("delta", delta), ("xdist", xdist), ("zdist", zdist)):
        positive(name, extent)
    nx, nz = int(xdist / delta) + 1, int(zdist / delta) + 1 + n_padding
    step, bottom = _metres(delta), _metres(zdist + n_padding * delta)
    velocities = _cell_velocities(model, step, nz, bottom, shift)
    return _table(velocities, step, nx, nz, solver=solver, source=n_padding)


def _merge_picks(assignments: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """
    The assignments (with a pick_idx column, the row of ``picks``)
    followed by the columns of their pick rows: a pick of two events
    appears twice, also from picks that forbid duplicate labels.
    """
    rows = picks.set_flags(allows_duplicate_labels=True)
    rows = rows.iloc[assignments["pick_idx"].to_numpy()].reset_index(drop=True)
    return pd.concat([assignments.reset_index(drop=True), rows], axis=1)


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
        seis.associate.octo.models.TravelTimeModel
            A homogeneous model.
        """
        return TravelTimeModel.homogeneous(
            _metres(self.p_velocity),
            _metres(self.s_velocity),
            float(self.tolerance),
            association_cutoff_distance=_metres(self.association_cutoff_distance),
        )


@cite(*EIKONAL)
class VelocityModel1D:
    """
    A 1D model of a travel-time table (PyOcto's ``VelocityModel1D``), in
    PyOcto's units.

    Parameters
    ----------
    path : str or pathlib.Path
        A table file (``create_model``).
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
        path: str | Path,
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

    def to_model(self, station_ids: Sequence[str] | None = None) -> TravelTimeModel:
        """
        The model for the associator.

        Parameters
        ----------
        station_ids : sequence of str, optional
            Not used.

        Returns
        -------
        seis.associate.octo.models.TravelTimeModel
            A model of the table file.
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
            TravelTimeTable.read(str(self.path)),
            float(self.tolerance),
            association_cutoff_distance=_metres(self.association_cutoff_distance),
            **surface,
        )

    @staticmethod
    def create_model(
        model: pd.DataFrame,
        delta: float,
        xdist: float,
        zdist: float,
        path: str | Path,
        *,
        solver: str = "plfd",
    ) -> None:
        """
        Write the travel-time table of a 1D velocity model to a file.

        Times come from seis's 2D eikonal ``solver``, not pyrocko's. The
        table has PyOcto's ``int(xdist / delta) + 1`` by
        ``int(zdist / delta) + 1`` nodes, of which the last of each axis is
        not served.

        Parameters
        ----------
        model : pandas.DataFrame
            Columns depth (km), vp and vs (km/s); velocities linear between
            rows, as PyOcto reads them.
        delta : float
            Node spacing (km).
        xdist : float
            Epicentral distance of the table (km).
        zdist : float
            Depth of the table (km).
        path : str or pathlib.Path
            The table file to write (PyOcto's binary format).
        solver : str, default "plfd"
            The 2D eikonal solver, ``"plfd"`` or ``"fmm"``.

        Raises
        ------
        TypeError
            If ``model`` is not a DataFrame.
        """
        _pyocto_table(
            _si_frame(model, "create_model"), delta, xdist, zdist, solver=solver
        ).write(str(path))

    _adjust_depth_velocity = staticmethod(_adjust_depth_velocity)


@cite(*EIKONAL)
class StationSpecificVelocityModel1D:
    """
    One travel-time table per station (PyOcto's ``StationSpecificVelocityModel1D``),
    in PyOcto's units.

    The tables are a directory with ``<id>.pyocto`` for each station id and
    ``n_padding`` (a 4-byte integer, the nodes above each station), as
    ``create_model`` writes it (`seis.associate.octo.models.StationTables`).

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
        seis.associate.octo.models.TravelTimeModel
            A model of one table per station.

        Raises
        ------
        ValueError
            If ``station_ids`` is None, ``path`` is not a directory, the
            ``n_padding`` file is missing or invalid, or a station's table is
            missing.
        """
        if station_ids is None:
            raise ValueError("a station-specific model needs the station ids")
        return StationTables.read(self.path, station_ids).model(
            station_ids,
            float(self.tolerance),
            _metres(self.association_cutoff_distance),
        )

    @staticmethod
    def create_model(
        model: pd.DataFrame,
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
        number goes into the ``n_padding`` file of the directory. Tables are
        sized as PyOcto sizes them (`VelocityModel1D.create_model()`).

        Parameters
        ----------
        model : pandas.DataFrame
            As for `VelocityModel1D.create_model()` (depths below sea
            level).
        delta : float
            Node spacing (km).
        xdist : float
            Epicentral distance of the tables (km).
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

        Raises
        ------
        TypeError
            If ``model`` is not a DataFrame.
        """
        n_padding = math.ceil(z_padding_thickness / delta)
        model = _si_frame(model, "create_model")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        # One table at a time, written as made, as PyOcto does.
        for sid, elevation in zip(station["id"], station["elevation"], strict=True):
            _pyocto_table(
                model,
                delta,
                xdist,
                zdist,
                solver=solver,
                shift=float(elevation) + n_padding * _metres(delta),
                n_padding=n_padding,
            ).write(str(path / f"{sid}.pyocto"))
        _write_padding(path, n_padding)


def _pick_codes(picks: pd.DataFrame, station_ids) -> tuple[np.ndarray, np.ndarray]:
    """
    Station rows and phase codes (0 P, 1 S) of a PyOcto pick table:
    ``station`` ids of ``station_ids`` (unique) and ``phase`` strings whose
    first character is ``"P"`` or ``"S"``, as PyOcto reads them. Picks at
    unknown stations (`MissingStationWarning`) or of other phases
    (`PickSkippedWarning`) get station row -1, which leaves them out.
    """
    index = pd.Index(list(station_ids))
    if index.has_duplicates:
        dup = sorted(set(index[index.duplicated()].astype(str)))
        raise ValueError(f"station ids must be unique; repeated: {dup}")
    station = index.get_indexer(picks["station"].astype(str))
    first = picks["phase"].astype(str).str[:1].to_numpy()
    phase = np.select(
        [first == "P", first == "S"], [PHASE_CODES["P"], PHASE_CODES["S"]], -1
    )
    _warn.warn_events(
        MissingStationWarning,
        "without station information left out",
        picks["station"][station < 0].astype(str),
        noun="station(s) with picks",
    )
    other = picks["phase"][(phase < 0) & (station >= 0)].astype(str)
    _warn.warn_events(
        PickSkippedWarning,
        "not P or S left out",
        other,
        noun="pick(s) of phase(s)",
        count=len(other),
    )
    station = np.where(phase < 0, -1, station).astype(np.int64)
    return station, np.maximum(phase, 0).astype(np.int64)


def _run(
    picks: pd.DataFrame,
    stations: pd.DataFrame,
    model: TravelTimeModel,
    location_model: TravelTimeModel | None,
    settings: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Associate PyOcto's tables (km, times in s) with resolved models: its
    events (idx, time, x, y, z in km, picks) and bare assignments
    (event_idx, pick_idx, the row of ``picks``, and residual), as PyOcto's
    ``_parse_events`` makes them.
    """
    require_columns(stations, ("id", "x", "y", "z"), "stations")
    require_columns(picks, ("station", "phase", "time"), "picks")
    station, phase = _pick_codes(picks, stations["id"].astype(str))
    delays = {
        f"station_{p}_delay": np.nan_to_num(
            stations[f"{p}_residual"].to_numpy(dtype=np.float64), nan=0.0
        )
        for p in "ps"
        if f"{p}_residual" in stations.columns
    }
    out = _octo.associate(
        stations["x"].to_numpy(dtype=np.float64),
        stations["y"].to_numpy(dtype=np.float64),
        stations["z"].to_numpy(dtype=np.float64),
        picks["time"].to_numpy(dtype=np.float64),
        station,
        phase,
        model=model,
        location_model=location_model,
        _km=True,
        **delays,
        **settings,
    )
    events = pd.DataFrame(
        {
            "idx": np.arange(len(out["time"]), dtype=np.int64),
            "time": out["time"],
            "x": out["x"],
            "y": out["y"],
            "z": out["depth"],
            "picks": out["n_picks"],
        }
    )
    assignments = pd.DataFrame(
        {
            "event_idx": out["assignment_event"],
            "pick_idx": out["assignment_pick"],
            "residual": out["assignment_residual"],
        }
    )
    return events, assignments


#: Constructor arguments of `OctoAssociator` that set association
#: settings, with PyOcto 0.2.2's defaults.
_ARGUMENTS = {
    "min_node_size": 10.0,
    "min_node_size_location": 1.5,
    "pick_match_tolerance": 1.5,
    "min_interevent_time": 3.0,
    "exponential_edt": False,
    "edt_pick_std": 1.0,
    "max_pick_overlap": 4,
    "n_picks": 10,
    "n_p_picks": 3,
    "n_s_picks": 3,
    "n_p_and_s_picks": 3,
    "refinement_iterations": 3,
    "time_slicing": 1200.0,
    "queue_memory_protection_dfs_size": 500000,
    "location_split_depth": 6,
    "location_split_return": 4,
    "min_pick_fraction": 0.25,
}
#: The core's names of the settings that PyOcto names otherwise.
_CORE_NAMES = {
    "n_picks": "min_picks",
    "n_p_picks": "min_p_picks",
    "n_s_picks": "min_s_picks",
    "n_p_and_s_picks": "min_p_and_s_picks",
    "pick_match_tolerance": "max_residual",
}


def _proj_dict(text: str) -> dict[str, Any]:
    """The parameters of a PROJ string (``+proj=tmerc +lat_0=1 ...``)."""
    out: dict[str, Any] = {}
    for word in text.split():
        key, _, value = word.lstrip("+").partition("=")
        out[key] = value if value else None
    return out


_EPSG_UTM = re.compile(r"^EPSG:(32[67])(\d\d)$", re.IGNORECASE)


class LocalCRS:
    """
    A projection to local x and y (km, as PyOcto) with false easting and
    northing. The seis projection is in m; this converts.

    Parameters
    ----------
    projection : seis.core.proj.Projection
        The seis `~~seis.core.proj.Projection`.
    x0 : float, default 0.0
        False easting (km), added to x.
    y0 : float, default 0.0
        False northing (km), added to y.
    """

    def __init__(self, projection: Projection, x0: float = 0.0, y0: float = 0.0):
        self.projection = projection
        self.x0 = float(x0)
        self.y0 = float(y0)

    def to_xy(self, latitude, longitude) -> tuple[np.ndarray, np.ndarray]:
        """
        Project latitudes and longitudes to local x and y.

        Parameters
        ----------
        latitude : array_like of float
            Latitudes (degrees).
        longitude : array_like of float
            Longitudes (degrees).

        Returns
        -------
        x, y : numpy.ndarray
            Easting and northing (km), with the false easting and northing.
        """
        x, y = self.projection.to_xy(
            np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
        )
        return np.asarray(x) / _M_PER_KM + self.x0, np.asarray(y) / _M_PER_KM + self.y0

    def to_latlon(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert local x and y back to latitudes and longitudes.

        Parameters
        ----------
        x : array_like of float
            Easting (km), with the false easting.
        y : array_like of float
            Northing (km), with the false northing.

        Returns
        -------
        latitude, longitude : numpy.ndarray
            Latitudes and longitudes (degrees; longitudes wrapped to
            [-180, 180)).
        """
        lat, lon = self.projection.to_latlon(
            (np.asarray(x, dtype=float) - self.x0) * _M_PER_KM,
            (np.asarray(y, dtype=float) - self.y0) * _M_PER_KM,
        )
        return np.asarray(lat), np.asarray(wrap_longitude(lon))

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, LocalCRS)
            and self.projection == other.projection
            and (self.x0, self.y0) == (other.x0, other.y0)
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"LocalCRS({self.projection.to_string()!r}, x0={self.x0}, y0={self.y0})"


def as_crs(crs) -> LocalCRS | None:
    """
    Convert a coordinate reference system to a `LocalCRS`.

    Parameters
    ----------
    crs : LocalCRS, seis.core.proj.Projection, str, dict or pyproj.CRS, optional
        A `LocalCRS` (returned as is), a seis ``Projection`` (or its
        text), a PROJ string or dict of a ``tmerc`` or ``utm`` projection, an
        ``EPSG:326xx``/``EPSG:327xx`` UTM code, or an object with
        ``to_dict()`` giving such a dict (a pyproj ``CRS``).

    Returns
    -------
    LocalCRS or None
        The local projection; None for None.

    Raises
    ------
    TypeError
        If ``crs`` is of none of these kinds.
    ValueError
        If a PROJ string or dict (or a pyproj ``CRS``) is not a transverse
        Mercator or UTM projection, its units are not m or km, or a UTM zone
        is not 1 to 60.
    """
    if crs is None or isinstance(crs, LocalCRS):
        return crs
    if isinstance(crs, Projection):
        return LocalCRS(crs)
    if isinstance(crs, str):
        m = _EPSG_UTM.match(crs.strip())
        if m:
            params = {"proj": "utm", "zone": m.group(2)}
            if m.group(1) == "327":
                params["south"] = None
            return _from_dict(params)
        if "+proj=" in crs or crs.lstrip().startswith("proj="):
            return _from_dict(_proj_dict(crs))
        return LocalCRS(as_projection(crs))
    if isinstance(crs, dict):
        return _from_dict(crs)
    if hasattr(crs, "to_dict"):
        return _from_dict(crs.to_dict())
    raise TypeError(
        "crs: must be a seis Projection, a PROJ string or dict, or a pyproj CRS, "
        f"got {type(crs).__name__}"
    )


def _from_dict(params: dict) -> LocalCRS:
    """A `LocalCRS` of PROJ parameters (tmerc or utm)."""
    kind = params.get("proj")
    units = params.get("units", "m")
    if units not in ("m", "km"):
        raise ValueError(f"CRS units need to be meter or kilometer, not {units!r}")
    ellipsoid = str(params.get("ellps") or params.get("datum") or "GRS80")
    ellipsoid = {"WGS 84": "WGS84"}.get(ellipsoid, ellipsoid)
    if kind == "utm":
        zone = int(params["zone"])
        if not 1 <= zone <= 60:
            raise ValueError(f"UTM zone must be 1 to 60, not {zone}")
        south = "south" in params
        lat0, lon0, k = 0.0, zone * 6.0 - 183.0, 0.9996
        x0, y0 = 500.0, 10000.0 if south else 0.0
    elif kind == "tmerc":
        lat0 = float(params.get("lat_0", 0.0))
        lon0 = float(params.get("lon_0", 0.0))
        k = float(params.get("k", params.get("k_0", 1.0)))
        x0 = float(params.get("x_0", 0.0)) / 1000.0
        y0 = float(params.get("y_0", 0.0)) / 1000.0
    else:
        raise ValueError(
            "only transverse Mercator (tmerc, utm) projections are supported, "
            f"not {kind!r}"
        )
    proj = Projection.from_proj("tmerc", ellipsoid, lat0, lon0, scale=k)
    return LocalCRS(proj, x0, y0)


def get_crs(stations: pd.DataFrame, warning_limit_deg: float = 15.0) -> LocalCRS:
    """
    A transverse Mercator projection centred on the stations (PyOcto's ``get_crs``).

    The projection (km, WGS84) is centred in the middle of the stations'
    latitude and longitude.

    Parameters
    ----------
    stations : pandas.DataFrame
        The stations: latitude and longitude columns (degrees).
    warning_limit_deg : float, default 15.0
        Warn when the stations span more than this many degrees of latitude
        or longitude.

    Returns
    -------
    LocalCRS
        The projection.

    Warns
    -----
    QualityWarning
        If the stations span more than ``warning_limit_deg``, or span the
        longitude discontinuity (the antimeridian).
    """
    lat = stations["latitude"].to_numpy(dtype=float)
    lon = stations["longitude"].to_numpy(dtype=float)
    min_lon, max_lon = lon.min(), lon.max()
    if max_lon - min_lon > 180:
        _warn.warn(QualityWarning, "Projection spanning longitude discontinuity")
        min_lon = lon[lon > 0].min()
        max_lon = lon[lon < 0].max() + 360
    lat0 = (lat.min() + lat.max()) / 2
    lon0 = (min_lon + max_lon) / 2
    if lon0 > 180:
        lon0 -= 360
    if max(max_lon - min_lon, lat.max() - lat.min()) > warning_limit_deg:
        _warn.warn(
            QualityWarning,
            f"Stations span more than {warning_limit_deg} degrees, "
            "the coordinate projection might be inaccurate.",
        )
    return LocalCRS(Projection.from_proj("tmerc", "WGS84", float(lat0), float(lon0)))


@cite("lomax2000")
class OctoAssociator:
    """
    PyOcto's associator, with PyOcto's interface and units (km, km/s).

    Takes PyOcto 0.2.2's arguments (see its documentation for their
    meanings) plus ``legacy_pyocto``.

    Parameters
    ----------
    xlim : tuple of float
        Search volume in x (km).
    ylim : tuple of float
        Search volume in y (km).
    zlim : tuple of float
        Search volume in depth (km, positive down).
    velocity_model : object
        The association model: `VelocityModel0D`, `VelocityModel1D`,
        `StationSpecificVelocityModel1D`, or another object whose
        ``to_model(station_ids)`` gives a
        `seis.associate.octo.models.TravelTimeModel`, as in PyOcto.
    time_before : float
        Overlap of consecutive time slices (s); at least the longest travel
        time through the network.
    min_node_size : float, default 10.0
        Octree nodes no larger than this (km; a second counts as 5 km) start
        the event creation.
    min_node_size_location : float, default 1.5
        Size (km) at which the location search stops.
    pick_match_tolerance : float, default 1.5
        Largest difference between a predicted and an observed arrival for
        matching a pick to an event (s).
    min_interevent_time : float, default 3.0
        Events closer in time are merged, keeping the one with more picks
        (s).
    exponential_edt : bool, default False
        Use the exponential (Gaussian) EDT loss for locations.
    edt_pick_std : float, default 1.0
        Standard deviation of the exponential EDT loss (s).
    max_pick_overlap : int, default 4
        Most picks two events may share; above it the smaller event is
        removed.
    n_picks : int, default 10
        Fewest picks of an event.
    n_p_picks : int, default 3
        Fewest stations with a P pick.
    n_s_picks : int, default 3
        Fewest stations with an S pick.
    n_p_and_s_picks : int, default 3
        Fewest stations with both a P and an S pick.
    refinement_iterations : int, default 3
        Rounds of locating an event and matching picks to it.
    time_slicing : float, default 1200.0
        Length of a time slice (s).
    node_log_interval : int, default 0
        Ignored (PyOcto's logging interval).
    queue_memory_protection_dfs_size : int, default 500000
        Nodes beyond this many in the priority queue are searched depth
        first.
    location_split_depth : int, default 6
        Levels each location step looks ahead.
    location_split_return : int, default 4
        Of those, the levels only sampled, not descended.
    min_pick_fraction : float, default 0.25
        Distance criterion, as in PyOcto: the stations active in the time
        slice are ordered by distance from the node, and the picks of the
        stations beyond the last place where at least this fraction of the
        stations up to it have picks are dropped (a local shortfall closer in
        drops nothing if the fraction recovers farther out); 0 turns it off.
    second_pass_overwrites : dict, optional
        Settings that replace those above in further passes over the picks
        not yet associated (as in PyOcto); the key ``"iterations"`` is the
        number of passes (default 1). The passes stop early, with a
        warning, when one associates no events.
    n_threads : int, optional
        Ignored: the association runs on seis's thread pool
        (``RAYON_NUM_THREADS``).
    velocity_model_location : object, optional
        The location model (default ``velocity_model``), of the same kinds.
    crs : object, optional
        The local projection (km): anything `as_crs()` takes.
    legacy_pyocto : bool, default False
        Reproduce 0.2.2's results exactly, see the crate's PORTING.md.

    Warns
    -----
    QualityWarning
        If a required pick count is lower than other counts imply, with the
        effective count (as PyOcto logs it).
    """

    def __init__(
        self,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        zlim: tuple[float, float],
        velocity_model,
        time_before: float,
        min_node_size: float = 10.0,
        min_node_size_location: float = 1.5,
        pick_match_tolerance: float = 1.5,
        min_interevent_time: float = 3.0,
        exponential_edt: bool = False,
        edt_pick_std: float = 1.0,
        max_pick_overlap: int = 4,
        n_picks: int = 10,
        n_p_picks: int = 3,
        n_s_picks: int = 3,
        n_p_and_s_picks: int = 3,
        refinement_iterations: int = 3,
        time_slicing: float = 1200.0,
        node_log_interval: int = 0,
        queue_memory_protection_dfs_size: int = 500000,
        location_split_depth: int = 6,
        location_split_return: int = 4,
        min_pick_fraction: float = 0.25,
        second_pass_overwrites: dict[str, Any] | None = None,
        n_threads: int | None = None,
        velocity_model_location=None,
        crs=None,
        legacy_pyocto: bool = False,
    ):
        self.xlim = xlim
        self.ylim = ylim
        self.zlim = zlim
        self.time_before = time_before
        self.min_node_size = min_node_size
        self.min_node_size_location = min_node_size_location
        self.pick_match_tolerance = pick_match_tolerance
        self.min_interevent_time = min_interevent_time
        self.exponential_edt = exponential_edt
        self.edt_pick_std = edt_pick_std
        self.max_pick_overlap = max_pick_overlap
        self.n_picks = n_picks
        self.n_p_picks = n_p_picks
        self.n_s_picks = n_s_picks
        self.n_p_and_s_picks = n_p_and_s_picks
        self.refinement_iterations = refinement_iterations
        self.time_slicing = time_slicing
        self.node_log_interval = node_log_interval
        self.queue_memory_protection_dfs_size = queue_memory_protection_dfs_size
        self.location_split_depth = location_split_depth
        self.location_split_return = location_split_return
        self.min_pick_fraction = min_pick_fraction
        self.second_pass_overwrites = second_pass_overwrites
        self.n_threads = n_threads
        self.legacy_pyocto = legacy_pyocto
        self.velocity_model_association = velocity_model
        self.velocity_model_location = (
            velocity_model
            if velocity_model_location is None
            else velocity_model_location
        )
        self.crs = crs
        self._pick_count_warnings()

    def _pick_count_warnings(self) -> None:
        """PyOcto's notes on pick counts that other counts override."""
        n, n_p, n_s, n_ps = (
            self.n_picks,
            self.n_p_picks,
            self.n_s_picks,
            self.n_p_and_s_picks,
        )
        both = "the number of stations with both P and S pick"
        checks = [
            (n, n_p + n_s, "picks", f"the sum of the required P ({n_p}) and S ({n_s})"),
            (n, 2 * n_ps, "picks", f"twice {both} ({n_ps})"),
            (n_p, n_ps, "P picks", f"{both} ({n_ps})"),
            (n_s, n_ps, "S picks", f"{both} ({n_ps})"),
        ]
        for have, need, what, reason in checks:
            if have < need:
                _warn.warn(
                    QualityWarning,
                    f"The required number of {what} per event ({have}) is lower than "
                    f"{reason}. The effective number of {what} required "
                    f"will be {need}.",
                    stacklevel=3,
                )

    @property
    def crs(self) -> LocalCRS | None:
        """The local projection (km), None if not set."""
        return self._crs

    @crs.setter
    def crs(self, value) -> None:
        self._crs = as_crs(value)

    def _settings(self, second_pass: bool = False) -> dict:
        out = {k: getattr(self, k) for k in _ARGUMENTS}
        out["legacy_pyocto"] = self.legacy_pyocto
        limits = {
            "xlim": self.xlim,
            "ylim": self.ylim,
            "zlim": self.zlim,
            "time_before": self.time_before,
        }
        if second_pass:
            for key, value in (self.second_pass_overwrites or {}).items():
                if key == "iterations":
                    continue
                if key in limits:
                    limits[key] = value
                elif key in out or key in ("n_threads", "node_log_interval"):
                    out[key] = value
                else:
                    raise KeyError(
                        f"Invalid overwrite '{key}'. All overwrites need to be valid "
                        "config parameters."
                    )
        out.pop("n_threads", None)
        out.pop("node_log_interval", None)
        out = {_CORE_NAMES.get(k, k): v for k, v in out.items()}
        limits["depth_range"] = limits.pop("zlim")  # the core's name
        return limits | out

    def associate(
        self, picks: pd.DataFrame, stations: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Associate a PyOcto pick table with a PyOcto station table.

        Parameters
        ----------
        picks : pandas.DataFrame
            PyOcto picks: columns station, phase and time.
        stations : pandas.DataFrame
            PyOcto stations: columns id, x, y, z and optionally p_residual
            and s_residual.

        Returns
        -------
        events : pandas.DataFrame
            PyOcto's events: idx, time, x, y, z and picks.
        assignments : pandas.DataFrame
            PyOcto's assignments: event_idx, pick_idx, residual and the
            columns of the picks.

        Raises
        ------
        ValueError
            If ``stations`` has no x, y and z columns (see
            `transform_stations()`).
        TypeError
            If a model has no ``to_model``.
        KeyError
            If ``second_pass_overwrites`` names an unknown setting.

        Warns
        -----
        QualityWarning
            If a second pass associates no more events.
        """
        if any(c not in stations.columns for c in "xyz"):
            raise ValueError(
                "Colums 'x', 'y', and 'z' expected in station dataframe but not "
                "present. The associator needs a local coordinate projection to run. "
                "Use the transform_stations function to add it or add it manually "
                "(it returns a new table: stations = "
                "associator.transform_stations(stations))."
            )
        passes = [self._settings()]
        second = self.second_pass_overwrites
        iterations = 0 if second is None else second.get("iterations", 1)
        if iterations > 0:  # (PyOcto reads the overwrites only then)
            passes.append(self._settings(second_pass=True))
        assoc, loc = self._models(stations)
        events, assignments = _run(picks, stations, assoc, loc, passes[0])
        picks_org = picks.copy(deep=False)
        picks_org["idx"] = np.arange(len(picks_org), dtype=np.int64)
        if iterations > 0:
            settings = passes[1]
            for i in range(iterations):
                rest = picks_org[~picks_org["idx"].isin(assignments["pick_idx"])]
                events2, assignments2 = _run(rest, stations, assoc, loc, settings)
                if len(events2) == 0:
                    _warn.warn(
                        QualityWarning,
                        f"Did not associate more events after {i + 1} second pass "
                        "iterations.",
                    )
                    break
                if len(events) > 0:
                    shift = events["idx"].max() + 1
                    events2["idx"] += shift
                    assignments2["event_idx"] += shift
                assignments2["pick_idx"] = rest["idx"].to_numpy()[
                    assignments2["pick_idx"].to_numpy()
                ]
                events = pd.concat([events, events2])
                events = events.sort_values("time").reset_index(drop=True)
                assignments = pd.concat([assignments, assignments2], ignore_index=True)
        labels = {*picks.columns, *picks.index.names}
        if not picks.flags.allows_duplicate_labels or (
            {"idx", *assignments.columns} & labels
        ):
            # PyOcto's merge: its suffixes for shared column names, its
            # error for an index level named like a key, and its flags
            assignments = pd.merge(
                assignments,
                picks_org,
                left_on="pick_idx",
                right_on="idx",
                validate="m:1",
            )
            return events, assignments.drop(columns="idx")
        # the same table: pick_idx is the row of picks
        return events, _merge_picks(assignments, picks)

    def _models(self, stations: pd.DataFrame):
        """The association and location models, of the stations' ids."""
        ids = stations["id"].astype(str).tolist()

        def resolve(value):
            if not hasattr(value, "to_model"):
                raise TypeError(
                    "velocity models of OctoAssociator are PyOcto's model classes "
                    "(VelocityModel0D, VelocityModel1D, "
                    f"StationSpecificVelocityModel1D), not {type(value).__name__}; "
                    "seis's own models (in m) go to "
                    "seis.associate.octo.associate()"
                )
            return value.to_model(ids)

        assoc = resolve(self.velocity_model_association)
        if self.velocity_model_location is self.velocity_model_association:
            return assoc, assoc
        return assoc, resolve(self.velocity_model_location)

    def associate_seisbench(self, picks, stations: pd.DataFrame):
        """
        Associate a list of SeisBench picks.

        Parameters
        ----------
        picks : list of seisbench.util.Pick
            SeisBench picks (``trace_id``, ``peak_time``, ``peak_value``,
            ``phase``).
        stations : pandas.DataFrame
            PyOcto stations, as for `associate()`.

        Returns
        -------
        events, assignments : pandas.DataFrame
            As `associate()` returns them.
        """
        df = pd.DataFrame(
            [
                {
                    "station": p.trace_id,
                    "time": p.peak_time.timestamp,
                    "probability": p.peak_value,
                    "phase": p.phase,
                }
                for p in picks
            ],
            columns=["station", "time", "probability", "phase"],
        )
        return self.associate(df, stations)

    def associate_gamma(self, picks: pd.DataFrame, stations: pd.DataFrame):
        """
        Associate picks and stations in GaMMA's format.

        Parameters
        ----------
        picks : pandas.DataFrame
            GaMMA picks: columns timestamp (datetimes), type (the phase) and
            id (the station).
        stations : pandas.DataFrame
            GaMMA stations: columns id, x(km), y(km) and z(km); z is
            negated, as PyOcto does.

        Returns
        -------
        events, assignments : pandas.DataFrame
            As `associate()` returns them.
        """
        picks = picks.rename(
            columns={"timestamp": "time", "type": "phase", "id": "station"}
        )
        stations = stations.rename(columns={"x(km)": "x", "y(km)": "y", "z(km)": "z"})
        stations["z"] = -stations["z"]
        picks["time"] = picks["time"].apply(lambda x: x.timestamp())
        picks["phase"] = picks["phase"].apply(str.upper)
        return self.associate(picks, stations)

    def associate_real(self, pick_path: str | Path, station_path: str | Path):
        """
        Associate the pick directory and station file of REAL.

        Parameters
        ----------
        pick_path : str or pathlib.Path
            REAL's pick directory: files ``NET.STA.PHASE.txt`` with columns
            time, confidence and amplitude.
        station_path : str or pathlib.Path
            REAL's station file: columns longitude, latitude, network,
            station, channel and elevation (km). The stations are projected
            with ``crs`` (`transform_stations()`).

        Returns
        -------
        events, assignments : pandas.DataFrame
            As `associate()` returns them.

        Raises
        ------
        ValueError
            If the directory holds no pick files or ``crs`` is not set.
        """
        picks = self._real_parse_picks(Path(pick_path))
        stations = self.transform_stations(
            self._real_parse_stations(Path(station_path))
        )
        return self.associate(picks, stations)

    @staticmethod
    def _real_parse_stations(station_path: Path) -> pd.DataFrame:
        stations = pd.read_csv(
            station_path,
            names=[
                "longitude",
                "latitude",
                "network",
                "station",
                "channel",
                "elevation",
            ],
            sep=r"\s+",
        )
        stations["elevation"] *= 1e3
        stations["id"] = (
            stations["network"].astype(str)
            + "."
            + stations["station"].astype(str)
            + "."
        )
        return stations

    @staticmethod
    def _real_parse_picks(pick_path: Path) -> pd.DataFrame:
        picks = []
        for pick_file in sorted(pick_path.iterdir()):
            parts = pick_file.name.split(".")
            if not pick_file.name.endswith(".txt") or len(parts) != 4:
                continue
            net, sta, phase, _ = parts
            block = pd.read_csv(
                pick_file, names=["time", "confidence", "amplitude"], sep=r"\s+"
            )
            block["phase"] = phase.upper()
            block["station"] = f"{net}.{sta}."
            picks.append(block)
        if not picks:
            raise ValueError(f"no REAL pick files (NET.STA.PHASE.txt) in {pick_path}")
        return pd.concat(picks)

    def inventory_to_df(self, inventory) -> pd.DataFrame:
        """
        The stations of an inventory as a PyOcto station table.

        Parameters
        ----------
        inventory : seis.Inventory or obspy.Inventory
            The inventory.

        Returns
        -------
        pandas.DataFrame
            One row per location code and one for the empty code: id
            (``NET.STA.LOC``), longitude, latitude and elevation (m),
            projected with ``crs`` (`transform_stations()`).

        Raises
        ------
        ValueError
            If ``crs`` is not set.
        """
        if isinstance(inventory, Inventory):
            table = inventory.stations
            names = table["network"] + "." + table["station"]
            place = table[["longitude", "latitude", "elevation"]].to_numpy().tolist()
            found = zip(names, place, inventory._locations(), strict=True)
        else:
            found = (
                (
                    f"{net.code}.{sta.code}",
                    [sta.longitude, sta.latitude, sta.elevation],
                    [c.location_code for c in sta],
                )
                for net in inventory
                for sta in net
            )
        rows = [
            (f"{name}.{loc}", *place)
            for name, place, locations in found
            for loc in dict.fromkeys([*locations, ""])
        ]
        df = pd.DataFrame(rows, columns=["id", "longitude", "latitude", "elevation"])
        return self.transform_stations(df)

    get_crs = staticmethod(get_crs)

    @classmethod
    def from_area(
        cls,
        lat: tuple[float, float],
        lon: tuple[float, float],
        zlim: tuple[float, float],
        velocity_model,
        time_before: float,
        **kwargs,
    ) -> OctoAssociator:
        """
        An associator for a latitude, longitude and depth box.

        The projection is `get_crs()`'s for the box's corners.

        Parameters
        ----------
        lat : tuple of float
            Minimum and maximum latitude (degrees).
        lon : tuple of float
            Minimum and maximum longitude (degrees); a maximum below the
            minimum crosses the antimeridian.
        zlim : tuple of float
            Search volume in depth (km, positive down).
        velocity_model : object
            The association model, as for `OctoAssociator`.
        time_before : float
            Overlap of consecutive time slices (s).
        **kwargs
            The other arguments of `OctoAssociator` (not ``crs``).

        Returns
        -------
        OctoAssociator
            The associator, with ``crs`` set.
        """
        crs = get_crs(pd.DataFrame({"latitude": list(lat), "longitude": list(lon)}))
        xlim, ylim = _bounds(crs, lat, lon)
        return cls(xlim, ylim, zlim, velocity_model, time_before, crs=crs, **kwargs)

    def _require_crs(self, message: str) -> LocalCRS:
        if self.crs is None:
            raise ValueError(message)
        return self.crs

    def transform_stations(self, stations: pd.DataFrame) -> pd.DataFrame:
        """
        A copy of a station table with projected coordinates.

        Unlike PyOcto's, it does not change ``stations``: keep the result
        (``stations = associator.transform_stations(stations)``).

        Parameters
        ----------
        stations : pandas.DataFrame
            Stations with latitude, longitude (degrees) and optionally
            elevation (m) columns.

        Returns
        -------
        pandas.DataFrame
            A new table: ``stations`` with x and y (km) and, given an
            elevation, z (km below zero).

        Raises
        ------
        ValueError
            If ``crs`` is not set.
        """
        crs = self._require_crs(
            "CRS is not set. Use 'associator.crs = associator.get_crs(stations)' to "
            "automatically set a CRS. Alternatively, set a CRS manually."
        )
        x, y = crs.to_xy(stations["latitude"], stations["longitude"])
        out = stations.assign(x=x, y=y)
        if "elevation" in stations.columns:
            out["z"] = -stations["elevation"] / 1e3
        return out

    def transform_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """
        A copy of an event table with geographic coordinates.

        Unlike PyOcto's, it does not change ``events``: keep the result.

        Parameters
        ----------
        events : pandas.DataFrame
            Events with x, y and z (km) columns, as `associate()` returns
            them.

        Returns
        -------
        pandas.DataFrame
            A new table: ``events`` with latitude, longitude (degrees) and
            depth (km); a copy of an empty table.

        Raises
        ------
        ValueError
            If ``crs`` is not set.
        """
        crs = self._require_crs(
            "CRS is not set. Most likely, the associator was not used to transform the "
            "station coordinates. Please manually transform the event coordinates."
        )
        if len(events) == 0:
            return events.copy()
        lat, lon = crs.to_latlon(events["x"], events["y"])
        return events.assign(latitude=lat, longitude=lon, depth=events["z"])

    @staticmethod
    def to_nonlinloc(
        assignments: pd.DataFrame, path: str | Path, pick_std: float = 0.05
    ) -> None:
        """
        Write the assignments as a NonLinLoc observation file.

        Parameters
        ----------
        assignments : pandas.DataFrame
            Assignments as `associate()` returns them: columns event_idx,
            station, phase and time (a datetime, or seconds since 1970 UTC).
        path : str or pathlib.Path
            The file to write.
        pick_std : float, default 0.05
            Gaussian uncertainty of the picks (s).
        """
        with open(path, "w") as f:
            for event_idx, group in assignments.groupby("event_idx"):
                f.write(f"PUBLIC_ID E{event_idx:08d}\n")
                for _, pick in group.iterrows():
                    time = pick["time"]
                    if not isinstance(time, datetime.datetime):
                        time = datetime.datetime.fromtimestamp(time, datetime.UTC)
                    day = time.strftime("%Y%m%d")
                    hourmin = time.strftime("%H%M")
                    second = time.strftime("%S.%f")[:-2]
                    phase = pick["phase"].upper()
                    f.write(
                        f"{pick['station']:6s} ?    ?    ? {phase}      ? {day} "
                        f"{hourmin}   {second} GAU  {pick_std:.2e} -1.00e+00 "
                        "-1.00e+00 -1.00e+00\n"
                    )
                f.write("\n")


def _bounds(crs: LocalCRS, lat, lon, n: int = 21) -> tuple[tuple, tuple]:
    """The projected bounds of a latitude and longitude box, densified
    along its edges (as pyproj's ``transform_bounds``)."""
    lon0, lon1 = lon
    if lon1 < lon0:  # across the antimeridian
        lon1 += 360.0
    la = np.linspace(lat[0], lat[1], n)
    lo = np.linspace(lon0, lon1, n)
    edge_lat = np.concatenate([la, la, np.full(n, lat[0]), np.full(n, lat[1])])
    edge_lon = np.concatenate([np.full(n, lon0), np.full(n, lon1), lo, lo])
    x, y = crs.to_xy(edge_lat, edge_lon)
    return (float(x.min()), float(x.max())), (float(y.min()), float(y.max()))


__all__ = [
    "LocalCRS",
    "OctoAssociator",
    "StationSpecificVelocityModel1D",
    "VelocityModel0D",
    "VelocityModel1D",
    "as_crs",
    "get_crs",
]
