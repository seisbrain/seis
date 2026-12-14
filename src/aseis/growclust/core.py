"""Relative relocation of earthquake clusters with the GrowClust rewrite."""

from __future__ import annotations

import math
import os
import time as _time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from aseis._aseis import growclust as _growclust
from aseis.core import warnings as aw
from aseis.core._keys import id_strings
from aseis.core.checks import require_columns
from aseis.core.params import Defaults
from aseis.core.relative import DT_COLUMNS, check_differential_times, dt_events
from aseis.core.stations import StationsLike, channel_table, first_channels
from aseis.core.times import checked_ns, epoch_seconds
from aseis.core.velocity import VelocityModel

PROGRAM = "growclust"

#: The compiled original's table sizes; the default grids use the same
#: spacing as the reference wrapper so that results are comparable.
_MAX_DEPTH_NODES = 201
_MAX_DISTANCE_NODES = 501

#: Keyword names that differ from the binding's (Rust) parameter names.
_RUST_NAMES = {
    "min_cc": "rmin",
    "max_station_distance_km": "delmax",
    "max_rms": "rmsmax",
    "min_pair_cc": "rpsavgmin",
    "min_cc_keep": "rmincut",
    "min_good": "ngoodmin",
    "n_bootstrap": "nboot",
    "min_ray_parameter": "rayparam_min",
}

#: The keywords of :func:`relocate_tables` (and :func:`aseis.growclust.relocate`)
#: and, in the comment, the GrowClust (``grow_params``) or GrowClust3D
#: parameter of each.
_KEYWORDS = (
    "min_cc",  # rmin: correlation used for event-pair similarity
    "max_station_distance_km",  # delmax
    "max_rms",  # rmsmax (s): maximum RMS residual of a merge
    "min_pair_cc",  # rpsavgmin
    "min_cc_keep",  # rmincut
    "min_good",  # ngoodmin
    "p_only",  # iponly
    "n_bootstrap",  # nboot
    "min_ray_parameter",  # rayparam_min (s/km)
    "distmax",
    "distmax2",
    "nclustshiftmin",
    "hshiftmax",
    "vshiftmax",
    "rmedmax",
    "boxwid",
    "nit",
    "norm",  # irelonorm: 1 = L1, 2 = L2, 3 = robust L2
    "tdifmax",
    "seed",  # iseed
    "samp_type",  # 1 = resample each pair, 2 = resample all at once
    "vpvs_factor",  # Vp/Vs: S ray-parameter cut, a station's missing grid
    "maxlink",  # GrowClust3D only
    "nbeststa",  # GrowClust3D only
    "torgdifmax",  # GrowClust3D only
    "shallow",  # GrowClust3D shallowmode
)

DEFAULTS = Defaults({k: _growclust.DEFAULTS[_RUST_NAMES.get(k, k)] for k in _KEYWORDS})
"""
Defaults of the options of :func:`relocate_tables` and :func:`relocate`.

The values come from the Rust crate. The mapping is read-only;
``dict(DEFAULTS)`` is an editable copy. None given as a keyword means the
default. ``vpvs_factor`` is a Vp/Vs ratio used in two places. With a
velocity model it scales the S ray-parameter cut of the travel-time tables
(``min_ray_parameter`` x factor for S, GrowClust's ``rayparam_min`` rule),
and None means the model's mean Vp/Vs, not the value here; it has no other
effect there, since the model's Vs is always given. With grids it converts
a station's only grid to its missing phase (S = P x factor, P = S /
factor), and None means the value here.
"""

#: Former or original parameter names and the keyword that replaces each.
_REPLACED = {
    "params": "flat keywords (e.g. distmax=5.0)",
    "irelonorm": "norm",
    "iseed": "seed",
    "shallowmode": "shallow",
    "iponly": "p_only",
    **{rust: flat for flat, rust in _RUST_NAMES.items()},
}
#: Keywords that only GrowClust3D uses, and the keyword that only the
#: travel-time tables of a velocity model use.
_THREE_D_ONLY = ("maxlink", "nbeststa", "torgdifmax", "shallow")
_TABLE_ONLY = ("min_ray_parameter",)

#: The differential-time columns GrowClust needs: the shared ones without
#: ``weight``, which it does not read (a missing one is added as NaN).
_DT_REQUIRED = tuple(c for c in DT_COLUMNS if c != "weight")

RESULT_COLUMNS = (
    "event_id",
    "time",
    "latitude",
    "longitude",
    "depth",
    "horizontal_uncertainty",
    "depth_uncertainty",
    "time_uncertainty",
    "standard_error",
    "relocated",
    "cluster",
    "cluster_size",
    "n_pairs",
    "n_dt_p",
    "n_dt_s",
    "rms_p",
    "rms_s",
)
"""Columns of the result table of :func:`relocate_tables`, in order.

The names follow the obsplus events schema where one exists.
"""

TravelTimeTables = _growclust.TravelTimeTables
"""
P and S travel-time tables of a layered model (GrowClust's VZFILLIN and DEPTABLE).

Build them with :func:`travel_time_tables`. The class is the Rust
binding's: ``TravelTimeTables(depth, vp, vs, **params)`` takes the model's
points (``depth`` in km below the model top, or radius with
``vzmodel_type=2``; ``vp`` and ``vs`` in km/s, a Vs of 0 meaning
``vp / vpvs_factor``) and the grid and ray-parameter cut as keywords
(``tt_dep0``, ``tt_dep1``, ``tt_ddep``, ``tt_del0``, ``tt_del1``,
``tt_ddel`` in km, ``rayparam_min``, ``vpvs_factor``, ``vzmodel_type``);
other keywords are accepted and ignored. Its ``depth`` and ``distance``
arrays (km) are the table axes, ``p`` and ``s`` the travel times (s) and
``fine_model`` the interpolated model.
"""

Projection = _growclust.Projection
"""
A map projection of GrowClust3D's frame (the Rust binding's class).

``Projection(kind, ellipsoid, latitude, longitude, rotation=0.0,
parallels=None, *, scale=1.0, false_easting=0.0)``: ``kind`` is ``"tmerc"``,
``"aeqd"``, ``"merc"`` or ``"lcc"`` (with ``parallels=(lat1, lat2)``) on the
named ``ellipsoid`` (``"WGS84"``, ``"GRS80"``, ``"clrk66"``, ... as in
PROJ), about the origin (``latitude``, ``longitude``, degrees; for
``merc`` the latitude of true scale), followed by a rotation of the axes by
``rotation`` degrees. Coordinates are x (east) and y (north) in km.
``tmerc`` also takes the ``scale`` on the central meridian and a
``false_easting`` (km) added to x before the rotation; points more than
about 150 degrees of arc from its central meridian are outside its domain
and project to infinity, as in PROJ. ``forward`` and ``inverse`` convert
arrays of coordinates, and ``Projection.from_nll`` reads a NonLinLoc
``TRANSFORM``.
"""


class GrowClustWarning(aw.AseisWarning):
    """Base class of the warnings of :mod:`aseis.growclust`."""


class UnusableEventWarning(GrowClustWarning, aw.EventSkippedWarning):
    """Events without a usable origin (time, latitude, longitude) are left out."""


class UnknownEventWarning(GrowClustWarning):
    """Differential times name events that are not relocated; they are dropped."""


class MissingStationWarning(GrowClustWarning, aw.MissingStationWarning):
    """Differential times at stations without coordinates or travel-time grids."""


class TravelTimeWarning(GrowClustWarning):
    """Events lie outside the velocity model or travel-time grids."""


class DifferentialTimeWarning(GrowClustWarning):
    """Differential times larger than ``tdifmax`` in magnitude are dropped."""


class TimeOutOfRangeWarning(GrowClustWarning, aw.TimeOutOfRangeWarning):
    """
    Relocated origin times outside ``datetime64[ns]``.

    Those events are reported as not relocated (time NaT).
    """


class MissingCorrelationWarning(GrowClustWarning, aw.MissingCorrelationWarning):
    """
    Differential times lack a correlation.

    Cross-correlation differential times (``kind`` "cc") without a
    correlation (``cc`` NaN: failed) are left out; or rows without a
    ``kind`` and with ``cc`` NaN are read as catalog times (rxcor 1.0) next
    to cross-correlation ones.
    """


def _warn(category: type[GrowClustWarning], what: str, items, noun: str) -> None:
    """One warning ``"<n> <noun> <what>: a, b and <m> more"`` (distinct items)."""
    aw.warn_events(category, what, items, noun=noun)


@dataclass(frozen=True)
class TravelTimeGrid:
    """
    A travel-time grid of one station and phase for GrowClust3D.

    Attributes
    ----------
    data
        Travel times (s), float32 or float64, read in place (a memory map
        works). ``kind="volume"``: shape ``(nx, ny, nz)``, axes x (east),
        y (north) in the rotated projected frame of ``projection`` and
        depth (km below sea level). ``kind="distance"``: shape
        ``(1, n_distance, n_depth)`` (or 2-D ``(n_distance, n_depth)``) by
        epicentral distance from the station, as NonLinLoc ``TIME2D``
        grids.
    origin, spacing
        Position of the first node and node spacing (km) along the three
        axes (the first is ignored for distance grids).
    kind
        ``"volume"`` or ``"distance"``.
    scale
        Factor applied to the values (e.g. Vp/Vs to use a P grid for S).
    projection
        The :class:`Projection` of the grid's frame, if known; it must match
        the projection used for the relocation.

    Values outside the grid are extrapolated linearly from its edge; above
    its top the ``shallow`` option applies (``"flat"`` by default).
    """

    data: np.ndarray
    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]
    kind: str = "volume"
    scale: float = 1.0
    projection: object | None = None

    def __post_init__(self):
        data = np.asanyarray(self.data)
        if data.dtype not in (np.float32, np.float64):
            data = data.astype(np.float64)
        if self.kind not in ("volume", "distance"):
            raise ValueError(f"kind must be 'volume' or 'distance', got {self.kind!r}")
        if self.kind == "distance" and data.ndim == 2:
            data = data[np.newaxis]
        if data.ndim != 3:
            raise ValueError(f"grid data must be 3-D, got shape {data.shape}")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "origin", tuple(float(v) for v in self.origin))
        object.__setattr__(self, "spacing", tuple(float(v) for v in self.spacing))


_NLL_KINDS = {"TIME": "volume", "TIME2D": "distance"}


def _projection_of(transform: Mapping | None):
    """The :class:`Projection` of a NonLinLoc transform dict (None for
    none); a transform without an equivalent raises ValueError."""
    if not transform:
        return None
    nan = float("nan")  # a missing origin fails the binding's checks
    return Projection.from_nll(
        transform["projection"],
        transform.get("ellipsoid") or "",
        transform.get("latitude", nan),
        transform.get("longitude", nan),
        transform.get("rotation", 0.0),
        transform.get("parallels"),
        scale=transform.get("scale", 1.0),
        false_easting=transform.get("false_easting", 0.0),
    )


def as_travel_time_grid(grid) -> TravelTimeGrid:
    """
    Adapt a grid object to :class:`TravelTimeGrid`.

    Parameters
    ----------
    grid : object
        A :class:`TravelTimeGrid`, or any object that exposes the values as
        ``data`` (or ``values``), the geometry as ``origin`` and ``spacing``
        (km), the grid type as ``kind`` (``"volume"``/``"distance"``) or
        ``grid_type`` (``"TIME"``/``"TIME2D"``), and optionally ``scale``
        and a ``projection`` (a :class:`Projection`) or a ``transform``
        dict (as returned by ``parse_nll_header``).

    Returns
    -------
    TravelTimeGrid
        ``grid`` itself if it is one, else a new grid on its values.

    Raises
    ------
    TypeError
        When ``grid`` has no values or no grid type.
    """
    if isinstance(grid, TravelTimeGrid):
        return grid
    data = getattr(grid, "data", None)
    if data is None:
        data = getattr(grid, "values", None)
    kind = getattr(grid, "kind", None)
    if kind is None:
        kind = _NLL_KINDS.get(str(getattr(grid, "grid_type", "")).upper())
    if data is None or kind is None:
        raise TypeError(
            f"cannot use {type(grid).__name__} as a travel-time grid: it needs data "
            "(or values), origin, spacing and kind (or a TIME/TIME2D grid_type)"
        )
    projection = getattr(grid, "projection", None)
    if projection is None:
        projection = _projection_of(getattr(grid, "transform", None))
    return TravelTimeGrid(
        data=data,
        origin=tuple(grid.origin),
        spacing=tuple(grid.spacing),
        kind=kind,
        scale=float(getattr(grid, "scale", 1.0)),
        projection=projection,
    )


def read_nll_grid(path: str | os.PathLike) -> TravelTimeGrid:
    """
    Read a NonLinLoc travel-time grid (``TIME`` or ``TIME2D``; the
    ``.hdr`` and ``.buf`` pair, given by either name or the common stem).
    The values are memory-mapped, not read into memory: the ``.buf`` file
    stays mapped while the grid's ``data`` (or anything made from it) is
    alive. Do not overwrite or truncate the file in the meantime: Windows
    refuses to (``OSError`` EINVAL), and on Linux and macOS reading a
    truncated mapping crashes the process (SIGBUS). Drop the grid first,
    or copy it with ``np.array(grid.data)``. The header is checked
    before the file is mapped, so a refused grid leaves no mapping.
    """
    path = Path(path)
    stem = path.with_suffix("") if path.suffix in (".hdr", ".buf") else path
    hdr = Path(f"{stem}.hdr")
    head = _growclust.parse_nll_header(hdr.read_text())
    kind = _NLL_KINDS.get(head["grid_type"].upper())
    if kind is None:
        raise ValueError(f"{hdr}: not a travel-time grid ({head['grid_type']})")
    dtype = {"FLOAT": np.float32, "DOUBLE": np.float64}.get(head["data_type"].upper())
    if dtype is None:
        raise ValueError(f"{hdr}: unsupported data type {head['data_type']}")
    # Before mapping: a refused transform must not leave the file mapped
    # (an exception's traceback keeps the frame's locals alive, e.g. as
    # sys.last_value in an interactive session).
    projection = _projection_of(head["transform"])
    data = np.memmap(Path(f"{stem}.buf"), dtype=dtype, mode="r", shape=head["n"])
    return TravelTimeGrid(
        data=data,
        origin=head["origin"],
        spacing=head["spacing"],
        kind=kind,
        projection=projection,
    )


def model_nodes(
    velocity_model: VelocityModel, max_depth_km: float, datum_km: float = 0.0
):
    """
    Depth, Vp and Vs points of a layered model as GrowClust reads them.

    Interfaces are repeated depths, and the points extend below
    ``max_depth_km`` (km below sea level) as the reference wrapper does.
    The model's depths are km below sea level, as everywhere in aseis.
    GrowClust measures its model's depths from the datum, the top of its
    model, where its stations are: ``datum_km`` (km above sea level, e.g.
    the mean station elevation). The returned depths are therefore km
    below the datum (model depth + ``datum_km``), starting at 0. A model
    whose top is below the datum has its top layer extended up to it; the
    part of a model above the datum is cut off.
    """
    bottom = max(max_depth_km * 2 + 20.0, float(velocity_model.depth[-1]) + 10.0)
    top = -float(datum_km)
    # The layer at the datum and those below it, the first from the datum.
    first = max(int(np.searchsorted(velocity_model.depth, top, side="right")) - 1, 0)
    model = VelocityModel(
        depth=np.r_[top, velocity_model.depth[first + 1 :]],
        vp=velocity_model.vp[first:],
        vs=velocity_model.vs[first:],
    )
    depth, vp = model.nodes(bottom, "P")
    _, vs = model.nodes(bottom, "S")
    return depth - top, vp, vs


def table_grid(max_depth_km: float, max_distance_km: float) -> dict[str, float]:
    """
    Travel-time table grid parameters with the reference wrapper's spacing.

    Parameters
    ----------
    max_depth_km : float
        Deepest source (km); the tables reach 1.5 times this plus 10 km.
    max_distance_km : float
        Farthest station (km); the tables reach this plus 20 km.

    Returns
    -------
    dict of str to float
        ``tt_dep0``, ``tt_dep1``, ``tt_ddep``, ``tt_del0``, ``tt_del1`` and
        ``tt_ddel`` (km), the keywords of :class:`TravelTimeTables`.
    """
    dep1 = math.ceil(max_depth_km * 1.5 + 10.0)
    del1 = math.ceil(max_distance_km + 20.0)
    return {
        "tt_dep0": 0.0,
        "tt_dep1": float(dep1),
        "tt_ddep": max(0.5, math.ceil(dep1 / (_MAX_DEPTH_NODES - 1) * 10) / 10),
        "tt_del0": 0.0,
        "tt_del1": float(del1),
        "tt_ddel": max(1.0, math.ceil(del1 / (_MAX_DISTANCE_NODES - 1) * 10) / 10),
    }


def travel_time_tables(
    velocity_model: VelocityModel,
    max_depth_km: float,
    max_distance_km: float,
    *,
    datum_km: float = 0.0,
    min_ray_parameter: float | None = None,
    **params,
) -> TravelTimeTables:
    """
    Compute the P and S travel-time tables of a layered model.

    Parameters
    ----------
    velocity_model : VelocityModel
        Layered model, depths in km below sea level.
    max_depth_km : float
        Deepest source (km below sea level); see :func:`table_grid`.
    max_distance_km : float
        Farthest station (km); see :func:`table_grid`.
    datum_km : float, default 0.0
        Datum (km above sea level) where the stations are; see :func:`model_nodes`.
    min_ray_parameter : float, optional
        Smallest P ray parameter (s/km), GrowClust's ``rayparam_min``.
    **params
        Grid or other keywords of :class:`TravelTimeTables`, which override these.

    Returns
    -------
    TravelTimeTables
        Tables whose depths are km below ``datum_km``, the ``datum`` to give
        the relocation with them.

    Notes
    -----
    The S ray-parameter cut is ``min_ray_parameter`` x ``vpvs_factor``,
    which defaults here to the model's mean Vp/Vs.
    """
    depth, vp, vs = model_nodes(velocity_model, max_depth_km, datum_km)
    kwargs = {
        **table_grid(max_depth_km, max_distance_km),
        "vpvs_factor": float(velocity_model.vp_vs.mean()),
        "rayparam_min": min_ray_parameter,
        **params,
    }
    return TravelTimeTables(depth, vp, vs, **kwargs)


def relocate_arrays(
    time,
    latitude,
    longitude,
    depth,
    station_latitude,
    station_longitude,
    station_elevation,
    event1,
    event2,
    station,
    phase,
    dt,
    rxcor=None,
    *,
    tables: TravelTimeTables | None = None,
    grids=None,
    p_grid=None,
    s_grid=None,
    projection=None,
    **params,
) -> dict:
    """
    Relocate events given as arrays (the Rust binding with array checks).

    Parameters
    ----------
    time : array_like of float
        Origin time of each event (s).
    latitude : array_like of float
        Latitude of each event (degrees).
    longitude : array_like of float
        Longitude of each event (degrees).
    depth : array_like of float
        Depth of each event (km below sea level).
    station_latitude : array_like of float
        Latitude of each station (degrees).
    station_longitude : array_like of float
        Longitude of each station (degrees).
    station_elevation : array_like of float
        Elevation of each station (m).
    event1 : array_like of int
        0-based index of each differential time's first event.
    event2 : array_like of int
        0-based index of each differential time's second event.
    station : array_like of int
        0-based station index of each differential time.
    phase : array_like of int
        Phase of each differential time: 1 = P, 2 = S.
    dt : array_like of float
        Differential time, travel time 1 minus travel time 2 (s).
    rxcor : array_like of float
        Cross-correlation coefficient of each differential time.
    tables : TravelTimeTables, optional
        Travel-time tables of a layered model (:func:`travel_time_tables`).
    grids : list of TravelTimeGrid, optional
        Travel-time grids; selects GrowClust3D and needs a ``projection``.
    p_grid : array_like of int, optional
        Index in ``grids`` of each station's P grid, -1 for none.
    s_grid : array_like of int, optional
        Index in ``grids`` of each station's S grid, -1 for none.
    projection : Projection, optional
        The GrowClust3D frame; selects GrowClust3D.
    **params
        Parameters of the binding, named as the fields of the Rust ``Config``.

    Returns
    -------
    dict
        The binding's results: ``events``, ``clusters`` and ``merges``
        column dicts (depths in km), ``summary``, ``bootstrap`` (None or
        resampled locations of shape ``(nboot, n_events)``), ``datum_km``,
        ``warnings`` and ``settings`` (every parameter as the relocation
        resolved it, named as the binding's keywords). Missing values are
        NaN.

    Raises
    ------
    TypeError
        Without ``rxcor``, or with the former ``weight``.
    ValueError
        For grids without a projection, and for arrays or parameters the
        binding refuses.

    Notes
    -----
    ``tables`` runs the Fortran GrowClust algorithm unless a ``projection``
    is given, which selects the GrowClust3D algorithm in projected
    coordinates. ``params`` are the parameters of
    ``aseis._aseis.growclust.relocate`` (e.g. ``rmsmax``, ``nboot``,
    ``datum="stations"``) and, for GrowClust3D, ``maxlink``, ``nbeststa``,
    ``torgdifmax`` and ``shallow``; None means the default.

    A ``datum`` (km above sea level) places the top of the tables, whose
    depths are counted from it, never the depths given or returned: build
    the tables with the same ``datum_km`` (:func:`travel_time_tables`).

    ``rxcor`` is what ``rmin``, ``rpsavgmin`` and ``rmincut`` select on; it
    was ``weight`` before the migration onto the shared core. Arrays of the
    right dtype are read in place.
    """
    if "weight" in params or rxcor is None:
        raise TypeError(
            "relocate_arrays() needs rxcor, the cross-correlation coefficient of "
            "each differential time (weight= is replaced by rxcor=)"
        )

    def f64(a):
        return np.asarray(a, dtype=np.float64)

    def i64(a):
        return np.asarray(a, dtype=np.int64)

    args = (
        f64(time),
        f64(latitude),
        f64(longitude),
        f64(depth),
        f64(station_latitude),
        f64(station_longitude),
        f64(station_elevation),
        i64(event1),
        i64(event2),
        i64(station),
        i64(phase),
        f64(dt),
        f64(rxcor),
    )
    if projection is None:
        if grids is not None:
            raise ValueError("travel-time grids need a projection")
        return _growclust.relocate(*args, tables=tables, **params)
    if grids is not None:
        specs = []
        for g in grids:
            g = as_travel_time_grid(g)
            specs.append((g.data, g.kind, g.origin, g.spacing, g.scale))
        grids = specs
        p_grid = None if p_grid is None else i64(p_grid)
        s_grid = None if s_grid is None else i64(s_grid)
    return _growclust.relocate_3d(
        *args,
        projection=projection,
        tables=tables,
        grids=grids,
        p_grid=p_grid,
        s_grid=s_grid,
        **params,
    )


def _config(options: Mapping, three_d: bool, grids: bool = False) -> dict:
    """Rust parameters of the keyword arguments (None skipped), checked by
    the binding on empty inputs so that a bad value fails before any work.
    ``three_d``: GrowClust3D (a projection or grids); ``grids``: travel-time
    grids, which the table-only keywords cannot apply to."""
    unknown = set(options) - set(DEFAULTS)
    replaced = sorted(unknown & set(_REPLACED))
    if replaced:
        raise TypeError(
            "; ".join(f"{k}= is replaced by {_REPLACED[k]}" for k in replaced)
        )
    if unknown:
        raise TypeError(f"unknown GrowClust keyword(s): {sorted(unknown)}")
    given = {k: v for k, v in options.items() if v is not None}
    if not three_d and set(given) & set(_THREE_D_ONLY):
        raise ValueError(
            f"{sorted(set(given) & set(_THREE_D_ONLY))} apply only to GrowClust3D "
            "(give a projection or grids)"
        )
    if grids and set(given) & set(_TABLE_ONLY):
        raise ValueError(
            f"{sorted(set(given) & set(_TABLE_ONLY))} apply only to the travel-time "
            "tables of a velocity_model, not to grids"
        )
    config = {
        _RUST_NAMES.get(k, k): v for k, v in given.items() if k not in _TABLE_ONLY
    }
    config["tdif_fmt"] = 12
    empty = [np.zeros(0)] * 7 + [np.zeros(0, np.int64)] * 4 + [np.zeros(0)] * 2
    if three_d:
        _growclust.relocate_3d(
            *empty, projection=_check_projection(), tables=_check_tables(), **config
        )
    else:
        _growclust.relocate(*empty, tables=_check_tables(), **config)
    return config


@lru_cache(maxsize=1)
def _check_tables() -> TravelTimeTables:
    """Tiny tables for :func:`_config`."""
    model = VelocityModel(depth=np.array([0.0]), vp=np.array([6.0]), vs=np.array([3.5]))
    return travel_time_tables(model, 1.0, 1.0, tt_ddep=5.0, tt_ddel=10.0)


@lru_cache(maxsize=1)
def _check_projection():
    return Projection("tmerc", "WGS84", 0.0, 0.0)


def _check_sizes(
    n_events: int, n_stations: int | None, n_dts: int, config: Mapping
) -> None:
    """
    The engine's size limits (``aseis._aseis.growclust.MAX_*``), checked on
    the input sizes before any preprocessing, since the relocation would
    fail on them after it (``n_stations`` None: not known yet).
    """
    for what, n, limit in (
        ("events", n_events, _growclust.MAX_EVENTS),
        ("stations", n_stations, _growclust.MAX_STATIONS),
        ("differential_times", n_dts, _growclust.MAX_DIFF_TIMES),
    ):
        if n is not None and n > limit:
            raise ValueError(f"{what}: {n} rows exceed the limit of {limit}")
    nboot = config.get("nboot") or 0
    if nboot * n_events > _growclust.MAX_BOOT_VALUES:
        raise ValueError(
            f"n_bootstrap x number of events ({nboot} x {n_events}) exceeds the "
            f"limit of {_growclust.MAX_BOOT_VALUES}"
        )


#: The int64 nanoseconds of NaT.
_NAT = np.iinfo(np.int64).min


def _event_times(values) -> tuple[np.ndarray, np.ndarray]:
    """
    Event times as int64 nanoseconds since 1970 (``_NAT`` where missing or
    outside ``datetime64[ns]``: never an error) and as float seconds since
    1970 for Rust (NaN there). Numbers are seconds since 1970, passed on as
    given; anything else is read by :mod:`aseis.core.times` (datetime64 of
    any unit, Timestamps, ``UTCDateTime``, ISO strings).
    """
    col = pd.Series(values).reset_index(drop=True)
    ns, _ = checked_ns(col)
    ok = ns != _NAT
    if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
        seconds = np.where(ok, col.to_numpy(np.float64), np.nan)
    else:
        seconds = np.asarray(epoch_seconds(ns.view("datetime64[ns]")), np.float64)
    return ns, seconds


def _station_keys(network, station) -> tuple[np.ndarray, pd.Index]:
    """``"NET.STA"`` of each row as a code into the returned distinct keys
    (strings are built only for the distinct pairs)."""
    net_c, net_u = pd.factorize(network, use_na_sentinel=False)
    sta_c, sta_u = pd.factorize(station, use_na_sentinel=False)
    codes, pairs = pd.factorize(net_c.astype(np.int64) * len(sta_u) + sta_c)
    pairs = np.asarray(pairs)  # (an array already: factorize of an array)
    names = pd.Index(net_u).astype(str)[pairs // len(sta_u)]
    names = names + "." + pd.Index(sta_u).astype(str)[pairs % len(sta_u)]
    return codes, pd.Index(names)


#: Columns of the station rows given to Rust.
_STATION_COLUMNS = ("network", "station", "latitude", "longitude", "elevation")


def _check_cc(dts: pd.DataFrame) -> None:
    """
    A non-empty table without ``cc`` is refused: before the migration onto
    the shared core GrowClust read ``weight`` as the correlation, so such
    a table would silently lose its correlations.
    """
    if "cc" not in dts.columns and len(dts):
        raise ValueError(
            "differential times have no cc column, the cross-correlation "
            "coefficient GrowClust reads as rxcor (weight is not read; it was "
            "the correlation before aseis moved to cc): rename weight to cc if "
            "it holds correlations, or add cc=NaN for differential times "
            "without one (rxcor 1.0)"
        )


def _kind_missing(dts: pd.DataFrame) -> np.ndarray:
    """Rows of ``dts`` (as given) without a ``kind`` (no column, a missing
    value or ""), whose kind :func:`check_differential_times` infers."""
    if "kind" not in dts.columns:
        return np.ones(len(dts), dtype=bool)
    kind = dts["kind"]
    return kind.isna().to_numpy() | (kind.to_numpy(dtype=object) == "")


def _rxcor(
    cc: np.ndarray, kind: np.ndarray, inferred: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    GrowClust's rxcor of each differential time and the failed
    correlations: ``cc`` as given, and 1.0 where NaN for a catalog time
    (``kind`` "ct"), which counts as fully correlated. A cross-correlation
    time (``kind`` "cc") with ``cc`` NaN is a failed correlation: those
    rows are returned to be left out, with a
    :class:`MissingCorrelationWarning` that counts them. ``cc`` outside
    [-1, 1] (infinite included) is a ValueError. Rows without a ``kind``
    (``inferred``) and with ``cc`` NaN read as catalog times; next to
    cross-correlation rows they warn too.
    """
    bad = np.flatnonzero(np.abs(cc) > 1.0)  # infinite included, NaN not
    if len(bad):
        raise ValueError(
            f"cc must lie in [-1, 1], or be NaN where no correlation was "
            f"measured; {len(bad)} differential time(s) are not, e.g. "
            f"{float(cc[bad[0]])} in row {bad[0]}"
        )
    catalog = kind == "ct"
    missing = np.isnan(cc)
    failed = missing & ~catalog
    if failed.any():
        aw.warn(
            MissingCorrelationWarning,
            f"{int(failed.sum())} cross-correlation differential time(s) (kind "
            "'cc') have no correlation (cc NaN: failed) and are left out",
        )
    guessed = int((catalog & missing & inferred).sum())
    if guessed and (~catalog).any():
        aw.warn(
            MissingCorrelationWarning,
            f"{guessed} of {len(cc)} differential time(s) have no kind and no "
            "correlation (cc NaN) and are read as catalog times (rxcor 1.0), "
            "while others are cross-correlation times; give kind 'cc' to leave "
            "out failed correlations",
        )
    return np.where(missing, 1.0, cc), failed


def _inputs(
    events: pd.DataFrame,
    stations: StationsLike,
    dts: pd.DataFrame,
    tdifmax: float,
):
    """
    Arrays for :func:`relocate_arrays` from the three tables. Column-wise
    numpy and pandas work, with strings built only for distinct values:
    memory proportional to the number of differential times, nothing of
    size events x stations.
    """
    require_columns(events, ("event_id", "time", "latitude", "longitude"), "events")
    require_columns(dts, _DT_REQUIRED, "differential times")
    if "weight" not in dts.columns:
        dts = dts.assign(weight=np.nan)  # (the shared checks need it)
    _check_cc(dts)
    inferred = _kind_missing(dts)
    dts = check_differential_times(dts)
    rxcor, failed = _rxcor(
        dts["cc"].to_numpy(np.float64), dts["kind"].to_numpy(dtype=object), inferred
    )
    # The station-level coordinates: each station's first channel
    # (aseis.core.select.join_stations' rule for rows without a channel).
    first = first_channels(channel_table(stations))
    # Ids as the differential times' (check_differential_times) are read.
    ids = id_strings(events["event_id"]).to_numpy(dtype=object)
    if not pd.Index(ids).is_unique:
        raise ValueError("event_id values must be unique")
    ns, t = _event_times(events["time"])
    lat = events["latitude"].to_numpy(np.float64)
    lon = events["longitude"].to_numpy(np.float64)
    depth = (
        events["depth"].to_numpy(np.float64) / 1000.0
        if "depth" in events
        else np.zeros(len(events))
    )
    depth = np.where(np.isnan(depth), 0.0, depth)
    usable = (ns != _NAT) & np.isfinite(lat) & np.isfinite(lon)
    _warn(
        UnusableEventWarning,
        "without a usable origin (time, latitude and longitude) left out",
        ids[~usable],
        "event(s)",
    )
    rows = np.flatnonzero(usable)
    index = pd.Index(ids[rows])
    phase_code, phases = pd.factorize(dts["phase"])
    is_s = (np.asarray(phases) == "S")[phase_code]

    # Stations: the first row of each network and station that the
    # differential times use; rows without finite coordinates count as
    # missing.
    code, keys = _station_keys(dts["network"], dts["station"])
    _, st_keys = _station_keys(first["network"], first["station"])
    coords = first[["latitude", "longitude", "elevation"]].to_numpy(np.float64)
    st_row = st_keys.get_indexer(keys)
    good = st_row >= 0
    good[good] = np.isfinite(coords[st_row[good]]).all(axis=1)
    _warn(
        MissingStationWarning,
        "without coordinates, their differential times left out",
        keys[~good],
        "station(s)",
    )
    # The stations kept, in station-table order.
    st_rows = np.sort(st_row[good])
    st_number = np.full(len(keys), -1, dtype=np.int64)
    st_number[good] = np.searchsorted(st_rows, st_row[good])
    station = st_number[code]

    found = dt_events(dts, index)
    event1, event2, known = found.event_1, found.event_2, found.known
    _warn(
        UnknownEventWarning,
        "not in the catalog or without a usable origin, their differential "
        "times left out",
        found.unknown,
        "event(s)",
    )
    dt = dts["dt"].to_numpy(np.float64)
    large = np.flatnonzero(np.abs(dt) > tdifmax)
    if len(large):
        # Only the rows the message names are formatted; all are counted.
        shown = large[: aw.MAX_LISTED]
        e1 = dts["event_id_1"].to_numpy(dtype=object)[shown]
        e2 = dts["event_id_2"].to_numpy(dtype=object)[shown]
        more = len(large) - len(shown)
        aw.warn(
            DifferentialTimeWarning,
            aw.warning_message(
                f"larger than tdifmax = {tdifmax} s in magnitude left out",
                (
                    f"{a}-{b} ({x:g} s)"
                    for a, b, x in zip(e1, e2, dt[shown], strict=True)
                ),
                noun="differential time(s)",
                count=len(large),
            )
            + (f" and {more} more" if more else ""),
        )
    keep = known & (station >= 0) & ~failed
    keep[large] = False
    stas = first.iloc[st_rows][list(_STATION_COLUMNS)].reset_index(drop=True)
    arrays = dict(
        time=t[rows],
        latitude=lat[rows],
        longitude=lon[rows],
        depth=depth[rows],
        station_latitude=coords[st_rows, 0],
        station_longitude=coords[st_rows, 1],
        station_elevation=coords[st_rows, 2],
        event1=event1[keep],
        event2=event2[keep],
        station=station[keep],
        phase=np.where(is_s[keep], 2, 1).astype(np.int64),
        dt=dt[keep],
        rxcor=rxcor[keep],
    )
    return ids, ns, rows, arrays, stas


def _station_grids(grids: Mapping, stas: pd.DataFrame, arrays: dict, projection):
    """
    The grid list and per-station indices for ``relocate_3d`` from a
    mapping of ``("NET.STA", phase)`` to grids; differential times at
    stations without any grid are dropped with a warning.
    """
    unique, slot = [], {}
    p_idx, s_idx = [], []
    for n, s in zip(stas["network"], stas["station"], strict=True):
        key = f"{n}.{s}"
        for phase, out in (("P", p_idx), ("S", s_idx)):
            grid = grids.get((key, phase))
            if grid is None:
                out.append(-1)
                continue
            if id(grid) not in slot:
                slot[id(grid)] = len(unique)
                unique.append(as_travel_time_grid(grid))
            out.append(slot[id(grid)])
    p_idx = np.asarray(p_idx, dtype=np.int64)
    s_idx = np.asarray(s_idx, dtype=np.int64)
    without = (p_idx < 0) & (s_idx < 0)
    rows = without[arrays["station"]]
    if rows.any():
        _warn(
            MissingStationWarning,
            "without travel-time grids, their differential times left out",
            (
                f"{stas['network'][k]}.{stas['station'][k]}"
                for k in np.unique(arrays["station"][rows])
            ),
            "station(s)",
        )
        for name in ("event1", "event2", "station", "phase", "dt", "rxcor"):
            arrays[name] = arrays[name][~rows]
    if projection is None:
        known = {repr(g.projection) for g in unique if g.projection is not None}
        if len(known) != 1:
            raise ValueError(
                "the grids use different projections"
                if known
                else "give the projection: the grids carry none"
            )
        projection = next(g.projection for g in unique if g.projection is not None)
    for g in unique:
        if g.projection is not None and repr(g.projection) != repr(projection):
            raise ValueError(
                f"grid projection {g.projection!r} differs from the relocation "
                f"projection {projection!r}"
            )
    return unique, p_idx, s_idx, projection


#: Largest radius of curvature of the WGS84 ellipsoid (km, at the poles):
#: great circles on a sphere of this radius are at least as long as the
#: geodesics between the same geodetic coordinates.
_MAX_CURVATURE_RADIUS_KM = 6378.137 / math.sqrt(1.0 - 0.00669437999014)


def _max_station_distance(arrays: dict) -> float:
    """An upper bound (km, within 0.5 %) of the epicentral distance between
    an event and a station that its differential times use: the largest
    chord between unit vectors, as a great circle on the sphere of
    :data:`_MAX_CURVATURE_RADIUS_KM`."""
    if not len(arrays["station"]):
        return 0.0

    def unit(lat, lon):
        lat, lon = np.radians(lat), np.radians(lon)
        return np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)

    st = arrays["station"]
    s = unit(arrays["station_latitude"], arrays["station_longitude"])
    e = unit(arrays["latitude"], arrays["longitude"])
    chord2 = 0.0
    for ev in (arrays["event1"], arrays["event2"]):
        d2 = sum((a[ev] - b[st]) ** 2 for a, b in zip(e, s, strict=True))
        chord2 = max(chord2, float(d2.max()))
    return 2 * _MAX_CURVATURE_RADIUS_KM * math.asin(min(math.sqrt(chord2) / 2, 1.0))


def _mean_elevation_km(arrays: dict) -> float:
    """Mean elevation (km) of the stations that the differential times use,
    0 for none (the rule of the binding's ``datum="stations"``)."""
    used = np.unique(arrays["station"])
    if not len(used):
        return 0.0
    return float(arrays["station_elevation"][used].mean()) / 1000.0


def relocate_tables(
    events: pd.DataFrame,
    stations: StationsLike,
    differential_times: pd.DataFrame,
    velocity_model: VelocityModel | None = None,
    *,
    grids: Mapping | None = None,
    projection=None,
    min_cc: float | None = None,
    max_station_distance_km: float | None = None,
    max_rms: float | None = None,
    min_pair_cc: float | None = None,
    min_cc_keep: float | None = None,
    min_good: int | None = None,
    p_only: bool | None = None,
    n_bootstrap: int | None = None,
    min_ray_parameter: float | None = None,
    distmax: float | None = None,
    distmax2: float | None = None,
    nclustshiftmin: int | None = None,
    hshiftmax: float | None = None,
    vshiftmax: float | None = None,
    rmedmax: float | None = None,
    boxwid: float | None = None,
    nit: int | None = None,
    norm: int | None = None,
    tdifmax: float | None = None,
    seed: int | None = None,
    samp_type: int | None = None,
    vpvs_factor: float | None = None,
    maxlink: int | None = None,
    nbeststa: int | None = None,
    torgdifmax: float | None = None,
    shallow: str | None = None,
    return_results: bool = False,
):
    """
    Relocate events given as tables with GrowClust or GrowClust3D.

    The algorithm is GrowClust (Trugman & Shearer, 2017) with a velocity
    model, or GrowClust3D (Trugman et al., 2023) with a projection or
    travel-time grids, both rewritten in Rust. For a catalog use
    :func:`aseis.growclust.relocate`.

    Parameters
    ----------
    events : pandas.DataFrame
        One row per event: ``event_id`` (unique), ``time``, ``latitude``,
        ``longitude`` (degrees) and optionally ``depth`` (m below sea
        level; missing is 0), the starting locations.
    stations : Inventory or pandas.DataFrame
        An ObsPy Inventory, or a station or channel table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    differential_times : pandas.DataFrame
        One row per event pair, station and phase: ``event_id_1``,
        ``event_id_2``, ``network``, ``station``, ``phase``, ``dt`` (travel
        time 1 minus travel time 2, s), ``cc`` and optionally ``kind``.
    velocity_model : VelocityModel, optional
        Layered model (depths in km below sea level) for the travel-time
        tables; give this or ``grids``.
    grids : Mapping, optional
        ``("NET.STA", "P" or "S")`` to travel-time grids
        (:class:`TravelTimeGrid`); selects GrowClust3D.
    projection : Projection, optional
        The GrowClust3D frame; selects GrowClust3D (with grids it defaults
        to theirs).
    min_cc : float, default 0.6
        Smallest correlation of a "good" observation (``rmin``).
    max_station_distance_km : float, default 80.0
        Largest station distance (km) of a good observation (``delmax``).
    max_rms : float, default 0.2
        Largest RMS residual (s) of a cluster merge (``rmsmax``).
    min_pair_cc : float, default 0.0
        Smallest mean correlation of an event pair to keep the pair.
    min_cc_keep : float, default 0.0
        Smallest correlation of an observation to keep it at all (``rmincut``).
    min_good : int, default 0
        Smallest number of good observations to keep an event pair.
    p_only : bool, default False
        Keep only P differential times (``iponly``).
    n_bootstrap : int, default 0
        Number of bootstrap resamples for uncertainties (0: none; ``nboot``).
    min_ray_parameter : float, default 0.0
        Smallest P ray parameter (s/km) of a velocity model's tables.
    distmax : float, default 8.0
        Largest distance (km) between two cluster centroids to try a merge.
    distmax2 : float, default 6.0
        Largest distance (km) between the relocated centroids of a merge.
    nclustshiftmin : int, default 1
        Smallest cluster size (events) to which the shift limits apply.
    hshiftmax : float, default 2.0
        Largest horizontal shift (km) of a cluster centroid in a merge.
    vshiftmax : float, default 2.0
        Largest vertical shift (km) of a cluster centroid in a merge.
    rmedmax : float, default 0.1
        Largest median absolute residual (s) of a merge.
    boxwid : float, default 3.0
        Initial width (km) of the shrinking search box.
    nit : int, default 15
        Number of shrinking-box iterations.
    norm : int, default 1
        Misfit norm: 1 = L1, 2 = L2, 3 = robust L2 (``irelonorm``).
    tdifmax : float, default 30.0
        Largest absolute differential time (s); larger ones are left out.
    seed : int, default 0
        Seed of the bootstrap's random streams (``iseed``).
    samp_type : int, default 2
        Resampling: 1 = within each event pair, 2 = all differential times.
    vpvs_factor : float, default 1.732
        Vp/Vs of the S ray-parameter cut, or of a station's missing grid.
    maxlink : int, default 12
        GrowClust3D: largest number of event pairs linking two clusters.
    nbeststa : int, default 24
        GrowClust3D: number of best correlations averaged into a similarity.
    torgdifmax : float, default 10.0
        GrowClust3D: largest origin-time correction (s) of a merge.
    shallow : str, default "flat"
        GrowClust3D: travel times above the grid top (see Notes).
    return_results : bool, default False
        Also return the engine's result dictionary.

    Returns
    -------
    pandas.DataFrame or tuple of (pandas.DataFrame, dict)
        One row per input event, in input order, with the columns of
        :data:`RESULT_COLUMNS`: ``event_id`` (text), ``time``
        (datetime64[ns]; the input time shifted by the relocation's time
        offset where relocated, NaT where unusable), ``latitude``,
        ``longitude``, ``depth`` (m below sea level),
        ``horizontal_uncertainty`` and ``depth_uncertainty`` (m, bootstrap
        MAD), ``time_uncertainty`` (s; NaN unless ``n_bootstrap`` is at
        least 3, or 2 for GrowClust3D), ``standard_error`` (RMS residual,
        s), ``relocated`` (part of a cluster of two or more; other rows keep
        the input location), ``cluster`` (-1 for an event left out),
        ``cluster_size``, ``n_pairs``, ``n_dt_p`` and ``n_dt_s`` (the
        event's P and S differential times in its cluster's residuals: its
        data with a correlation of at least ``min_cc`` at stations within
        ``max_station_distance_km``), ``rms_p`` and ``rms_s``. With
        ``return_results``, the tuple ``(table, results)``: the binding's
        dict (see :func:`relocate_arrays`; depths in km) with
        ``catalog_index`` (the ``events`` row of each result row) and
        ``timings`` (seconds spent collecting the inputs, ``collect``,
        building tables, ``tables``, and in Rust, ``rust``).

    Raises
    ------
    TypeError
        For ``events`` that is not a DataFrame.
    ValueError
        For invalid parameters (before any work), both or neither of
        ``velocity_model`` and ``grids``, GrowClust3D-only options without
        a projection or grids, ``min_ray_parameter`` with grids, sizes over
        the engine's limits, non-unique event ids, ``cc`` outside [-1, 1],
        or a non-empty table without ``cc``.

    Warns
    -----
    UnusableEventWarning
        Events without a time, latitude or longitude (or a time outside
        ``datetime64[ns]``) are left out.
    UnknownEventWarning
        Differential times naming events that are not relocated are left
        out.
    MissingStationWarning
        Differential times at stations without coordinates (or grids) are
        left out.
    MissingCorrelationWarning
        Cross-correlation times without a correlation are left out.
    DifferentialTimeWarning
        Differential times larger than ``tdifmax`` in magnitude are left
        out.
    TravelTimeWarning
        Events outside the velocity model or grids.
    TimeOutOfRangeWarning
        A relocated time outside ``datetime64[ns]``: the event is reported
        as not relocated.

    Notes
    -----
    Options given as None take the value in :data:`DEFAULTS`. ``maxlink``,
    ``nbeststa``, ``torgdifmax`` and ``shallow`` apply only to GrowClust3D;
    ``shallow`` is ``"flat"``, ``"reflect"``, ``"linear"`` or ``"throw"``.
    ``min_ray_parameter`` applies only to the tables of a velocity model;
    a negative value uses the original's fixed 0.133 (P) and 0.238 (S)
    s/km. ``vpvs_factor`` with a velocity model scales the S ray-parameter
    cut (``min_ray_parameter`` x factor; None: the model's mean Vp/Vs), and
    with grids converts a station's only grid to its missing phase (None:
    1.732).

    Event times may be datetime64, ``UTCDateTime``, ISO strings or seconds
    since 1970. Event ids are read as text
    (:func:`aseis.core._keys.id_strings`, so ObsPy and pydantic resource
    ids give their id), as in the differential times.

    Stations: the first channel (row) of a network and station is used.
    With a velocity model and no projection, GrowClust puts every station
    at its datum, the mean elevation of the stations that the differential
    times use (``results["datum_km"]``), as the original does with station
    elevations (station list format 2); with a projection the stations are
    at sea level. Event depths stay below sea level either way.

    The velocity model's top layer is extended up to the datum if it
    starts below it, and the part above the datum is cut off (see
    :func:`model_nodes`). A model in the original's own convention (depths
    below the mean station elevation h, km) is this model with h
    subtracted from every depth.

    Differential times: ``cc`` is the cross-correlation coefficient that
    GrowClust reads as rxcor (``min_cc``, ``min_pair_cc`` and
    ``min_cc_keep`` select on it), in [-1, 1] or NaN where none was
    measured. ``kind`` is "ct" (catalog time) or "cc" (cross-correlation
    time); where missing, :func:`aseis.core.relative.check_differential_times`
    infers "cc" where ``cc`` is finite, else "ct". A catalog time without a
    ``cc`` counts as fully correlated (rxcor 1.0); a cross-correlation time
    with ``cc`` NaN is a failed correlation and is left out. A ``weight``
    column is not read and may be absent. Before the migration onto the
    shared core ``weight`` was the correlation, so a table without ``cc``
    is refused: rename ``weight`` to ``cc`` if it holds correlations, or
    add ``cc`` NaN.

    Grids are in the projected frame of ``projection``, depths in km below
    sea level; a station with only one phase uses it scaled by
    ``vpvs_factor`` for the other.
    """
    options = {k: v for k, v in locals().items() if k in DEFAULTS}
    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "events must be a pandas DataFrame (see events_table); for a "
            "catalog use aseis.growclust.relocate"
        )
    if (velocity_model is None) == (grids is None):
        raise ValueError("give either a velocity_model or grids")
    three_d = grids is not None or projection is not None
    config = _config(options, three_d, grids is not None)
    _check_sizes(
        len(events),
        len(stations) if isinstance(stations, pd.DataFrame) else None,
        len(differential_times),
        config,
    )
    tic = _time.perf_counter()
    ids, ns, rows, arrays, stas = _inputs(
        events,
        stations,
        differential_times,
        DEFAULTS["tdifmax"] if tdifmax is None else tdifmax,
    )
    timings = {"collect": _time.perf_counter() - tic}
    tic = _time.perf_counter()
    if grids is not None:
        unique, p_idx, s_idx, projection = _station_grids(
            grids, stas, arrays, projection
        )
        timings["tables"] = _time.perf_counter() - tic
        tic = _time.perf_counter()
        results = relocate_arrays(
            **arrays,
            grids=unique,
            p_grid=p_idx,
            s_grid=s_idx,
            projection=projection,
            **config,
        )
    else:
        assert velocity_model is not None  # (checked: one of the two is given)
        max_depth = float(arrays["depth"].max()) if len(rows) else 10.0
        table_kw = {} if vpvs_factor is None else {"vpvs_factor": vpvs_factor}
        # GrowClust's datum (its stations and model top) is the mean
        # elevation of the stations used, as its station format 2; given
        # explicitly so that the tables and the relocation share it.
        # GrowClust3D has none (its depths are below sea level).
        datum = 0.0 if projection is not None else _mean_elevation_km(arrays)
        tables = travel_time_tables(
            velocity_model,
            max_depth,
            _max_station_distance(arrays),
            datum_km=datum,
            min_ray_parameter=min_ray_parameter,
            **table_kw,
        )
        if projection is None:
            config["datum"] = datum
        timings["tables"] = _time.perf_counter() - tic
        tic = _time.perf_counter()
        results = relocate_arrays(
            **arrays, tables=tables, projection=projection, **config
        )
    timings["rust"] = _time.perf_counter() - tic
    if results["warnings"]:
        aw.warn(TravelTimeWarning, "GrowClust: " + "; ".join(results["warnings"]))
    results["catalog_index"] = rows.astype(np.int64)
    results["timings"] = timings
    table = _result_table(ids, ns, events, rows, results)
    return (table, results) if return_results else table


def _shifted(ns: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    """
    ``ns`` (int64 nanoseconds, not NaT) shifted by ``seconds`` (rounded to
    the nanosecond), ``_NAT`` where the result is not a ``datetime64[ns]``
    time (or the shift not finite).
    """
    out = np.full(len(ns), _NAT, dtype=np.int64)
    ok = np.abs(seconds) < 1e9  # (NaN not)
    shift = np.zeros(len(ns), dtype=np.int64)
    shift[ok] = np.round(seconds[ok] * 1e9).astype(np.int64)
    up = ok & (shift >= 0)
    down = ok & (shift < 0)
    ok[up] = ns[up] <= np.iinfo(np.int64).max - shift[up]
    ok[down] = ns[down] > _NAT - shift[down]
    out[ok] = ns[ok] + shift[ok]
    return out


def _result_table(ids, ns, events: pd.DataFrame, rows, results: dict) -> pd.DataFrame:
    """
    The result table of :func:`relocate_tables`. Times are exact to the
    ns: an event's input time (``ns``), shifted by its relocation's time
    offset where relocated.
    """
    n = len(ids)
    ev = results["events"]
    out = {
        "event_id": pd.array(ids, dtype="str"),
        "time": ns.copy(),
        "latitude": events["latitude"].to_numpy(np.float64).copy(),
        "longitude": events["longitude"].to_numpy(np.float64).copy(),
        "depth": (
            events["depth"].to_numpy(np.float64).copy()
            if "depth" in events
            else np.zeros(n)
        ),
    }
    nan = np.full(n, np.nan)
    for name in ("horizontal_uncertainty", "depth_uncertainty", "time_uncertainty"):
        out[name] = nan.copy()
    out["standard_error"] = nan.copy()
    out["relocated"] = np.zeros(n, dtype=bool)
    for name in ("cluster_size", "n_pairs", "n_dt_p", "n_dt_s"):
        out[name] = np.zeros(n, dtype=np.int64)
    out["cluster"] = np.full(n, -1, dtype=np.int64)  # left out: HypoDD's -1
    out["rms_p"] = nan.copy()
    out["rms_s"] = nan.copy()
    moved = ev["cluster_size"] > 1
    times = _shifted(ns[rows], ev["time_offset"])
    lost = moved & (times == _NAT)
    _warn(
        TimeOutOfRangeWarning,
        "with a relocated time outside datetime64[ns] (1677-09-21 to "
        "2262-04-11) reported as not relocated, with time NaT",
        ids[rows[lost]],
        "event(s)",
    )
    out["time"][rows[lost]] = _NAT
    moved &= ~lost
    r = rows[moved]
    out["relocated"][r] = True
    out["time"][r] = times[moved]
    out["latitude"][r] = ev["latitude"][moved]
    out["longitude"][r] = ev["longitude"][moved]
    out["depth"][r] = ev["depth"][moved] * 1000.0
    out["horizontal_uncertainty"][r] = ev["mad_h"][moved] * 1000.0
    out["depth_uncertainty"][r] = ev["mad_z"][moved] * 1000.0
    out["time_uncertainty"][r] = ev["mad_t"][moved]
    out["standard_error"][r] = ev["rms"][moved]
    for name in ("cluster", "cluster_size", "n_pairs", "n_dt_p", "n_dt_s"):
        out[name][rows] = ev[name]
    for name in ("rms_p", "rms_s"):
        out[name][rows] = ev[name]
    out["time"] = out["time"].view("datetime64[ns]")
    return pd.DataFrame(out, columns=list(RESULT_COLUMNS))
