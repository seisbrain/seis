"""Relative relocation of earthquake clusters with the GrowClust rewrite."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pandas as pd

import seis.io as sio
from seis._patch import Patch
from seis._seis import growclust as _growclust
from seis.core import _warn
from seis.core import grid as G
from seis.core import tables as T
from seis.core._checks import require_columns
from seis.core._keys import id_strings
from seis.core._params import Defaults, reject_unknown
from seis.core._relative import (
    METRES_PER_DEGREE,
    check_differential_times,
    check_sign,
    dt_events,
    events_table,
    growclust_rxcor,
    travel_time_differences,
)
from seis.core.proj import Projection, as_projection
from seis.core.select import PHASE_CODES
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    first_channels,
    receiver_elevation,
)
from seis.core.times import _checked_ns, epoch_seconds
from seis.core.velocity import (
    _checked_1d,
    check_layered_model,
    is_layered,
    layer_nodes,
    layered_model,
)
from seis.locate._relocated import carried_arrivals, read_arrivals
from seis.locate.growclust._catalog import PROGRAM, n_events, notes, origin_rows
from seis.warnings import (
    DifferentialTimeSkippedWarning,
    GridSourceWarning,
    LocationFailedWarning,
    MissingCorrelationWarning,
    MissingStationWarning,
    OutsideModelWarning,
    TimeOutOfRangeWarning,
)

#: The compiled original's table sizes; the default grids use the same
#: spacing as the reference wrapper so that results are comparable.
_MAX_DEPTH_NODES = 201
_MAX_DISTANCE_NODES = 501

#: Keyword names that differ from the binding's (Rust) parameter names.
_RUST_NAMES = {
    "min_cc": "rmin",
    "max_pair_station_distance": "delmax",
    "max_rms": "rmsmax",
    "min_pair_cc": "rpsavgmin",
    "min_cc_keep": "rmincut",
    "min_good": "ngoodmin",
    "n_bootstrap": "nboot",
}

#: The keywords of `relocate_tables()` (and `seis.locate.growclust.relocate()`)
#: and, in the comment, the GrowClust (``grow_params``) or GrowClust3D
#: parameter of each.
_KEYWORDS = (
    "min_cc",  # rmin: correlation used for event-pair similarity
    "max_pair_station_distance",  # delmax
    "max_rms",  # rmsmax (s): maximum RMS residual of a merge
    "min_pair_cc",  # rpsavgmin
    "min_cc_keep",  # rmincut
    "min_good",  # ngoodmin
    "p_only",  # iponly
    "n_bootstrap",  # nboot
    "min_ray_parameter",  # rayparam_min (s/m)
    "distmax",
    "distmax2",
    "nclustshiftmin",
    "hshiftmax",
    "vshiftmax",
    "rmedmax",
    "boxwid",
    "n_iterations",  # nit
    "norm",  # irelonorm: 1 = L1, 2 = L2, 3 = robust L2
    "tdifmax",
    "seed",  # iseed
    "samp_type",  # 1 = resample each pair, 2 = resample all at once
    "vp_vs_ratio",  # vpvs_factor: S ray-parameter cut, a station's missing grid
    "maxlink",  # GrowClust3D only
    "nbeststa",  # GrowClust3D only
    "torgdifmax",  # GrowClust3D only
    "shallow",  # GrowClust3D shallowmode
)

#: The 1D travel-time grid (m) and GrowClust's control file names of it:
#: depths below the datum ``min_depth`` to ``max_depth`` every
#: ``depth_spacing`` (also the interpolation step of the velocity model),
#: distances ``min_distance`` to ``max_distance`` every
#: ``distance_spacing``. None: `table_grid()`'s.
_GRID_NAMES = {
    "min_depth": "tt_dep0",
    "max_depth": "tt_dep1",
    "depth_spacing": "tt_ddep",
    "min_distance": "tt_del0",
    "max_distance": "tt_del1",
    "distance_spacing": "tt_ddel",
}
_GRID_KEYWORDS = tuple(_GRID_NAMES)

#: Keywords of the Python layer alone (not parameters of the binding).
_PYTHON_KEYWORDS = ("legacy_growclust",)

DEFAULTS = Defaults(
    {k: _growclust.DEFAULTS[_RUST_NAMES.get(k, k)] for k in _KEYWORDS}
    | dict.fromkeys(_GRID_KEYWORDS)
    | {"legacy_growclust": False}
)
"""
Defaults of the options of `relocate_tables()` and `relocate()`.

The values come from the Rust crate. The mapping is read-only;
``dict(DEFAULTS)`` is an editable copy. None given as a keyword means the
default. ``vp_vs_ratio`` is a Vp/Vs ratio used in two places. With a
velocity model it scales the S ray-parameter cut of the travel-time tables
(``min_ray_parameter`` x factor for S, GrowClust's ``rayparam_min`` rule),
and None means the model's mean Vp/Vs, not the value here; it has no other
effect there, since the model's Vs is always given. With grids it converts
a station's only grid to its missing phase (S = P x factor, P = S /
factor), and None means the value here. ``legacy_growclust`` is the one
default of the Python layer (GrowClust3D's reading of grid projections).
The grid keywords ``min_depth`` ... ``distance_spacing`` default to None: the grid of
`table_grid()` for the events and stations of the call.
"""

LIMITS = MappingProxyType(dict(_growclust.LIMITS))
"""
Largest inputs of a call (more are a ValueError, checked before any
preprocessing): rows of events, stations and differential times, and
bootstrap values (``n_bootstrap`` x number of events).
"""

#: Original parameter names and the keyword that replaces each.
_REPLACED = {
    "irelonorm": "use norm",
    "iseed": "use seed",
    "shallowmode": "use shallow",
    "iponly": "use p_only",
    "rayparam_min": "use min_ray_parameter",
    "vpvs_factor": "use vp_vs_ratio",
    "nit": "use n_iterations",
    **{old: f"use {new}" for new, old in (_RUST_NAMES | _GRID_NAMES).items()},
}
#: The keywords of `relocate_arrays()` that are options of the relocation:
#: those of `relocate_tables()` but the travel-time tables' own, and the
#: datum of the tables.
_ARRAY_KEYWORDS = (*(k for k in _KEYWORDS if k != "min_ray_parameter"), "datum")
#: What a table setting, the binding's model arrays or a name of the
#: original given to `relocate_arrays()` is replaced by.
_TABLE_SETTING = (
    "a setting of the travel-time tables, given when they are built: "
    "travel_time_tables(model, ..., {0}=...) or TravelTimeTables(depth, vp, vs, "
    "{0}=...)"
)
_ARRAY_REPLACED = {
    **_REPLACED,
    **{
        k: _TABLE_SETTING.format(k)
        for k in ("min_ray_parameter", "vzmodel_type", *_GRID_KEYWORDS)
    },
    **{
        k: "build tables=travel_time_tables(model, ...) or TravelTimeTables(depth, "
        "vp, vs, ...) from the model"
        for k in ("model_depth", "model_vp", "model_vs")
    },
    "nbranch_min": (
        "it selects the clusters of the original's cluster file only; keep the "
        "result's clusters of size >= nbranch_min instead"
    ),
    "tdif_fmt": "dt is travel time 1 minus travel time 2 (the original's tdif_fmt 12)",
    "weight": (
        "GrowClust reads cc, the cross-correlation coefficient of each differential "
        "time; the weight column of the differential-time table is HypoDD's"
    ),
}
#: The binding's names of the results' ``settings``, as `relocate_arrays()`
#: returns them (the keywords' names).
_SETTING_NAMES = {rust: flat for flat, rust in _RUST_NAMES.items()}


def _rust(params: Mapping) -> dict:
    """The binding's (Rust) names of `relocate_arrays()` keywords."""
    return {_RUST_NAMES.get(k, k): v for k, v in params.items()}


#: Keywords that only GrowClust3D uses, and the keywords that only the
#: travel-time tables of a 1D velocity model use.
_THREE_D_ONLY = ("maxlink", "nbeststa", "torgdifmax", "shallow")
_TABLE_ONLY = ("min_ray_parameter", *_GRID_KEYWORDS)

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
    "reason",
)
"""Columns of the result table of `relocate_tables()`, in order.

The names follow the obsplus events schema where one exists.
"""

TravelTimeTables = _growclust.TravelTimeTables
"""
P and S travel-time tables of a layered model (GrowClust's VZFILLIN and DEPTABLE).

Build them with `travel_time_tables()`. The class is the Rust
binding's: ``TravelTimeTables(depth, vp, vs, **params)`` takes the model's
points (``depth`` in m below the model top, or radius with
``vzmodel_type=2``; ``vp`` and ``vs`` in m/s, a Vs of 0 meaning
``vp / vp_vs_ratio``) and the grid and ray-parameter cut as keywords
(``min_depth``, ``max_depth``, ``depth_spacing``, ``min_distance``, ``max_distance``,
``distance_spacing`` in m, ``min_ray_parameter`` in s/m, ``vp_vs_ratio``,
``vzmodel_type``); other keywords are accepted and ignored. Its
``depth`` and ``distance`` arrays (m) are the table axes, ``p`` and
``s`` the travel times (s), ``fine_model`` the interpolated model and
``grid`` the six grid keywords it was built with.
"""

#: GrowClust's kind of each NonLinLoc travel-time grid type: a ``TIME``
#: grid is a volume in the projected frame, a ``TIME2D`` grid is indexed by
#: the distance from its station.
_GRID_KINDS = {"TIME": "volume", "TIME2D": "distance"}

#: Largest distance (m) between a grid's source and its station's
#: coordinates before `GridSourceWarning`.
_SOURCE_TOLERANCE = 1.0


def _time_grid(grid) -> Patch:
    """``grid``, checked to be a ``TIME`` or ``TIME2D`` grid."""
    grid_type = G.check_grid(grid).attrs["grid_type"]
    if grid_type not in _GRID_KINDS:
        raise ValueError(
            f"not a travel-time grid ({grid_type}): GrowClust takes TIME and "
            "TIME2D grids"
        )
    return grid


def _grid_spec(grid: Patch) -> tuple:
    """``(values, kind, origin, spacing, scale)`` of a checked time grid for
    the binding: the values themselves (a 2D grid as a view with a leading
    axis of one node, GrowClust's distance layout)."""
    values, origin, spacing = G._nll_arrays(grid)
    kind = _GRID_KINDS[grid.attrs["grid_type"]]
    return (values, kind, tuple(origin), tuple(spacing), 1.0)


def _frame(projection) -> Projection | None:
    """A `~~seis.core.proj.Projection` of ``projection`` (one or its
    text), refusing NonLinLoc's ``NONE``, whose x and y are degrees."""
    projection = as_projection(projection)
    if projection is not None and projection.kind == "identity":
        raise ValueError(
            "projection: NONE (x longitude, y latitude in degrees) is not a frame in m"
        )
    return projection


def _growclust3d(projection: Projection) -> Projection:
    """
    GrowClust3D's reading of a projection (``legacy_growclust``): a
    NonLinLoc ellipsoid becomes the PROJ ellipsoid of its ``check_proj``
    name map (``International`` becomes ``new_intl``) and NonLinLoc's
    spherical ``AZIMUTHAL_EQUIDIST`` PROJ's geodesic ``aeqd``. ``SIMPLE`` and
    ``SDC`` have no GrowClust3D equivalent.
    """
    if projection.ellipsoid_table == "proj":
        return projection
    try:
        return projection.with_proj_ellipsoid()
    except ValueError as e:
        raise ValueError(
            f"legacy_growclust: GrowClust3D cannot read a {projection.kind} "
            f"projection ({e})"
        ) from None


def _same_frame(frame: Projection, projection: Projection) -> bool:
    """Whether a grid's projection is the relocation frame, as read or as
    GrowClust3D reads it (``legacy_growclust``)."""
    if frame == projection:
        return True
    try:
        return _growclust3d(frame) == projection
    except ValueError:
        return False


def model_nodes(
    velocity_model: pd.DataFrame, max_source_depth: float, datum: float = 0.0
):
    """
    Depth, Vp and Vs points of a layered model as GrowClust reads them.

    Interfaces are repeated depths, and the points extend below
    ``max_source_depth`` (m below sea level) as the reference wrapper does.
    The model's depths are m below sea level and its velocities m/s, as
    everywhere in seis. GrowClust measures its model's depths from the
    datum, the top of its model, where its stations are: ``datum`` (m
    above sea level, e.g. the mean station elevation). The returned
    depths are therefore m below the datum (model depth + ``datum``),
    starting at 0. A model whose top is below the datum has its top layer
    extended up to it; the part of a model above the datum is cut off.
    """
    given = check_layered_model(velocity_model)
    tops, vp, vs = (given[n].values for n in ("depth", "vp", "vs"))
    bottom = max(max_source_depth * 2 + 20000.0, float(tops[-1]) + 10000.0)
    top = -float(datum)
    # The layer at the datum and those below it, the first from the datum.
    first = max(int(np.searchsorted(tops, top, side="right")) - 1, 0)
    model = layered_model(np.r_[top, tops[first + 1 :]], vp[first:], vs[first:])
    # (new arrays: the layers as piecewise-linear profiles)
    depth, vp = layer_nodes(model, bottom, "P")
    _, vs = layer_nodes(model, bottom, "S")
    return depth - top, vp, vs


def table_grid(
    max_source_depth: float, max_station_distance: float
) -> dict[str, float]:
    """
    Travel-time table grid parameters with the reference wrapper's spacing.

    Parameters
    ----------
    max_source_depth : float
        Deepest source (m); the tables reach 1.5 times this plus 10000 m,
        up to the next whole km.
    max_station_distance : float
        Farthest station (m); the tables reach this plus 20000 m, up to the
        next whole km.

    Returns
    -------
    dict of str to float
        ``min_depth``, ``max_depth``, ``depth_spacing``, ``min_distance``,
        ``max_distance`` and ``distance_spacing`` (m, whole multiples of 100 m), the
        keywords of `TravelTimeTables`.
    """
    # The reference wrapper's grid, computed in whole km and steps of
    # 0.1 km as its control file has them: in whole multiples of 100 m,
    # these become the same km in the binding.
    dep1 = math.ceil(max_source_depth / 1000.0 * 1.5 + 10.0)
    del1 = math.ceil(max_station_distance / 1000.0 + 20.0)
    return {
        "min_depth": 0.0,
        "max_depth": 1000.0 * dep1,
        "depth_spacing": 100.0 * max(5, math.ceil(dep1 / (_MAX_DEPTH_NODES - 1) * 10)),
        "min_distance": 0.0,
        "max_distance": 1000.0 * del1,
        "distance_spacing": 100.0
        * max(10, math.ceil(del1 / (_MAX_DISTANCE_NODES - 1) * 10)),
    }


def travel_time_tables(
    velocity_model: pd.DataFrame | str | os.PathLike,
    max_source_depth: float,
    max_station_distance: float,
    *,
    datum: float = 0.0,
    min_ray_parameter: float | None = None,
    **params,
) -> TravelTimeTables:
    """
    Compute the P and S travel-time tables of a layered model.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, str or PathLike
        1D model (`seis.core.velocity.layered_model()`), depths in m
        below sea level, or the path of a 1D model file
        (`seis.io.as_velocity_model()`).
    max_source_depth : float
        Deepest source (m below sea level); see `table_grid()`.
    max_station_distance : float
        Farthest station (m); see `table_grid()`.
    datum : float, default 0.0
        Datum (m above sea level) where the stations are; see `model_nodes()`.
    min_ray_parameter : float, optional
        Smallest P ray parameter (s/m), GrowClust's ``rayparam_min``.
    **params
        Keywords of `TravelTimeTables`, which override these: the grid
        (``min_depth``, ``max_depth``, ``depth_spacing``, ``min_distance``,
        ``max_distance``, ``distance_spacing``, m; `table_grid()`'s by default),
        ``vp_vs_ratio`` and others.

    Returns
    -------
    TravelTimeTables
        Tables whose depths are m below ``datum``, the ``datum`` to give
        the relocation with them; ``grid`` gives their grid keywords.

    Notes
    -----
    The S ray-parameter cut is ``min_ray_parameter`` x ``vp_vs_ratio``,
    which defaults here to the model's mean Vp/Vs.
    """
    velocity_model = sio.as_velocity_model(velocity_model, program="GrowClust")
    model = check_layered_model(velocity_model)
    depth, vp, vs = model_nodes(model, max_source_depth, datum)
    kwargs = {
        **table_grid(max_source_depth, max_station_distance),
        "vp_vs_ratio": float((model["vp"].values / model["vs"].values).mean()),
        "min_ray_parameter": min_ray_parameter,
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
    event_1,
    event_2,
    station,
    phase,
    dt,
    cc,
    *,
    tables: TravelTimeTables | None = None,
    grids=None,
    p_grid=None,
    s_grid=None,
    projection=None,
    min_cc: float | None = None,
    max_pair_station_distance: float | None = None,
    max_rms: float | None = None,
    min_pair_cc: float | None = None,
    min_cc_keep: float | None = None,
    min_good: int | None = None,
    p_only: bool | None = None,
    n_bootstrap: int | None = None,
    distmax: float | None = None,
    distmax2: float | None = None,
    nclustshiftmin: int | None = None,
    hshiftmax: float | None = None,
    vshiftmax: float | None = None,
    rmedmax: float | None = None,
    boxwid: float | None = None,
    n_iterations: int | None = None,
    norm: int | None = None,
    tdifmax: float | None = None,
    seed: int | None = None,
    samp_type: int | None = None,
    vp_vs_ratio: float | None = None,
    maxlink: int | None = None,
    nbeststa: int | None = None,
    torgdifmax: float | None = None,
    shallow: str | None = None,
    datum: float | str | None = None,
    _debug_input_addresses: bool = False,
    **extra,
) -> dict:
    """
    Relocate events given as arrays.

    Parameters
    ----------
    time : array_like of float
        Origin time of each event (s from any common reference, such as
        1970-01-01 UTC).
    latitude : array_like of float
        Latitude of each event (degrees).
    longitude : array_like of float
        Longitude of each event (degrees).
    depth : array_like of float
        Depth of each event (m below sea level).
    station_latitude : array_like of float
        Latitude of each station (degrees).
    station_longitude : array_like of float
        Longitude of each station (degrees).
    station_elevation : array_like of float
        Elevation of each station (m).
    event_1 : array_like of int
        0-based index of each differential time's first event.
    event_2 : array_like of int
        0-based index of each differential time's second event.
    station : array_like of int
        0-based station index of each differential time.
    phase : array_like of int
        Phase of each differential time: 0 = P, 1 = S
        (`seis.core.select.PHASE_CODES`; GrowClust's files number them 1
        and 2).
    dt : array_like of float
        Differential time, travel time 1 minus travel time 2 (s).
    cc : array_like of float
        Cross-correlation coefficient of each differential time
        (GrowClust's rxcor), finite.
    tables : TravelTimeTables, optional
        Travel-time tables of a layered model (`travel_time_tables()`).
    grids : seis.Spool or list of seis.Patch, optional
        ``TIME`` or ``TIME2D`` travel-time grids (`seis.core.grid`),
        in the frame of ``projection``; selects GrowClust3D and needs a
        ``projection``. Their values are read in place.
    p_grid : array_like of int, optional
        Index in ``grids`` of each station's P grid, -1 for none.
    s_grid : array_like of int, optional
        Index in ``grids`` of each station's S grid, -1 for none.
    projection : Projection or str, optional
        The GrowClust3D frame (`seis.core.proj.Projection` or its
        text); selects GrowClust3D.
    min_cc, max_pair_station_distance, max_rms, min_pair_cc : optional
        As in `relocate()`.
    min_cc_keep, min_good, p_only, n_bootstrap, tdifmax : optional
        As in `relocate()`.
    distmax, distmax2, nclustshiftmin, hshiftmax, vshiftmax : optional
        As in `relocate()`.
    rmedmax, boxwid, n_iterations, norm, seed, samp_type, vp_vs_ratio : optional
        As in `relocate()`.
    maxlink, nbeststa, torgdifmax, shallow : optional
        As in `relocate()`; GrowClust3D only.
    datum : float or str, optional
        Elevation (m above sea level) of the top of the tables, or
        ``"zero"`` (the default, sea level) or ``"stations"`` (the mean
        elevation of the stations that the differential times use).
    **extra
        No other keywords: an unknown one raises ``TypeError``, as Python
        does, and a keyword of the original program or of the former API
        raises ``TypeError`` naming its replacement.

    Returns
    -------
    dict
        The binding's results: ``events``, ``clusters`` and ``merges``
        column dicts (lengths in m), ``summary`` (the run's counts and
        residuals; ``mean_res_p`` and ``mean_res_s`` are the means of the
        residuals $r_k$ of `relocate_tables()` over the good P and S data,
        s: of every pair, 0 without any, or with ``projection`` of the pairs
        within one cluster, NaN without any), ``bootstrap`` (None or
        resampled locations of shape ``(n_bootstrap, n_events)``),
        ``datum``, ``warnings`` and ``settings`` (every parameter as the
        relocation resolved it, by the keywords' names; ``min_depth`` ...
        ``distance_spacing`` are the grid of the tables used, None with ``grids``;
        ``vp_vs_ratio`` is the relocation's, which converts a station's
        only grid, not the tables'). Missing values are NaN.

    Raises
    ------
    TypeError
        For a setting of the travel-time tables (``min_ray_parameter``,
        ``min_depth`` ... ``distance_spacing``), the binding's model arrays
        (``model_depth``, ``model_vp``, ``model_vs``), ``nbranch_min``,
        ``tdif_fmt``, ``weight`` (HypoDD's column), or a name of the original
        (``rmin``, ``nboot``, ...): the message names the replacement.
    ValueError
        For grids without a projection, grids that are not travel-time
        grids, and for arrays or parameters the binding refuses.

    Notes
    -----
    ``tables`` runs the Fortran GrowClust algorithm unless a ``projection``
    is given, which selects the GrowClust3D algorithm in projected
    coordinates. The options have the names of `relocate_tables()`, None
    meaning the default (`DEFAULTS`), and are passed to
    ``seis._seis.growclust.relocate`` (or ``relocate_3d``) by the
    original's names (``min_cc`` as ``rmin``, ``n_bootstrap`` as
    ``nboot``, ...). ``dt`` is travel time 1 minus travel time 2, the
    original's ``tdif_fmt`` 12. The original's ``nbranch_min`` only
    selects the clusters it writes to its cluster file: keep
    ``out["clusters"]`` rows whose ``size`` is at least that instead.

    The travel-time tables carry their own grid and ray-parameter cut
    (``tables.grid``; build them with `travel_time_tables()` or
    `TravelTimeTables` and the keywords ``min_depth`` to ``distance_spacing`` and
    ``min_ray_parameter``). The tables must reach the
    deepest event (below the datum) and the farthest station of a used
    differential time.

    A ``datum`` (m above sea level) places the top of the tables, whose
    depths are counted from it, never the depths given or returned: build
    the tables with the same ``datum`` (`travel_time_tables()`).

    ``cc`` is what ``min_cc``, ``min_pair_cc`` and ``min_cc_keep``
    select on (the original's rxcor). The names and the phase codes are
    those of every array interface of seis: GrowClust's 1 (P) and 2 (S)
    are 0 and 1 here, and the merges' ``event1`` and ``event2`` are
    ``event_1`` and ``event_2``. Arrays of the right dtype are read in
    place.
    """
    scope = locals()
    params = _rust({k: scope[k] for k in _ARRAY_KEYWORDS if scope[k] is not None})
    if _debug_input_addresses:
        params["_debug_input_addresses"] = True
    reject_unknown("relocate_arrays", extra, _ARRAY_REPLACED)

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
        i64(event_1),
        i64(event_2),
        i64(station),
        i64(phase),
        f64(dt),
        f64(cc),
    )
    projection = _frame(projection)
    if projection is None:
        if grids is not None:
            raise ValueError("travel-time grids need a projection")
        return _named_settings(_growclust.relocate(*args, tables=tables, **params))
    if grids is not None:
        grids = [_time_grid(g) for g in grids]
        for g in grids:
            frame = G.projection_of(g)
            if frame is not None and not _same_frame(frame, projection):
                raise ValueError(
                    f"grid projection {frame!r} differs from the relocation "
                    f"projection {projection!r}"
                )
        grids = [_grid_spec(g) for g in grids]
        p_grid = None if p_grid is None else i64(p_grid)
        s_grid = None if s_grid is None else i64(s_grid)
    results = _growclust.relocate_3d(
        *args,
        projection=projection,
        tables=tables,
        grids=grids,
        p_grid=p_grid,
        s_grid=s_grid,
        **params,
    )
    if grids is not None:  # (the grids, not the table grid, give the times)
        results["settings"].update(dict.fromkeys(_GRID_KEYWORDS))
    return _named_settings(results)


def _named_settings(results: dict) -> dict:
    """``results`` with its ``settings`` named as the keywords of
    `relocate_arrays()` (and the tables' grid), without the original's
    output and input-format settings and the ray-parameter cut, which the
    tables hold and the binding does not see."""
    results["settings"] = {
        _SETTING_NAMES.get(k, k): v
        for k, v in results["settings"].items()
        if k not in ("nbranch_min", "tdif_fmt", "vzmodel_type", "min_ray_parameter")
    }
    return results


def _config(options: Mapping, three_d: bool, grids: bool = False) -> dict:
    """The `relocate_arrays()` keywords of the keyword arguments (None
    skipped), checked by the binding's ``check_params`` so that a bad value
    fails before any work.
    ``three_d``: GrowClust3D (a projection or grids); ``grids``:
    travel-time grids, which the table-only keywords cannot apply to and
    ``legacy_growclust`` needs."""
    unknown = sorted(set(options) - set(DEFAULTS))
    reject_unknown("relocate_arrays", dict.fromkeys(unknown), _REPLACED)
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
    _check_grid({k: given[k] for k in _GRID_KEYWORDS if k in given})
    legacy = given.get("legacy_growclust", False)
    if not isinstance(legacy, bool | np.bool_):
        raise ValueError(f"legacy_growclust: must be True or False, got {legacy!r}")
    if not grids and legacy:
        raise ValueError("legacy_growclust applies only to travel-time grids (grids=)")
    config = {
        k: v
        for k, v in given.items()
        if k not in _TABLE_ONLY and k not in _PYTHON_KEYWORDS
    }
    _growclust.check_params(three_d=three_d, **_rust(config))
    return config


def _check_grid(grid: Mapping) -> None:
    """
    ``ValueError("<name>: ...")`` for a given grid keyword that no grid can
    have: not a finite number, a spacing that is not positive, a start below
    0, or an end not beyond its given start. The resolved grid (given values
    and `table_grid()`'s) is checked when the tables are built, and its
    extent against the events and stations by the relocation.
    """
    for name, value in grid.items():
        if isinstance(value, bool | np.bool_) or not isinstance(
            value, int | float | np.integer | np.floating
        ):
            raise ValueError(f"{name}: must be a number (m), got {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"{name}: must be finite, got {value}")
    for start, end, step in (
        ("min_depth", "max_depth", "depth_spacing"),
        ("min_distance", "max_distance", "distance_spacing"),
    ):
        if step in grid and not grid[step] > 0:
            raise ValueError(f"{step}: the spacing must be positive, got {grid[step]}")
        if start in grid and grid[start] < 0:
            raise ValueError(f"{start}: must not be negative, got {grid[start]}")
        if start in grid and end in grid and not grid[end] > grid[start]:
            raise ValueError(
                f"{end}: must be beyond {start} ({grid[start]}), got {grid[end]}"
            )


def _check_sizes(
    n_events: int, n_stations: int | None, n_dts: int, config: Mapping
) -> None:
    """
    The engine's size limits (`LIMITS`), checked on
    the input sizes before any preprocessing, since the relocation would
    fail on them after it (``n_stations`` None: not known yet).
    """
    for what, n, limit in (
        ("events", n_events, LIMITS["max_events"]),
        ("stations", n_stations, LIMITS["max_stations"]),
        ("differential_times", n_dts, LIMITS["max_diff_times"]),
    ):
        if n is not None and n > limit:
            raise ValueError(f"{what}: {n} rows exceed the limit of {limit}")
    nboot = config.get("n_bootstrap") or 0
    if nboot * n_events > LIMITS["max_boot_values"]:
        raise ValueError(
            f"n_bootstrap x number of events ({nboot} x {n_events}) exceeds the "
            f"limit of {LIMITS['max_boot_values']}"
        )


#: The int64 nanoseconds of NaT.
_NAT = np.iinfo(np.int64).min


def _event_times(values) -> tuple[np.ndarray, np.ndarray]:
    """
    Event times as int64 nanoseconds since 1970 (``_NAT`` where missing or
    outside ``datetime64[ns]``: never an error) and as float seconds since
    1970 for Rust (NaN there). Numbers are seconds since 1970, passed on as
    given; anything else is read by `seis.core.times` (datetime64 of
    any unit, Timestamps, ``UTCDateTime``, ISO strings).
    """
    col = pd.Series(values).reset_index(drop=True)
    ns, _ = _checked_ns(col)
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
_STATION_COLUMNS = (
    "network",
    "station",
    "location",
    "latitude",
    "longitude",
    "elevation",
    "depth",
)


def _check_cc(dts: pd.DataFrame) -> None:
    """
    A non-empty table without ``cc`` is refused: GrowClust reads ``cc``
    (its rxcor), and a table without one would relocate with every rxcor
    1.0 and ``min_cc`` selecting nothing out.
    """
    if "cc" not in dts.columns and len(dts):
        raise ValueError(
            "differential times have no cc column, the cross-correlation "
            "coefficient GrowClust reads as rxcor (weight is not read): add cc, "
            "NaN for differential times without one (rxcor 1.0)"
        )


def _rxcor(dts: pd.DataFrame) -> np.ndarray:
    """
    GrowClust's rxcor of each checked differential time
    (`seis.core._relative.growclust_rxcor()`: ``cc`` in [-1, 1] as given,
    1.0 where NaN: no correlation measured). Cross-correlation times
    (``kind`` "cc") without a ``cc``, such as those of a dt.cc file, warn
    with a `MissingCorrelationWarning` that counts them: they pass every
    ``min_cc`` cut.
    """
    rxcor = growclust_rxcor(dts)
    unknown = (dts["kind"] == "cc").to_numpy() & dts["cc"].isna().to_numpy()
    if unknown.any():
        _warn.warn(
            MissingCorrelationWarning,
            f"{int(unknown.sum())} cross-correlation differential time(s) (kind "
            "'cc') have no cc (NaN: none measured, as in a dt.cc file) and are "
            "read as rxcor 1.0, which passes every min_cc cut; give their cc",
        )
    return rxcor


#: The keywords that select the differential times before the relocation.
_SELECTING = (
    "min_cc",
    "max_pair_station_distance",
    "min_pair_cc",
    "min_cc_keep",
    "min_good",
    "p_only",
)


def _counting(arrays: Mapping, projection: Projection | None, settings: Mapping):
    """
    Which differential times of ``arrays`` the relocation takes (the crate's
    ``select_pairs``): with ``p_only`` those of P, with an rxcor of at least
    ``min_cc_keep``, of the pairs with ``min_good`` good ones among them (at
    least ``min_cc``, and a station within ``max_pair_station_distance`` m) and
    a mean rxcor, of all times given, of at least ``min_pair_cc``. The distance
    from the middle of the pair is on the plane of the ``projection`` or, without
    one, on a flat earth.
    """
    event_1, event_2, station = (arrays[k] for k in ("event_1", "event_2", "station"))
    is_s, rxcor = arrays["phase"] == PHASE_CODES["S"], arrays["cc"]
    events = arrays["latitude"], arrays["longitude"]
    stations = arrays["station_latitude"], arrays["station_longitude"]
    if projection is not None:
        events, stations = projection.to_xy(*events), projection.to_xy(*stations)
    kept = rxcor >= settings["min_cc_keep"]
    if settings["p_only"]:
        kept &= ~is_s
    middle = ((values[event_1] + values[event_2]) / 2 for values in events)
    x, y = (s[station] - m for s, m in zip(stations, middle, strict=True))
    if projection is None:  # (degrees north and east)
        between = stations[0][station] - x / 2
        x = x * METRES_PER_DEGREE
        y = y * np.cos(np.radians(between)) * METRES_PER_DEGREE
    distance = np.hypot(x, y)
    good = kept & (rxcor >= settings["min_cc"])
    good &= distance <= settings["max_pair_station_distance"]
    pair, _ = pd.factorize(event_1 * len(events[0]) + event_2)
    mean = np.bincount(pair, rxcor) / np.bincount(pair)
    chosen = np.bincount(pair, good) >= settings["min_good"]
    chosen &= mean >= settings["min_pair_cc"]
    return kept & chosen[pair]


def _inputs(
    events: pd.DataFrame,
    stations: StationsLike,
    dts: pd.DataFrame,
    tdifmax: float,
):
    """
    Arrays for `relocate_arrays()` from the three tables. Column-wise
    numpy and pandas work, with strings built only for distinct values:
    memory proportional to the number of differential times, nothing of
    size events x stations. The last result tells which differential times
    are of kind ``"cc"``.
    """
    require_columns(
        events, ("event_id", "time", "latitude", "longitude", "depth"), "events"
    )
    dts = check_differential_times(dts)
    _check_cc(dts)
    rxcor = _rxcor(dts) if "cc" in dts.columns else np.zeros(0)
    # The station-level coordinates: each station's first channel's
    # receiver (GrowClust has one position per station code).
    first = first_channels(channel_table(stations)).reset_index(drop=True)
    # Ids as the differential times' (check_differential_times) are read.
    ids = id_strings(events["event_id"]).to_numpy(dtype=object)
    if not pd.Index(ids).is_unique:
        raise ValueError("event_id values must be unique")
    ns, t = _event_times(events["time"])
    lat = events["latitude"].to_numpy(np.float64)
    lon = events["longitude"].to_numpy(np.float64)
    depth = events["depth"].to_numpy(np.float64)
    # (An unknown depth is not taken as 0: the event is left out.)
    usable = (ns != _NAT) & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(depth)
    _warn.skip_events(
        "without a usable origin (time, latitude, longitude and depth)", ids[~usable]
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
    st_row = st_keys.get_indexer(keys)
    good = st_row >= 0
    used = first.iloc[st_row[good]].dropna(subset=["latitude", "longitude"])
    first.loc[used.index, "elevation"] = at_sea_level(used)["elevation"]
    coords = np.column_stack(
        [
            first["latitude"].to_numpy(np.float64),
            first["longitude"].to_numpy(np.float64),
            receiver_elevation(first),
        ]
    )
    good[good] = np.isfinite(coords[st_row[good]]).all(axis=1)
    _warn.warn_events(
        MissingStationWarning,
        "without coordinates, their differential times left out",
        keys[~good],
        noun="station(s)",
    )
    # The stations kept, in station-table order.
    st_rows = np.sort(st_row[good])
    st_number = np.full(len(keys), -1, dtype=np.int64)
    st_number[good] = np.searchsorted(st_rows, st_row[good])
    station = st_number[code]

    found = dt_events(dts, index)
    event_1, event_2, known = found.event_1, found.event_2, found.known
    _warn.warn_events(
        DifferentialTimeSkippedWarning,
        "not in the catalog or without a usable origin, their differential "
        "times left out",
        found.unknown,
        noun="event(s)",
    )
    dt = travel_time_differences(dts)
    large = np.flatnonzero(np.abs(dt) > tdifmax)
    if len(large):
        # Only the rows the message names are formatted; all are counted.
        shown = large[: _warn.MAX_LISTED]
        e1 = dts["event_id_1"].to_numpy(dtype=object)[shown]
        e2 = dts["event_id_2"].to_numpy(dtype=object)[shown]
        more = len(large) - len(shown)
        _warn.warn(
            DifferentialTimeSkippedWarning,
            _warn.warning_message(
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
    keep = known & (station >= 0)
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
        event_1=event_1[keep],
        event_2=event_2[keep],
        station=station[keep],
        phase=np.where(is_s[keep], PHASE_CODES["S"], PHASE_CODES["P"]).astype(np.int64),
        dt=dt[keep],
        cc=rxcor[keep],
    )
    return ids, ns, rows, arrays, stas, (dts["kind"] == "cc").to_numpy()[keep]


def _location_grids(grids) -> dict[str, dict[str, dict[str, Patch]]]:
    """``"NET_STA"`` to location label (``--`` for none) to phase to the
    travel-time grid that names them in its attrs."""
    out: dict[str, dict[str, dict[str, Patch]]] = {}
    for grid, _ in G.time_grids(grids):
        label, phase = grid.attrs["station"], grid.attrs.get("phase")
        if phase not in ("P", "S"):
            raise ValueError(
                f"grids need the phase 'P' or 'S', not {phase!r} (station {label}): "
                "leave others out, grids.select(phase=['P', 'S'])"
            )
        prefix, _, location = label.rpartition("_")
        phases = out.setdefault(prefix, {}).setdefault(location, {})
        if phase in phases:
            raise ValueError(
                f"grids has two grids of station and phase {(label, phase)}"
            )
        phases[phase] = grid
    return out


def _check_sources(used, stas: pd.DataFrame, projection: Projection) -> None:
    """
    `GridSourceWarning` for grids whose ``source`` attr (x, y,
    depth, m) is more than 1 m from their station's position in the grid's
    frame (``projection`` for grids without one) and depth below sea level
    (elevation and burial depth, as `seis.locate.nonlinloc.travel_time_grids()`
    places it).
    """
    by_frame: dict[str, tuple[list, list]] = {}
    for k, grid in used:
        source = grid.attrs.get("source")
        frame = grid.attrs.get("projection") or projection.to_string()
        if source is not None:
            rows, sources = by_frame.setdefault(frame, ([], []))
            rows.append(k)
            sources.append(source)
    names = []
    for frame, (rows, sources) in by_frame.items():
        st = stas.iloc[rows]
        x, y = Projection.from_string(frame).to_xy(
            st["latitude"].to_numpy(np.float64), st["longitude"].to_numpy(np.float64)
        )
        z = -receiver_elevation(st)
        xyz = np.column_stack([x, y, z])
        off = np.sqrt(((np.asarray(sources, dtype=np.float64) - xyz) ** 2).sum(axis=1))
        far = ~(off <= _SOURCE_TOLERANCE)
        names += [
            f"{n}.{s} ({d:.3g} m)"
            for n, s, d in zip(
                st["network"][far], st["station"][far], off[far], strict=True
            )
        ]
    _warn.warn_events(
        GridSourceWarning,
        "with travel-time grids whose source is more than 1 m from the "
        "station's coordinates (grids of another station or frame?) used anyway",
        names,
        noun="station(s)",
    )


def _station_grids(
    grids,
    stas: pd.DataFrame,
    arrays: dict,
    projection,
    legacy: bool = False,
):
    """
    The time grids and per-station indices for ``relocate_3d``, and the
    projection: each station takes the grids of its network and
    station, of the one location there is or else of its first channel's
    location; differential times at stations without any grid are dropped
    with a warning. The grids' projections (GrowClust3D's reading with
    ``legacy``) must be equal, and equal to ``projection`` when given.
    """
    by_station = _location_grids(grids)
    used: list[tuple[int, Patch]] = []
    p_idx, s_idx = [], []
    for k, (n, s, loc) in enumerate(
        zip(stas["network"], stas["station"], stas["location"], strict=True)
    ):
        locations = by_station.get(f"{n}_{s}", {})
        if len(locations) == 1:
            phases = next(iter(locations.values()))
        else:
            phases = locations.get(G.station_label(n, s, loc).rpartition("_")[2], {})
        for phase, out in (("P", p_idx), ("S", s_idx)):
            grid = phases.get(phase)
            out.append(-1 if grid is None else len(used))
            if grid is not None:
                used.append((k, grid))
    p_idx = np.asarray(p_idx, dtype=np.int64)
    s_idx = np.asarray(s_idx, dtype=np.int64)
    without = (p_idx < 0) & (s_idx < 0)
    rows = without[arrays["station"]]
    if rows.any():
        _warn.warn_events(
            MissingStationWarning,
            "without travel-time grids, their differential times left out",
            (
                f"{stas['network'][k]}.{stas['station'][k]}"
                for k in np.unique(arrays["station"][rows])
            ),
            noun="station(s)",
        )
        for name in ("event_1", "event_2", "station", "phase", "dt", "cc"):
            arrays[name] = arrays[name][~rows]
    frames = [G.projection_of(g) for _, g in used]
    frames = [_frame(p) for p in frames if p is not None]
    projection = _frame(projection)
    if legacy:
        frames = [_growclust3d(p) for p in frames]
        projection = None if projection is None else _growclust3d(projection)
    if projection is None:
        known = set(frames)
        if not used:
            raise ValueError(
                "no station has travel-time grids (their attr station is a label "
                "NET_STA_LOC, see seis.core.grid.station_label)"
            )
        if len(known) != 1:
            raise ValueError(
                "the grids use different projections"
                if known
                else "give the projection: the grids carry none"
            )
        projection = known.pop()
    for p in frames:
        if p != projection:
            raise ValueError(
                f"grid projection {p!r} differs from the relocation projection "
                f"{projection!r} (projections compare every parameter exactly; "
                "take the grids' own with seis.core.grid.projection_of)"
            )
    _check_sources(used, stas, projection)
    return [grid for _, grid in used], p_idx, s_idx, projection


#: Largest radius of curvature of the WGS84 ellipsoid (m, at the poles):
#: great circles on a sphere of this radius are at least as long as the
#: geodesics between the same geodetic coordinates.
_MAX_CURVATURE_RADIUS = 6378137.0 / math.sqrt(1.0 - 0.00669437999014)


def _max_station_distance(arrays: dict) -> float:
    """An upper bound (m, within 0.5 %) of the epicentral distance between
    an event and a station that its differential times use: the largest
    chord between unit vectors, as a great circle on the sphere of
    `_MAX_CURVATURE_RADIUS`."""
    if not len(arrays["station"]):
        return 0.0

    def unit(lat, lon):
        lat, lon = np.radians(lat), np.radians(lon)
        return np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)

    st = arrays["station"]
    s = unit(arrays["station_latitude"], arrays["station_longitude"])
    e = unit(arrays["latitude"], arrays["longitude"])
    chord2 = 0.0
    for ev in (arrays["event_1"], arrays["event_2"]):
        d2 = sum((a[ev] - b[st]) ** 2 for a, b in zip(e, s, strict=True))
        chord2 = max(chord2, float(d2.max()))
    return 2 * _MAX_CURVATURE_RADIUS * math.asin(min(math.sqrt(chord2) / 2, 1.0))


def _mean_elevation(arrays: dict) -> float:
    """Mean elevation (m) of the stations that the differential times use,
    0 for none (the rule of the binding's ``datum="stations"``)."""
    used = np.unique(arrays["station"])
    if not len(used):
        return 0.0
    return float(arrays["station_elevation"][used].mean())


#: What to do with a 3D velocity model, which the relocation does not take.
THREE_D_ALTERNATIVE = (
    "compute its travel-time grids first, grids = "
    "seis.locate.nonlinloc.travel_time_grids(stations, velocity_model) (labels= "
    "limits them to the stations the differential times use; phases=('P',) "
    "for a model without vs), then relocate with grids=grids and no "
    "velocity_model"
)


def _checked(options: Mapping, velocity_model, grids, projection):
    """The checked 1D velocity model (read from a path) and the Rust
    parameters of `_config()`, before any work: one of ``velocity_model``
    and ``grids``, and a 3D model refused with `THREE_D_ALTERNATIVE`."""
    if (velocity_model is None) == (grids is None):
        raise ValueError("give either a velocity_model or grids")
    if velocity_model is not None:
        velocity_model = _checked_1d(velocity_model, "GrowClust", THREE_D_ALTERNATIVE)
    with_grids = grids is not None
    config = _config(options, with_grids or projection is not None, with_grids)
    return velocity_model, config


def relocate_tables(
    events: pd.DataFrame,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike | None = None,
    *,
    differential_times: pd.DataFrame,
    grids=None,
    projection=None,
    min_cc: float | None = None,
    max_pair_station_distance: float | None = None,
    max_rms: float | None = None,
    min_pair_cc: float | None = None,
    min_cc_keep: float | None = None,
    min_good: int | None = None,
    p_only: bool | None = None,
    n_bootstrap: int | None = None,
    min_ray_parameter: float | None = None,
    min_depth: float | None = None,
    max_depth: float | None = None,
    depth_spacing: float | None = None,
    min_distance: float | None = None,
    max_distance: float | None = None,
    distance_spacing: float | None = None,
    distmax: float | None = None,
    distmax2: float | None = None,
    nclustshiftmin: int | None = None,
    hshiftmax: float | None = None,
    vshiftmax: float | None = None,
    rmedmax: float | None = None,
    boxwid: float | None = None,
    n_iterations: int | None = None,
    norm: int | None = None,
    tdifmax: float | None = None,
    seed: int | None = None,
    samp_type: int | None = None,
    vp_vs_ratio: float | None = None,
    maxlink: int | None = None,
    nbeststa: int | None = None,
    torgdifmax: float | None = None,
    shallow: str | None = None,
    legacy_growclust: bool | None = None,
):
    r"""
    Relocate events given as tables with GrowClust or GrowClust3D.

    The algorithm is GrowClust (Trugman & Shearer, 2017) with a 1D velocity
    model, or GrowClust3D (Trugman et al., 2023) with a projection or
    travel-time grids. For a catalog use `relocate()`, which describes the
    arguments; the Notes here say how the inputs are read.

    Parameters
    ----------
    events : pandas.DataFrame
        One row per event: ``event_id`` (unique), ``time``, ``latitude``,
        ``longitude`` (degrees) and ``depth`` (m below sea level), the
        starting locations; `seis.locate.events_table()` gives it for a
        catalog, and `seis.locate.hypodd.relocate_tables()` takes the same
        table. Events without one of them (NaN or NaT) are left out with an
        `EventSkippedWarning`; give an explicit depth to include an event
        whose depth is unknown.
    stations : Inventory or pandas.DataFrame
        As in `relocate()`.
    velocity_model : pandas.DataFrame, str or PathLike, optional
        As in `relocate()`: give this or ``grids``.
    differential_times : pandas.DataFrame
        As in `relocate()` (keyword only; see Notes).
    grids : seis.Spool or sequence of seis.Patch, optional
        As in `relocate()`; selects GrowClust3D.
    projection : Projection or str, optional
        As in `relocate()`; selects GrowClust3D.
    min_cc, max_pair_station_distance, max_rms, min_pair_cc, min_cc_keep : float
        As in `relocate()`.
    min_good, n_bootstrap, nclustshiftmin, n_iterations, norm, seed, samp_type : int
        As in `relocate()`.
    min_ray_parameter, distmax, distmax2, hshiftmax, vshiftmax, rmedmax : float
        As in `relocate()`.
    min_depth, max_depth, depth_spacing : float, optional
        As in `relocate()`.
    min_distance, max_distance, distance_spacing : float, optional
        As in `relocate()`.
    boxwid, tdifmax, vp_vs_ratio : float
        As in `relocate()`.
    maxlink, nbeststa : int
        As in `relocate()`; GrowClust3D only.
    torgdifmax : float
        As in `relocate()`; GrowClust3D only.
    shallow : str
        As in `relocate()`; GrowClust3D only.
    p_only, legacy_growclust : bool
        As in `relocate()`.

    Returns
    -------
    pandas.DataFrame
        One row per input event, in input order, with the columns of
        `RESULT_COLUMNS`: ``event_id`` (text), ``time``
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
        ``max_pair_station_distance``), ``rms_p`` and ``rms_s``,
        and ``reason``, why the event is not relocated (empty where it is).
        `relocate_arrays()` gives the raw arrays (cluster merges and
        bootstrap samples included). ``attrs["travel_time_grid"]`` is the
        grid of the 1D travel-time tables used, a dict of the keywords
        ``min_depth`` ... ``distance_spacing`` (m) that gives it again, or None with
        travel-time grids.

    Raises
    ------
    TypeError
        For ``events`` that is not a DataFrame.
    ValueError
        For invalid parameters (before any work), both or neither of
        ``velocity_model`` and ``grids``, a 3D ``velocity_model`` (see
        Notes), GrowClust3D-only options without a projection or grids,
        ``min_ray_parameter`` or a grid keyword with grids, a travel-time
        table grid with
        fewer than two nodes or one that ends above the deepest event or
        before the farthest station of a used differential time, grids
        that are not travel-time grids or whose projections differ, sizes
        over the engine's limits, non-unique event ids, a differential
        time table that `seis.locate.check_differential_times()` refuses,
        ``cc`` outside [-1, 1], or a non-empty table without ``cc``.

    Warns
    -----
    EventSkippedWarning
        Events without a time, latitude, longitude or depth (or a time outside
        ``datetime64[ns]``) are left out.
    DifferentialTimeSkippedWarning
        Differential times naming events that are not relocated, and those
        larger than ``tdifmax`` in magnitude, are left out (one warning for
        each reason).
    DifferentialTimeSignWarning
        Cross-correlation times that run against those the starting locations
        predict, as with a reversed sign.
    LocationFailedWarning
        Events that no cluster took in, which keep their locations.
    MissingStationWarning
        Differential times at stations without coordinates (or grids) are
        left out.
    MissingElevationWarning
        Stations without an elevation, taken at sea level.
    GridSourceWarning
        A grid's ``source`` is more than 1 m from its station.
    MissingCorrelationWarning
        Cross-correlation times (``kind`` "cc") without a ``cc``, read as
        rxcor 1.0.
    OutsideModelWarning
        Events outside the velocity model or grids.
    TimeOutOfRangeWarning
        A relocated time outside ``datetime64[ns]``: the event is reported
        as not relocated.

    Notes
    -----
    Options given as None take the value in `DEFAULTS`. ``maxlink``,
    ``nbeststa``, ``torgdifmax`` and ``shallow`` apply only to GrowClust3D;
    ``shallow`` is ``"flat"``, ``"reflect"``, ``"linear"`` or ``"throw"``.
    ``min_ray_parameter`` and the grid keywords apply only to the tables
    of a 1D velocity model; a negative ``min_ray_parameter`` uses the
    original's fixed 0.133e-3 (P) and 0.238e-3 (S) s/m. The grid keywords are
    the control file's (``tt_dep0 tt_dep1 tt_ddep``, ``tt_del0 tt_del1
    tt_ddel``) and give its tables exactly; each one given replaces the
    automatic value. The depth spacing is also the step at which GrowClust
    samples the velocity model, so a different grid gives slightly
    different travel times and can change merges. As in the original, the
    tables must reach the deepest event and the farthest station of a used
    differential time (``ValueError`` otherwise), while an event above
    ``min_depth`` only warns (`OutsideModelWarning`), and a relocation
    that moves an event outside the tables stops with ``ValueError``.
    ``vp_vs_ratio`` with a velocity model scales the S ray-parameter cut
    (``min_ray_parameter`` x factor; None: the model's mean Vp/Vs), and
    with grids converts a station's only grid to its missing phase (None:
    1.732).

    Event times may be datetime64, ``UTCDateTime``, ISO strings or seconds
    since 1970. Event ids are read as text
    (`seis.core._keys.id_strings()`, so ObsPy and pydantic resource
    ids give their id), as in the differential times.

    Stations: the first channel (row) of a network and station is used,
    at its sensor's elevation (`seis.core.stations.first_channels()`,
    `seis.core.stations.receiver_elevation()`).
    With a velocity model and no projection, GrowClust puts every station
    at its datum, the mean elevation of the stations that the differential
    times use, as the original does with station elevations (station list
    format 2); with a projection the stations are at sea level. Event
    depths stay below sea level either way.

    The velocity model's top layer is extended up to the datum if it
    starts below it, and the part above the datum is cut off (see
    `model_nodes()`). A model in the original's own convention (depths
    below the mean station elevation h, m) is this model with h
    subtracted from every depth.

    Differential times: ``cc`` is the cross-correlation coefficient that
    GrowClust reads as rxcor (``min_cc``, ``min_pair_cc`` and
    ``min_cc_keep`` select on it), in [-1, 1] or NaN where none was
    measured, which counts as fully correlated (rxcor 1.0). A table without
    ``cc`` is refused, since every rxcor would be 1.0. ``weight`` is not
    read. GrowClust relocates ``dt`` less any ``origin_time_correction``
    (the dt.cc convention; the original reads no correction, since it never
    mixes catalog and cross-correlation times).

    Grids are in the projected frame of ``projection``, depths in m below
    sea level; a station with only one phase uses it scaled by
    ``vp_vs_ratio`` for the other. A station takes the grids whose label
    has its network and station: of the one location there is, or else of
    the location of its first channel (the one whose coordinates are
    used); a grid whose ``source`` is more than 1 m from the station warns.
    Projections are read in NonLinLoc's own ellipsoid table (the frame
    NonLinLoc computed the grids in) and compare equal only when every
    parameter is equal. ``legacy_growclust=True`` reads them as GrowClust3D
    does instead: NonLinLoc's ellipsoid names become PROJ's (``WGS-84``
    PROJ's ``WGS84``, whose flattening differs, ``International`` PROJ's
    ``new_intl``, 230.5 m smaller), NonLinLoc's spherical
    ``AZIMUTHAL_EQUIDIST`` PROJ's geodesic ``aeqd``, and ``SIMPLE`` and
    ``SDC`` grids are refused. The two readings place a point up to 4 mm
    apart per 100 km from the projection origin with ``WGS-84``, 8 mm with
    ``Clarke-1880``, 0.18 m with ``Sphere``, 4.1 m with ``International``
    and, with ``AZIMUTHAL_EQUIDIST``, up to 0.33 % of the distance at 36°N
    (0.67 % at the equator, 0.25 % at 60°N).

    A 3D velocity model (`seis.core.velocity.velocity_grid()`) is a
    ``ValueError``: compute its grids with
    `seis.locate.nonlinloc.travel_time_grids()` (3D grids on the model's nodes
    and in its frame, which becomes the relocation projection) and pass
    them as ``grids``. Its ``labels`` keyword limits the work to the
    stations that the differential times use, which matters on a large
    network; a station outside the model is left out there with a
    ``GridFailedWarning`` and here with a `MissingStationWarning`. The
    grids can be saved (``directory=``) and reused across relocations.

    ``standard_error``, ``rms_p`` and ``rms_s`` are root mean squares (s) of an
    event's final residuals over its good observations (correlation at least
    ``min_cc``, station within ``max_pair_station_distance``) with events of its own
    cluster, all, P and S, observed less predicted:

    $$
    r_k = \mathrm{dt}_k^{ij} - \left[T_k(\mathbf{x}^i) + \delta t^i
    - T_k(\mathbf{x}^j) - \delta t^j\right],
    $$

    where $\mathrm{dt}_k^{ij}$ is the observed differential time of event $i$ (event
    1) minus event $j$ (event 2), ``dt`` less any ``origin_time_correction`` (s),
    $T_k(\mathbf{x})$ the travel time (s) from the relocated hypocentre $\mathbf{x}$
    and $\delta t$ the relocation's origin-time offset (s).
    The uncertainties are unscaled median absolute deviations of the ``n_bootstrap``
    resampled values $X_b$ (Trugman & Shearer, 2017, eq. 3),

    $$
    \mathrm{MAD}(X) = \operatorname{med}_b \left\lvert X_b - \operatorname{med}(X)
    \right\rvert,
    $$

    of depth (m) and origin time (s), and ``horizontal_uncertainty`` is
    $\sqrt{\mathrm{MAD}_{\mathrm{east}}^2 + \mathrm{MAD}_{\mathrm{north}}^2}$ (m),
    from the MADs of latitude and longitude (GrowClust3D: of the projected
    coordinates). More in [About GrowClust](../about/growclust.qmd#method).
    """
    options = DEFAULTS.collect(locals())
    if not isinstance(events, pd.DataFrame):
        raise TypeError(
            "events: must be a pandas DataFrame (see seis.locate.events_table); for a "
            "catalog use seis.locate.growclust.relocate"
        )
    velocity_model, config = _checked(options, velocity_model, grids, projection)
    projection = as_projection(projection)
    _check_sizes(
        len(events),
        len(stations) if isinstance(stations, pd.DataFrame) else None,
        len(differential_times),
        config,
    )
    ids, ns, rows, arrays, stas, is_cc = _inputs(
        events,
        stations,
        differential_times,
        DEFAULTS["tdifmax"] if tdifmax is None else tdifmax,
    )
    if grids is not None:
        unique, p_idx, s_idx, projection = _station_grids(
            grids, stas, arrays, projection, legacy_growclust is True
        )
        results = relocate_arrays(
            **arrays,
            grids=unique,
            p_grid=p_idx,
            s_grid=s_idx,
            projection=projection,
            **config,
        )
        # above every grid's top, an event is outside the model whatever
        # stations it uses
        top = min((g.get_coord("depth").min() for g in unique), default=-math.inf)
    else:
        assert is_layered(velocity_model)  # (checked above)
        deepest = float(arrays["depth"].max()) if len(rows) else 10000.0
        table_kw = {} if vp_vs_ratio is None else {"vp_vs_ratio": vp_vs_ratio}
        # GrowClust's datum (its stations and model top) is the mean
        # elevation of the stations used, as its station format 2; given
        # explicitly so that the tables and the relocation share it.
        # GrowClust3D has none (its depths are below sea level).
        datum = 0.0 if projection is not None else _mean_elevation(arrays)
        tables = travel_time_tables(
            velocity_model,
            deepest,
            _max_station_distance(arrays),
            datum=datum,
            min_ray_parameter=min_ray_parameter,
            **table_kw,
            **{k: options[k] for k in _GRID_KEYWORDS if k in options},
        )
        if projection is None:
            config["datum"] = datum
        results = relocate_arrays(
            **arrays, tables=tables, projection=projection, **config
        )
        top = 0.0 - datum  # the tables' top, m below sea level (no -0)
    selecting = {k: DEFAULTS.value(k, options.get(k)) for k in _SELECTING}
    counts = is_cc & _counting(arrays, projection, selecting)
    check_sign(
        (arrays["latitude"], arrays["longitude"], arrays["depth"]),
        (
            arrays["station_latitude"],
            arrays["station_longitude"],
            -arrays["station_elevation"],
        ),
        *(arrays[k][counts] for k in ("event_1", "event_2", "station")),
        arrays["phase"][counts] == PHASE_CODES["S"],
        arrays["dt"][counts],
    )
    if results["warnings"]:
        _warn.warn(OutsideModelWarning, "GrowClust: " + "; ".join(results["warnings"]))
    used = np.union1d(arrays["event_1"], arrays["event_2"])
    table = _result_table(ids, ns, events, rows, used, results)
    above = table["relocated"].to_numpy() & (table["depth"].to_numpy() < top)
    _warn.warn_events(
        OutsideModelWarning,
        f"relocated above the top of the model ({top:g} m below sea level; "
        f"HypoDD leaves such airquakes out): check the model and the depths",
        [
            f"{e} ({d:.0f} m)"
            for e, d in zip(
                table["event_id"][above], table["depth"][above], strict=True
            )
        ],
        noun="event(s)",
    )
    table.attrs["travel_time_grid"] = (
        None
        if grids is not None
        else {k: results["settings"][k] for k in _GRID_KEYWORDS}
    )
    return table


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


def _result_table(
    ids, ns, events: pd.DataFrame, rows, used: np.ndarray, results: dict
) -> pd.DataFrame:
    """
    The result table of `relocate_tables()`. Times are exact to the
    ns: an event's input time (``ns``), shifted by its relocation's time
    offset where relocated. ``used`` are the
    events (rows of ``rows``) that the differential times name.
    """
    n = len(ids)
    ev = results["events"]
    out = {
        "event_id": pd.array(ids, dtype="str"),
        "time": ns.copy(),
        "latitude": events["latitude"].to_numpy(np.float64).copy(),
        "longitude": events["longitude"].to_numpy(np.float64).copy(),
        "depth": events["depth"].to_numpy(np.float64).copy(),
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
    _warn.warn_events(
        TimeOutOfRangeWarning,
        "with a relocated time outside datetime64[ns] (1677-09-21 to "
        "2262-04-11) reported as not relocated, with time NaT",
        ids[rows[lost]],
        noun="event(s)",
    )
    out["time"][rows[lost]] = _NAT
    moved &= ~lost
    r = rows[moved]
    out["relocated"][r] = True
    out["time"][r] = times[moved]
    out["latitude"][r] = ev["latitude"][moved]
    out["longitude"][r] = ev["longitude"][moved]
    out["depth"][r] = ev["depth"][moved]
    out["horizontal_uncertainty"][r] = ev["mad_h"][moved]
    out["depth_uncertainty"][r] = ev["mad_z"][moved]
    out["time_uncertainty"][r] = ev["mad_t"][moved]
    out["standard_error"][r] = ev["rms"][moved]
    for name in ("cluster", "cluster_size", "n_pairs", "n_dt_p", "n_dt_s"):
        out[name][rows] = ev[name]
    for name in ("rms_p", "rms_s"):
        out[name][rows] = ev[name]
    out["time"] = out["time"].view("datetime64[ns]")
    reason = np.full(n, "no usable origin", dtype=object)
    reason[rows] = "no link to another event within the limits"
    reason[rows[~np.isin(np.arange(len(rows)), used)]] = "no usable differential times"
    reason[rows[lost]] = "relocated time out of range"
    reason[out["relocated"]] = ""
    out["reason"] = pd.array(reason, dtype="str")
    left = pd.Series(reason[rows[~moved & ~lost]]).value_counts()
    _warn.warn_events(
        LocationFailedWarning,
        f"of {n} not relocated (the column reason and the events' comments say which)",
        [f"{count} with {why}" for why, count in left.items()],
        count=int(left.sum()),
    )
    return pd.DataFrame(out, columns=list(RESULT_COLUMNS))


def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike | None = None,
    *,
    differential_times: pd.DataFrame,
    grids=None,
    projection=None,
    min_cc: float | None = None,
    max_pair_station_distance: float | None = None,
    max_rms: float | None = None,
    min_pair_cc: float | None = None,
    min_cc_keep: float | None = None,
    min_good: int | None = None,
    p_only: bool | None = None,
    n_bootstrap: int | None = None,
    min_ray_parameter: float | None = None,
    min_depth: float | None = None,
    max_depth: float | None = None,
    depth_spacing: float | None = None,
    min_distance: float | None = None,
    max_distance: float | None = None,
    distance_spacing: float | None = None,
    distmax: float | None = None,
    distmax2: float | None = None,
    nclustshiftmin: int | None = None,
    hshiftmax: float | None = None,
    vshiftmax: float | None = None,
    rmedmax: float | None = None,
    boxwid: float | None = None,
    n_iterations: int | None = None,
    norm: int | None = None,
    tdifmax: float | None = None,
    seed: int | None = None,
    samp_type: int | None = None,
    vp_vs_ratio: float | None = None,
    maxlink: int | None = None,
    nbeststa: int | None = None,
    torgdifmax: float | None = None,
    shallow: str | None = None,
    legacy_growclust: bool | None = None,
    **extra,
):
    """
    Relocate a catalog with GrowClust or GrowClust3D.

    The algorithm is GrowClust (Trugman & Shearer, 2017) with a 1D velocity
    model, or GrowClust3D (Trugman et al., 2023) with a projection or
    travel-time grids. For a plain events table use
    `relocate_tables()`.

    Parameters
    ----------
    catalog : Catalog, Event, EventTables or Mapping
        An ObsPy or pydantic catalog or event, or event tables.
    stations : Inventory or pandas.DataFrame
        An Inventory (seis's or ObsPy's), or a station or channel table with
        ``network``, ``station``, ``latitude``, ``longitude`` and ``elevation``
        (m).
    velocity_model : pandas.DataFrame, str or PathLike, optional
        1D model (`seis.core.velocity.layered_model()`, depths in m
        below sea level) for the travel-time tables, or the path of a 1D
        model file, read with `seis.io.as_velocity_model()`; give this
        or ``grids``. A 3D model goes in as its travel-time grids (see
        Examples).
    differential_times : pandas.DataFrame
        The differential time table of the
        [io guide](../user-guide/io.qmd#differential-times), with its ``cc``
        column (keyword only; see `relocate_tables()`).
    grids : seis.Spool or sequence of seis.Patch, optional
        Travel-time grids (``TIME`` or ``TIME2D`` grids of `seis.core.grid`,
        as `seis.locate.nonlinloc.travel_time_grids()` returns them; their
        angle grids are not used), which name their station (``NET_STA_LOC``,
        `seis.core.grid.station_label()`) and phase (``"P"`` or ``"S"``) in
        their attrs; selects GrowClust3D.
    projection : Projection or str, optional
        The GrowClust3D frame (`seis.core.proj.Projection` or its
        text); selects GrowClust3D. With grids it defaults to theirs, and
        must equal it.
    min_cc : float, default 0.6
        Smallest correlation of a "good" observation (``rmin``).
    max_pair_station_distance : float, default 80000.0
        Largest station distance (m) of a good observation (``delmax``).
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
        Smallest P ray parameter (s/m) of a velocity model's tables.
    min_depth, max_depth, depth_spacing : float, optional
        Depths of the travel-time tables of a 1D velocity model (m below
        the datum): first, last and spacing, which is also the velocity
        model's interpolation step. None: `table_grid()`'s
        (0, 1.5 x the deepest event + 10000 m, at least 500 m).
    min_distance, max_distance, distance_spacing : float, optional
        Distances of the travel-time tables (m): first, last and spacing.
        None: `table_grid()`'s (0, the farthest station
        + 20000 m, at least 1000 m).
    distmax : float, default 8000.0
        Largest distance (m) between two cluster centroids to try a merge.
    distmax2 : float, default 6000.0
        Largest distance (m) between the relocated centroids of a merge.
    nclustshiftmin : int, default 1
        Smallest cluster size (events) to which the shift limits apply.
    hshiftmax : float, default 2000.0
        Largest horizontal shift (m) of a cluster centroid in a merge.
    vshiftmax : float, default 2000.0
        Largest vertical shift (m) of a cluster centroid in a merge.
    rmedmax : float, default 0.1
        Largest median absolute residual (s) of a merge.
    boxwid : float, default 3000.0
        Initial width (m) of the shrinking search box.
    n_iterations : int, default 15
        Number of shrinking-box iterations.
    norm : int, default 1
        Misfit norm: 1 = L1, 2 = L2, 3 = robust L2 (``irelonorm``).
    tdifmax : float, default 30.0
        Largest absolute differential time (s); larger ones are left out.
    seed : int, default 0
        Seed of the bootstrap's random streams (``iseed``).
    samp_type : int, default 2
        Resampling: 1 = within each event pair, 2 = all differential times.
    vp_vs_ratio : float, default 1.732
        Vp/Vs of the S ray-parameter cut, or of a station's missing grid.
    maxlink : int, default 12
        GrowClust3D: largest number of event pairs linking two clusters.
    nbeststa : int, default 24
        GrowClust3D: number of best correlations averaged into a similarity.
    torgdifmax : float, default 10.0
        GrowClust3D: largest origin-time correction (s) of a merge.
    shallow : str, default "flat"
        GrowClust3D: travel times above the grid top: ``"flat"``,
        ``"reflect"``, ``"linear"`` or ``"throw"``.
    legacy_growclust : bool, default False
        GrowClust3D: read the projections of grids (and ``projection``) as
        GrowClust3D does, mapping NonLinLoc's ellipsoids to PROJ's (see
        `relocate_tables()`).
    **extra
        No other keywords: an unknown one raises ``TypeError``, as Python
        does, and a keyword of the original program or of the former API
        raises ``TypeError`` naming its replacement.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind of ``catalog``, in which every relocated event
        (part of a cluster of two or more) has a new preferred origin
        (depth in m below sea level) with the cluster number, size, data
        counts and residuals in a comment, the cluster, its size and the
        P and S differential times used as seis's own fields (``cluster``,
        ``cluster_size``, ``n_dt_p``, ``n_dt_s``: origin-table columns, see
        `seis.core.tables.EventTables`), the RMS residual as
        ``quality.standard_error``, with enough bootstrap resamples the MAD
        uncertainties (horizontal in ``origin_uncertainty``, depth and time
        errors; depth and time at confidence level 50), and the arrivals of
        the origin it started from: their picks, phases and weights, with
        the distances and azimuths from the new epicentre (no takeoff
        angles or residuals, which belong to the old hypocentre; trace new
        rays, e.g. with `seis.source.hash.focal_mechanisms()`'s
        ``velocity_models``).
        Other events keep their origins, and those that could be used get a
        comment saying why they were not relocated.

    Raises
    ------
    TypeError
        For a keyword name of the original (``rmin``, ``nboot``, ...),
        which the message replaces, and for a DataFrame as ``catalog``.
    ValueError
        As `relocate_tables()`.

    Warns
    -----
    SkippedWarning, FailedWarning, AdjustedWarning, QualityWarning
        The kinds that `relocate_tables()` lists.
    DuplicateWarning
        Objects that repeat a resource id within an event are used once.
    TimeOutOfRangeWarning
        Times outside ``datetime64[ns]`` of objects GrowClust does not use
        are dropped (the shared warning, not
        `seis.warnings.TimeOutOfRangeWarning`, which is for
        relocated times).
    EventSkippedWarning
        Events that the tables leave out are unchanged.

    Notes
    -----
    Parameters and sizes are checked before the catalog is read. Options
    given as None take the value in `DEFAULTS`; see
    `relocate_tables()` for the inputs and options.

    The starting locations are the events' reference origins (the
    preferred one, else the last; depths in m below sea level); events
    without a time, latitude, longitude or depth there are left out with an
    `seis.warnings.EventSkippedWarning`. Events are named by the
    tables' event ids (``x#2`` for the second event with id ``x``), as
    `seis.locate.catalog_differential_times()` names them.

    Event tables in give event tables (`seis.core.tables.EventTables`)
    with the new origins, not the result table of
    `relocate_tables()`: the cluster, cluster size, pair
    and differential-time counts and ``rms_p`` and ``rms_s`` of each event
    are in its new origin's comment. For the table call
    ``relocate_tables(seis.locate.events_table(catalog), ...)``, whose
    ``attrs["travel_time_grid"]`` also gives the 1D travel-time grid used.

    ``catalog`` is not changed. An ObsPy result is immutable
    (`seis.core.to_catalog()`) and shares every unchanged object with
    ``catalog`` (the existing origins, picks, ... of every event), so a full
    copy is avoided; `seis.core.to_obspy()` gives an editable copy. A
    pydantic result shares them too: deepcopy it to edit them.

    Examples
    --------
    Relocate Hypoinverse locations with differential times computed from
    them (differential times depend on the origin times they are relative to):

    ```python
    import seis.locate.growclust as grow
    import seis.locate.hypoinverse as hypo
    from seis import examples, locate

    ex = examples.load()
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    dt = locate.catalog_differential_times(located)
    relocated = grow.relocate(located, ex.inventory, ex.model, differential_times=dt)
    origins = relocated.origins.query("preferred").set_index("event_id")
    print(origins.loc[ex.truth.event_id[0]].comments[0])  # GrowClust cluster 1 ...
    ```

    With a 3D velocity model, compute its travel-time grids with NonLinLoc
    first (``labels`` limits them to the stations the differential times
    use), then relocate on them with GrowClust3D:

    ```python
    import seis.locate.nonlinloc as nll
    from seis.core import channel_table, grid

    ex3 = examples.load("synthetic3d")
    dt3 = ex3.differential_times
    stations = dt3[["network", "station"]].drop_duplicates()
    used = channel_table(ex3.inventory).merge(stations)
    labels = set(map(grid.station_label, used.network, used.station, used.location))
    grids = nll.travel_time_grids(ex3.inventory, ex3.model, labels=sorted(labels))
    relocated = grow.relocate(
        ex3.catalog, ex3.inventory, differential_times=dt3, grids=grids
    )
    ```

    More in the [GrowClust guide](../user-guide/growclust.qmd).
    """
    # The original's and the binding's names name their replacement.
    reject_unknown("relocate", extra, _REPLACED)
    if isinstance(catalog, pd.DataFrame):
        raise TypeError(
            "catalog: must be a Catalog, Event or event tables; for an events "
            "table (event_id, time, latitude, longitude, depth) use "
            "seis.locate.growclust.relocate_tables"
        )
    T.check_input(catalog)
    options = DEFAULTS.collect(locals(), _KEYWORDS + _GRID_KEYWORDS + _PYTHON_KEYWORDS)
    # Parameters and sizes are checked before anything is read or copied.
    velocity_model, config = _checked(options, velocity_model, grids, projection)
    _check_sizes(n_events(catalog), None, len(differential_times), config)

    # GrowClust reads no picks, but the new origins carry the arrivals.
    tables = T.to_tables(catalog, read_picks=read_arrivals(catalog))
    channels = channel_table(stations)
    table = relocate_tables(
        events_table(tables),
        channels,
        velocity_model,
        differential_times=differential_times,
        grids=grids,
        projection=projection,
        **options,
    )
    origins = origin_rows(table)
    arrivals = carried_arrivals(tables, origins, channels, PROGRAM)
    results = {"origins": origins, "arrivals": arrivals, "events": notes(table)}
    return T.output_results(catalog, tables, results)
