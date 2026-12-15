"""Phase association with the PyOcto port."""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from obspy.geodetics import kilometers2degrees

import aseis.io as aio
from aseis._aseis import pyocto as _po
from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.checks import as_1d, require_columns
from aseis.core.geo import gps2dist_azimuth, wrap_longitude
from aseis.core.params import Defaults, reject_unknown
from aseis.core.proj import Projection, as_projection
from aseis.core.select import join_stations, phase_kind
from aseis.core.stations import StationsLike
from aseis.core.times import from_seconds, seconds_since, to_datetime64
from aseis.core.velocity import check_layered_model, require_1d, velocity_at
from aseis.pyocto._warnings import (
    MissingStationWarning,
    PickSkippedWarning,
)
from aseis.pyocto.models import (
    _THREE_D_ALTERNATIVE,
    StationSpecificVelocityModel1D,
    TravelTimeModel,
    TravelTimeTable,
    travel_time_table,
)

#: Settings of the association, from the Rust binding, and of the
#: catalog interface :func:`associate` (read-only; ``dict(DEFAULTS)`` is a
#: mutable copy). ``tolerance`` (s), ``association_cutoff_distance`` and
#: ``location_cutoff_distance`` (km, None for none) configure models given
#: as velocities, tables or files; ``table_spacing`` (km) and ``solver``
#: the tables built from 1D velocity models; ``zlim`` (km below sea level)
#: and ``padding`` (km around the stations) the search volume of
#: :func:`associate`; ``time_before`` None is computed from the model.
DEFAULTS = Defaults(
    dict(_po.DEFAULTS)
    | {
        "tolerance": 2.0,
        "association_cutoff_distance": None,
        "location_cutoff_distance": None,
        "table_spacing": 1.0,
        "solver": "plfd",
        "zlim": (0.0, 50.0),
        "padding": 20.0,
        "time_before": None,
    }
)

#: Settings passed to the binding (the association settings).
_SETTINGS = frozenset(_po.DEFAULTS)


def _settings(params: Mapping, function: str) -> dict:
    """The association settings of ``params`` that are not None;
    ``TypeError`` for unknown names."""
    reject_unknown(function, {k: v for k, v in params.items() if k not in _SETTINGS})
    return {k: v for k, v in params.items() if v is not None}


def associate_arrays(
    station_x,
    station_y,
    station_z,
    pick_time,
    pick_station,
    pick_phase,
    *,
    model: TravelTimeModel,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    time_before: float,
    location_model: TravelTimeModel | None = None,
    station_p_residual=None,
    station_s_residual=None,
    _debug_input_addresses: bool | None = None,
    **params,
) -> dict[str, np.ndarray]:
    """
    Associate picks into events from arrays.

    Stations are rows of the ``station_*`` arrays: x and y (km, in a local
    projection), z (km below the datum, i.e. minus the elevation in km) and
    the P and S residuals (s, added to the predicted travel times; default
    0). Picks are rows of ``pick_time`` (s, any epoch), ``pick_station``
    (a station row, or -1 to leave the pick out) and ``pick_phase`` (0 for
    P, 1 for S). ``model`` is the association model and ``location_model``
    (default ``model``) the location model, :data:`TravelTimeModel` objects.
    The search volume is ``xlim``, ``ylim`` and ``zlim`` (km); ``time_before``
    (s, at least the longest travel time through the network) is the
    overlap of the time slices.

    ``params`` are the association settings (``None`` takes the value of
    :data:`DEFAULTS`; PyOcto's names and meanings): ``time_slicing``, ``min_node_size``,
    ``min_node_size_location``, ``pick_match_tolerance``,
    ``min_interevent_time``, ``exponential_edt``, ``edt_pick_std``,
    ``max_pick_overlap``, ``n_picks``, ``n_p_picks``, ``n_s_picks``,
    ``n_p_and_s_picks``, ``refinement_iterations``,
    ``queue_memory_protection_dfs_size``, ``location_split_depth``,
    ``location_split_return``, ``min_pick_fraction`` and
    ``legacy_pyocto`` (reproduce PyOcto 0.2.2's results exactly; see the
    crate's PORTING.md). Arrays of the right dtype (float64, int64) are
    used without copying.

    Returns a dict of columns: per event (in time order) ``time`` (s),
    ``x``, ``y``, ``z`` (km) and ``n_picks``; per assignment (grouped by
    event) ``assignment_event``, ``assignment_pick`` (pick row) and
    ``assignment_residual`` (s, observed minus predicted). A pick belongs to
    at most a few events (``max_pick_overlap``), usually one.
    """
    f, i = np.float64, np.int64
    extra = {} if _debug_input_addresses is None else {"_debug_input_addresses": True}
    return _po.associate(
        as_1d(station_x, f, "station_x"),
        as_1d(station_y, f, "station_y"),
        as_1d(station_z, f, "station_z"),
        as_1d(pick_time, f, "pick_time"),
        as_1d(pick_station, i, "pick_station"),
        as_1d(pick_phase, i, "pick_phase"),
        model=model,
        location_model=location_model,
        xlim=tuple(map(float, xlim)),
        ylim=tuple(map(float, ylim)),
        zlim=tuple(map(float, zlim)),
        time_before=float(time_before),
        station_p_residual=as_1d(station_p_residual, f, "station_p_residual"),
        station_s_residual=as_1d(station_s_residual, f, "station_s_residual"),
        **extra,
        **_settings(params, "associate_arrays"),
    )


def _is_table_file(path: Path) -> bool:
    """Whether ``path`` is a file that starts like a PyOcto travel-time table
    (:meth:`TravelTimeTable.read`: two node counts of at least 2 and a
    positive finite spacing, and long enough for both tables)."""
    if not path.is_file():
        return False
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) < 16:
        return False
    nx, nz, delta = struct.unpack("<iid", head)
    return (
        nx >= 2
        and nz >= 2
        and math.isfinite(delta)
        and delta > 0
        and path.stat().st_size >= 16 + 16 * nx * nz
    )


def model_file(model):
    """
    A model given as a path: a velocity model file read with
    :func:`aseis.io.as_velocity_model` (a 1D model; a 3D one refused), a
    PyOcto table file or a directory of station tables kept as the path;
    anything else as given.
    """
    if not isinstance(model, str | os.PathLike):
        return model
    path = Path(model)
    if _is_table_file(path):
        return model
    if path.is_dir():
        try:
            aio.detect_format(path, "velocity_model")
        except aio.FormatError:
            return model  # a directory of station tables
    try:
        return aio.as_velocity_model(
            model, program="PyOcto", only_1d=_THREE_D_ALTERNATIVE
        )
    except aio.FormatError as e:
        raise aio.FormatError(f"{e}; nor is it a PyOcto travel-time table") from e


def resolve_model(
    model,
    station_ids: Sequence[str] | None = None,
    *,
    tolerance: float | None = None,
    association_cutoff_distance: float | None = None,
    location_cutoff_distance: float | None = None,
    table_spacing: float | None = None,
    solver: str | None = None,
    xdist: float | None = None,
    zdist: float | None = None,
) -> TravelTimeModel:
    """
    A :data:`TravelTimeModel` of ``model``: one as is; a PyOcto-style model
    object (``VelocityModel0D``, ``VelocityModel1D``,
    ``StationSpecificVelocityModel1D``) for the stations ``station_ids``;
    a pair of P and S velocities (km/s, homogeneous); a
    :data:`TravelTimeTable`; a table file or a directory of station tables
    (path); or a 1D aseis velocity model (a Dataset,
    :func:`aseis.core.velocity.layered_model`, or the path of a model file
    that :func:`aseis.io.as_velocity_model` reads) or a DataFrame with depth,
    vp and vs, whose table (``table_spacing`` km, ``solver``) covers
    ``xdist`` and ``zdist`` km. The other settings are those of
    :data:`DEFAULTS` (``None`` takes the default).
    """
    model = model_file(model)
    if isinstance(model, TravelTimeModel):
        return model
    if not isinstance(model, xr.Dataset) and hasattr(model, "to_model"):
        return model.to_model(station_ids)
    tol = float(DEFAULTS.value("tolerance", tolerance))
    cutoffs = {
        "association_cutoff_distance": association_cutoff_distance,
        "location_cutoff_distance": location_cutoff_distance,
    }
    cutoffs = {k: float(v) for k, v in cutoffs.items() if v is not None}
    if isinstance(model, tuple | list) and len(model) == 2:
        vp, vs = (float(v) for v in model)
        return TravelTimeModel.homogeneous(vp, vs, tol, **cutoffs)
    if isinstance(model, str | Path):
        if Path(model).is_dir():
            cut = cutoffs.get("association_cutoff_distance")
            return StationSpecificVelocityModel1D(model, tol, cut).to_model(station_ids)
        model = TravelTimeTable.read(str(model))
    surface = {}
    if isinstance(model, xr.Dataset | pd.DataFrame):
        if isinstance(model, xr.Dataset):
            require_1d(model, "PyOcto", _THREE_D_ALTERNATIVE)
            model = check_layered_model(model)
        if xdist is None or zdist is None:
            raise ValueError("a table from a velocity model needs xdist and zdist")
        if isinstance(model, xr.Dataset):
            surface = {
                "surface_p_velocity": float(velocity_at(model, 0.0, "P")),
                "surface_s_velocity": float(velocity_at(model, 0.0, "S")),
            }
        model = travel_time_table(
            model,
            delta=float(DEFAULTS.value("table_spacing", table_spacing)),
            xdist=xdist,
            zdist=zdist,
            solver=DEFAULTS.value("solver", solver),
        )
    if isinstance(model, TravelTimeTable):
        return TravelTimeModel.table(model, tol, **cutoffs, **surface)
    raise TypeError(
        "model must be a TravelTimeModel, a PyOcto model, a (vp, vs) pair, a "
        "TravelTimeTable, a table file or directory, a 1D aseis velocity model "
        f"(xarray.Dataset) or a velocity DataFrame, not {type(model).__name__}"
    )


def table_extent(sx, sy, xlim, ylim, zlim, margin: float) -> tuple[float, float]:
    """
    The epicentral distance and depth (km) a travel-time table needs: from
    every station to the farthest corner of the search area, and to the
    bottom of the search volume, each plus ``margin``.
    """
    sx, sy = np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)
    dx = np.maximum(np.abs(sx - xlim[0]), np.abs(sx - xlim[1]))
    dy = np.maximum(np.abs(sy - ylim[0]), np.abs(sy - ylim[1]))
    return float(np.hypot(dx, dy).max()) + margin, float(zlim[1]) + margin


EVENT_COLUMNS = ["idx", "time", "x", "y", "z", "picks"]


def _frames(out: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The events and assignments of a binding result, as PyOcto's
    ``_parse_events`` makes them."""
    events = pd.DataFrame(
        {
            "idx": np.arange(len(out["time"])),
            "time": out["time"],
            "x": out["x"],
            "y": out["y"],
            "z": out["z"],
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


def pick_codes(picks: pd.DataFrame, station_ids) -> tuple[np.ndarray, np.ndarray]:
    """
    Station rows and phase codes (0 P, 1 S) of a PyOcto pick table:
    ``station`` ids of ``station_ids`` and ``phase`` strings whose first
    character is ``"P"`` or ``"S"`` (as PyOcto reads them). Picks at
    unknown stations (:class:`MissingStationWarning`) or of other phases
    (:class:`PickSkippedWarning`) get station -1, which leaves them out.
    """
    index = pd.Index(list(station_ids))
    if index.has_duplicates:
        dup = sorted(set(index[index.duplicated()].astype(str)))
        raise ValueError(f"station ids must be unique; repeated: {dup}")
    station = index.get_indexer(picks["station"].astype(str))
    first = picks["phase"].astype(str).str[:1].to_numpy()
    phase = np.select([first == "P", first == "S"], [0, 1], -1)
    aw.warn_events(
        MissingStationWarning,
        "without station information left out",
        picks["station"][station < 0].astype(str),
        noun="station(s) with picks",
    )
    other = picks["phase"][(phase < 0) & (station >= 0)].astype(str)
    aw.warn_events(
        PickSkippedWarning,
        "not P or S left out",
        other,
        noun="pick(s) of phase(s)",
        count=len(other),
    )
    station = np.where(phase < 0, -1, station).astype(np.int64)
    return station, np.maximum(phase, 0).astype(np.int64)


def run_df(
    picks: pd.DataFrame,
    stations: pd.DataFrame,
    model: TravelTimeModel,
    location_model: TravelTimeModel | None,
    settings: Mapping,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    PyOcto's events and bare assignments (event_idx, pick_idx: the row of
    ``picks``, residual) of PyOcto tables, with resolved models;
    ``settings`` are those of :func:`associate_arrays` with the limits.
    """
    require_columns(stations, ("id", "x", "y", "z"), "stations")
    require_columns(picks, ("station", "phase", "time"), "picks")
    station, phase = pick_codes(picks, stations["id"].astype(str))
    residuals = {
        f"station_{p}_residual": np.nan_to_num(
            stations[f"{p}_residual"].to_numpy(dtype=np.float64), nan=0.0
        )
        for p in "ps"
        if f"{p}_residual" in stations.columns
    }
    out = associate_arrays(
        stations["x"].to_numpy(dtype=np.float64),
        stations["y"].to_numpy(dtype=np.float64),
        stations["z"].to_numpy(dtype=np.float64),
        picks["time"].to_numpy(dtype=np.float64),
        station,
        phase,
        model=model,
        location_model=location_model,
        **residuals,
        **settings,
    )
    return _frames(out)


#: Settings of :func:`resolve_model` (``table_spacing`` and ``solver`` too).
_MODEL_SETTINGS = (
    "tolerance",
    "association_cutoff_distance",
    "location_cutoff_distance",
    "table_spacing",
    "solver",
)


def associate_tables(
    picks: pd.DataFrame,
    stations: pd.DataFrame,
    velocity_model,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    zlim: tuple[float, float],
    time_before: float,
    location_model=None,
    **params,
):
    """
    Associate a PyOcto pick table with a PyOcto station table, returning
    PyOcto's ``(events, assignments)``.

    ``picks`` has columns station (an id of ``stations``), phase (``"P"`` or
    ``"S"``, by its first character) and time (s, any epoch); its columns
    are carried into the assignments. ``stations`` has id, x, y, z (km; z
    is minus the elevation in km) and optionally p_residual and s_residual
    (s; NaN is 0). Picks at unknown stations or of other phases are left
    out with a warning. ``velocity_model`` (the association model) and
    ``location_model`` (default ``velocity_model``) are anything
    :func:`resolve_model` takes, which also takes
    ``tolerance``, the cutoffs, ``table_spacing`` and ``solver`` from
    ``params``; the other arguments and ``params`` are those of
    :func:`associate_arrays`.

    Returns ``events`` (idx, time, x, y, z, picks: the number of picks) and
    ``assignments`` (event_idx, pick_idx: the row of ``picks``, residual,
    and the columns of ``picks``). :func:`associate_arrays` gives the raw
    arrays.
    """
    model_kw = {k: params.pop(k) for k in _MODEL_SETTINGS if k in params}
    # Bad values fail before the picks are read.
    _po.check_params(**_settings(params, "associate_tables"))
    velocity_model, location_model = map(model_file, (velocity_model, location_model))
    require_columns(stations, ("id", "x", "y", "z"), "stations")
    ids = stations["id"].astype(str).tolist()
    xdist, zdist = table_extent(
        stations["x"],
        stations["y"],
        xlim,
        ylim,
        zlim,
        2 * float(DEFAULTS.value("padding", None)),
    )
    assoc = resolve_model(velocity_model, ids, xdist=xdist, zdist=zdist, **model_kw)
    loc = (
        None
        if location_model is None
        else resolve_model(location_model, ids, xdist=xdist, zdist=zdist, **model_kw)
    )

    limits = {"xlim": xlim, "ylim": ylim, "zlim": zlim, "time_before": time_before}
    events, assignments = run_df(picks, stations, assoc, loc, limits | params)
    return events, merge_picks(assignments, picks)


def merge_picks(assignments: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """The assignments followed by the columns of their pick rows (a pick
    of two events twice, also from picks that forbid duplicate labels)."""
    rows = picks.set_flags(allows_duplicate_labels=True)
    rows = rows.iloc[assignments["pick_idx"].to_numpy()].reset_index(drop=True)
    return pd.concat([assignments.reset_index(drop=True), rows], axis=1)


# ------------------------------------------------------------------ catalog


def station_projection(latitude, longitude) -> Projection:
    """
    A transverse Mercator projection (WGS84, km) centred on the middle of
    the given coordinates, across the antimeridian when they span more
    than 180 degrees of longitude (PyOcto's ``get_crs``).
    """
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    lon0, lon1 = lon.min(), lon.max()
    if lon1 - lon0 > 180:
        lon0 = lon[lon > 0].min()
        lon1 = lon[lon < 0].max() + 360
    centre = float(wrap_longitude((lon0 + lon1) / 2))
    return Projection.from_proj("tmerc", "WGS84", (lat.min() + lat.max()) / 2, centre)


def _station_keys(picks: pd.DataFrame) -> pd.Series:
    return picks["network"] + "." + picks["station"] + "." + picks["location"]


def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model,
    *,
    location_model=None,
    projection: Projection | str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    zlim: tuple[float, float] | None = None,
    padding: float | None = None,
    time_before: float | None = None,
    tolerance: float | None = None,
    association_cutoff_distance: float | None = None,
    location_cutoff_distance: float | None = None,
    table_spacing: float | None = None,
    solver: str | None = None,
    **params,
) -> T.EventTables:
    """
    Associate unassociated picks into events with the PyOcto port.

    Parameters
    ----------
    picks
        A pick table: network, station, location, channel, phase_hint and
        time (``datetime64``, ``UTCDateTime``, or seconds since 1970)
        columns, as the picks table of :class:`aseis.core.tables.EventTables`
        or ``obsplus.picks_to_df``; other pick columns of that table (e.g.
        ``resource_id``, ``time_errors``-style uncertainties, evaluation
        mode) are kept, extra columns (e.g. ``probability``) are ignored.
        P and S picks (by :func:`aseis.core.select.phase_kind`: ``Pg``, ``Sn``
        ... count) are associated; others are left out with a
        :class:`PickSkippedWarning`.
    stations
        An ObsPy Inventory or a station DataFrame
        (:func:`aseis.core.stations.channel_table`). A station of the
        associator is a network, station and location code, at the
        coordinates of its first picked channel (by channel, else the
        station's first channel); picks without coordinates are left out
        with a :class:`MissingStationWarning`.
    velocity_model
        The association model: a 1D aseis model (a Dataset,
        :func:`aseis.core.velocity.layered_model`; a travel-time table is
        built with aseis's eikonal ``solver``, ``table_spacing`` km, covering
        the search volume; stations are moved to sea level at the model's
        surface velocities), a ``(vp, vs)`` pair of velocities (km/s), a
        PyOcto table file or directory of station tables, the path of a 1D
        model file (:func:`aseis.io.as_velocity_model`: a CSV table, ...),
        or anything :func:`resolve_model` takes.
    location_model
        The model that locates the events (default ``velocity_model``), of
        the same kinds.
    projection
        The map projection (km) of the search; default a transverse
        Mercator projection centred on the picked stations
        (:func:`station_projection`).
    xlim, ylim, zlim
        The search volume (km; zlim below sea level). xlim and ylim default
        to the projected stations' extent plus ``padding`` km on each side.
    padding
        Margin (km) of the default xlim and ylim and of the travel-time
        tables beyond the search volume.
    time_before
        Overlap of the time slices (s); default the longest travel time of
        the location model from the search volume to a station, plus the
        tolerance.
    tolerance, association_cutoff_distance, location_cutoff_distance
        For models given as velocities, tables or files (see
        :data:`DEFAULTS`).
    table_spacing, solver
        Node spacing (km) of the travel-time tables built from a 1D
        velocity model, and the eikonal solver
        that builds them (see :data:`DEFAULTS`).
    **params
        The association settings of :func:`associate_arrays` (PyOcto's
        names; ``None`` takes the value of :data:`DEFAULTS`).

    Returns
    -------
    Event tables (:class:`aseis.core.tables.EventTables`) with one event per
    associated event: a preferred origin (PyOcto's location: time,
    latitude, longitude, depth in m below sea level; method
    ``smi:local/aseis/method/pyocto``, automatic), the event's picks and
    their arrivals (time residual, epicentral distance in degrees and
    azimuth). It is what :func:`aseis.hypoinverse.locate`,
    :func:`aseis.nonlinloc.locate`, :func:`aseis.growclust.relocate` and
    :func:`aseis.hypodd.relocate` take, and :func:`aseis.core.to_obspy` and
    :func:`aseis.core.to_pydantic` convert. Events are ordered by time.
    :func:`associate_arrays` gives the raw arrays.
    """
    # Bad values fail before the picks are read.
    _po.check_params(**_settings(params, "associate"))
    velocity_model, location_model = map(model_file, (velocity_model, location_model))
    require_columns(
        picks,
        ("network", "station", "location", "channel", "phase_hint", "time"),
        "picks",
    )
    picks = picks.reset_index(drop=True)
    for col in ("network", "station", "location", "channel"):
        picks[col] = picks[col].astype(object).where(picks[col].notna(), "").astype(str)
    kind = phase_kind(picks["phase_hint"])
    ns = to_datetime64(picks["time"])
    ok = (kind != "") & ~np.isnat(ns)
    aw.warn_events(
        PickSkippedWarning,
        "not P or S, or without a time, left out",
        picks["phase_hint"][~ok].astype(str),
        noun="pick(s)",
        count=int((~ok).sum()),
    )
    joined = join_stations(picks, stations, how="left")
    has_coords = joined["latitude"].notna().to_numpy()
    aw.warn_events(
        MissingStationWarning,
        "without coordinates left out",
        (picks["network"] + "." + picks["station"])[ok & ~has_coords],
        noun="station(s) with picks",
    )
    use = ok & has_coords
    keys = _station_keys(picks)
    first = joined[use].assign(key=keys[use]).drop_duplicates("key")
    ids = first["key"].tolist()
    if len(ids) == 0:
        return T.EventTables()
    projection = as_projection(projection) or station_projection(
        first["latitude"], first["longitude"]
    )
    sx, sy = projection.to_xy(
        first["latitude"].to_numpy(dtype=float),
        first["longitude"].to_numpy(dtype=float),
    )
    sz = -(
        first["elevation"].to_numpy(dtype=float) - first["depth"].to_numpy(dtype=float)
    )
    sz = sz / 1000.0
    pad = float(DEFAULTS.value("padding", padding))
    xlim = xlim or (float(sx.min()) - pad, float(sx.max()) + pad)
    ylim = ylim or (float(sy.min()) - pad, float(sy.max()) + pad)
    zlim = tuple(DEFAULTS.value("zlim", zlim))
    xdist, zdist = table_extent(sx, sy, xlim, ylim, zlim, 2 * pad)

    def resolve(m) -> TravelTimeModel:
        return resolve_model(
            m,
            ids,
            tolerance=tolerance,
            association_cutoff_distance=association_cutoff_distance,
            location_cutoff_distance=location_cutoff_distance,
            table_spacing=table_spacing,
            solver=solver,
            xdist=xdist,
            zdist=zdist,
        )

    assoc = resolve(velocity_model)
    loc = assoc if location_model is None else resolve(location_model)
    if time_before is None:
        time_before = _time_before(loc, sx, sy, sz, xlim, ylim, zlim)
        time_before += float(DEFAULTS.value("tolerance", tolerance))
    reference = ns[use].min()
    seconds = seconds_since(ns, reference)
    station = pd.Index(ids).get_indexer(keys).astype(np.int64)
    station[~use] = -1
    phase = np.where(kind == "S", 1, 0).astype(np.int64)
    out = associate_arrays(
        sx,
        sy,
        sz,
        np.where(use, seconds, 0.0),
        station,
        phase,
        model=assoc,
        location_model=loc,
        xlim=xlim,
        ylim=ylim,
        zlim=zlim,
        time_before=time_before,
        **params,
    )
    return _tables(out, picks, ns, reference, projection, kind, joined, station)


def _time_before(model, sx, sy, sz, xlim, ylim, zlim) -> float:
    """The longest S travel time of ``model`` to a station from points of
    the search volume (a 9 x 9 x 5 grid, which also finds points within
    cutoff distances; P where S is not defined)."""
    best = np.nan
    grid = np.meshgrid(
        np.linspace(*xlim, 9), np.linspace(*ylim, 9), np.linspace(*zlim, 5)
    )
    cx, cy, cz = (np.ascontiguousarray(g.ravel(), dtype=float) for g in grid)
    for i in range(len(sx)):
        for phase in ("S", "P"):
            tt = model.travel_time(
                cx,
                cy,
                cz,
                phase,
                float(sx[i]),
                float(sy[i]),
                float(sz[i]),
                station=i if model.kind == "station_tables" else 0,
            )
            if np.isfinite(tt).any():
                best = np.nanmax([best, np.nanmax(tt)])
                break
    if not np.isfinite(best):
        raise ValueError(
            "the model has no travel times from the search volume to the stations; "
            "give time_before"
        )
    return float(best)


def _tables(
    out, picks, ns, reference, projection, kind, joined, station
) -> T.EventTables:
    """The event tables of the associated events (``station``: the station
    index of each pick)."""
    n = len(out["time"])
    lat, lon = projection.to_latlon(out["x"], out["y"])
    lon = wrap_longitude(lon)
    rows = out["assignment_pick"]
    ev = out["assignment_event"]
    # distinct stations per event
    pairs = pd.DataFrame({"event": ev, "station": station[rows]}).drop_duplicates()
    n_stations = np.bincount(pairs["event"].to_numpy(), minlength=n)
    origins = T.new_rows(
        "origins",
        "pyocto",
        time=from_seconds(out["time"], reference),
        latitude=lat,
        longitude=lon,
        depth=out["z"] * 1000.0,
        evaluation_mode=["automatic"] * n,
        associated_phase_count=out["n_picks"].astype(float),
        used_phase_count=out["n_picks"].astype(float),
        associated_station_count=np.asarray(n_stations, dtype=float),
    )
    dist_m, az, _ = gps2dist_azimuth(
        np.asarray(lat)[ev],
        np.asarray(lon)[ev],
        joined["latitude"].to_numpy(dtype=float)[rows],
        joined["longitude"].to_numpy(dtype=float)[rows],
    )
    return T.new_events(
        "pyocto",
        origins,
        picks.assign(time=ns),
        arrival_origin=ev,
        arrival_pick=rows,
        phase=kind[rows],
        time_residual=out["assignment_residual"],
        distance=kilometers2degrees(np.asarray(dist_m) / 1000.0),
        azimuth=np.asarray(az, dtype=float),
    )
