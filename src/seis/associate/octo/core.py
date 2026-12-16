"""Phase association with Octo."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

import seis.io as aio
from seis._seis import octo as _po
from seis.associate.octo._warnings import (
    MissingStationWarning,
    PickSkippedWarning,
)
from seis.associate.octo.models import (
    _THREE_D_ALTERNATIVE,
    TravelTimeModel,
    TravelTimeTable,
    table_of,
)
from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._checks import as_1d, require_columns
from seis.core._params import Defaults, reject_unknown
from seis.core.geo import gps2dist_azimuth, metres_to_degrees, wrap_longitude
from seis.core.proj import Projection, as_projection
from seis.core.select import PHASE_CODES, join_stations, phase_kind
from seis.core.stations import (
    StationsLike,
    receiver_elevation,
    warn_split_positions,
)
from seis.core.times import from_seconds, seconds_since, to_datetime64
from seis.core.velocity import check_layered_model, require_1d, velocity_at

#: Settings of the association, from the Rust binding, and of the
#: catalog interface `associate()` (read-only; ``dict(DEFAULTS)`` is a
#: mutable copy), in SI units (``min_node_size`` and
#: ``min_node_size_location`` m, a second counting as 5000 m).
#: ``tolerance`` (s), ``association_cutoff_distance`` and
#: ``location_cutoff_distance`` (m, None for none) configure models given
#: as velocities, tables or files; ``table_spacing`` (m) and ``solver``
#: the tables built from 1D velocity models; ``zlim`` (m below sea level)
#: and ``padding`` (m around the stations) the search volume of
#: `associate()`; ``time_before`` None is computed from the model.
DEFAULTS = Defaults(
    dict(_po.DEFAULTS)
    | {
        "tolerance": 2.0,
        "association_cutoff_distance": None,
        "location_cutoff_distance": None,
        "table_spacing": 1000.0,
        "solver": "plfd",
        "zlim": (0.0, 50000.0),
        "padding": 20000.0,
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
    _km: bool = False,
    **params,
) -> dict[str, np.ndarray]:
    """
    Associate picks into events from arrays.

    Stations are rows of the ``station_*`` arrays and picks rows of the
    ``pick_*`` arrays. Arrays of the right dtype (float64, int64) are used
    without copying.

    Parameters
    ----------
    station_x, station_y : array_like of float
        Station coordinates (m, in a local projection).
    station_z : array_like of float
        Station depth (m below the datum, i.e. minus the elevation).
    pick_time : array_like of float
        Pick times (s, any epoch).
    pick_station : array_like of int
        The station row of each pick, or -1 to leave the pick out.
    pick_phase : array_like of int
        The phase of each pick: 0 for P, 1 for S.
    model : TravelTimeModel
        The association model.
    xlim, ylim, zlim : tuple of float
        The search volume (m).
    time_before : float
        The overlap of the time slices (s, at least the longest travel time
        through the network).
    location_model : TravelTimeModel, optional
        The location model (default ``model``).
    station_p_residual, station_s_residual : array_like of float, optional
        P and S station residuals (s, added to the predicted travel times;
        default 0).
    **params
        The association settings (``None`` takes the value of `DEFAULTS`;
        PyOcto's names and meanings, lengths in m): ``time_slicing``,
        ``min_node_size``, ``min_node_size_location``, ``pick_match_tolerance``,
        ``min_interevent_time``, ``exponential_edt``, ``edt_pick_std``,
        ``max_pick_overlap``, ``n_picks``, ``n_p_picks``, ``n_s_picks``,
        ``n_p_and_s_picks``, ``refinement_iterations``,
        ``queue_memory_protection_dfs_size``, ``location_split_depth``,
        ``location_split_return``, ``min_pick_fraction`` and
        ``legacy_pyocto`` (reproduce PyOcto 0.2.2's results exactly; see the
        crate's PORTING.md).

    Returns
    -------
    dict of numpy.ndarray
        Columns per event (in time order): ``time`` (s), ``x``, ``y``, ``z``
        (m) and ``n_picks``; per assignment (grouped by event):
        ``assignment_event``, ``assignment_pick`` (pick row) and
        ``assignment_residual`` (s, observed minus predicted). A pick belongs
        to at most a few events (``max_pick_overlap``), usually one.

    Raises
    ------
    TypeError
        If ``params`` holds an unknown setting.
    """
    f, i = np.float64, np.int64
    extra = {} if _debug_input_addresses is None else {"_debug_input_addresses": True}
    if _km:  # PyOcto's km, from seis.associate.octo.compat only (see the binding)
        extra["_km"] = True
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


#: Where PyOcto's own table files go instead of a model path.
_TABLE_FILES = (
    "a path is a velocity model file; read a PyOcto travel-time table with "
    "seis.associate.octo.TravelTimeTable.read(path), and give a directory of station "
    "tables as seis.associate.octo.StationSpecificVelocityModel1D(path, tolerance)"
)


def model_file(model):
    """
    A model given as a path read as a velocity model file with
    `seis.io.as_velocity_model()` (a 1D model; a 3D one refused);
    anything else as given.
    """
    if not isinstance(model, str | os.PathLike):
        return model
    try:
        return aio.as_velocity_model(
            model, program="Octo", only_1d=_THREE_D_ALTERNATIVE
        )
    except aio.FormatError as e:
        raise aio.FormatError(f"{e}; {_TABLE_FILES}") from e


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
    Convert a model of any supported kind to a `TravelTimeModel`.

    Parameters
    ----------
    model : object
        A `TravelTimeModel` (returned as is); a PyOcto-style model object
        (``VelocityModel0D``, ``VelocityModel1D``,
        ``StationSpecificVelocityModel1D``, in PyOcto's km, the last for a
        directory of station tables); a pair of P and S velocities (m/s,
        homogeneous); a `TravelTimeTable` (``TravelTimeTable.read(path)``
        of a table file); or a 1D seis velocity model (a Dataset,
        `seis.core.velocity.layered_model()`, or the path of a model file
        that `seis.io.as_velocity_model()` reads: a path is always a
        velocity model) or a DataFrame with depth (m), vp and vs (m/s),
        whose table is built. A built table starts at the model's top, or at sea level
        if the model starts below it; the stations are moved to that depth
        (the table's ``datum``) at the model's velocities there (a Dataset)
        or PyOcto's 5300 and 3100 m/s (a DataFrame).
    station_ids : sequence of str, optional
        The stations, in station order, of a station-specific model.
    tolerance : float, optional
        Tolerance of the arrival windows (s), see `DEFAULTS`.
    association_cutoff_distance : float, optional
        Cutoff distance (m) of the association, for models given as
        velocities, velocity models or tables (a `TravelTimeModel` or a
        PyOcto model object carries its own and refuses this); see
        `DEFAULTS`.
    location_cutoff_distance : float, optional
        Cutoff distance (m) of the location, as ``association_cutoff_distance``;
        see `DEFAULTS`.
    table_spacing : float, optional
        Node spacing (m) of a table built from a velocity model, see
        `DEFAULTS`.
    solver : str, optional
        The eikonal solver of a table built from a velocity model, see
        `DEFAULTS`.
    xdist : float, optional
        Epicentral distance (m) a table built from a velocity model
        covers; required for one.
    zdist : float, optional
        Depth (m below sea level) down to which a table built from a
        velocity model reaches; required for one.

    Returns
    -------
    TravelTimeModel
        The model. Settings left ``None`` take the value of `DEFAULTS`.

    Raises
    ------
    TypeError
        If ``model`` is of none of these kinds.
    ValueError
        If a table is to be built from a velocity model without ``xdist``
        and ``zdist``, the velocity model is not 1D, or cutoffs come with a
        `TravelTimeModel` or a PyOcto model object.
    """
    model = model_file(model)
    cutoffs = {
        "association_cutoff_distance": association_cutoff_distance,
        "location_cutoff_distance": location_cutoff_distance,
    }
    cutoffs = {k: float(v) for k, v in cutoffs.items() if v is not None}
    own = isinstance(model, TravelTimeModel) or (
        not isinstance(model, xr.Dataset) and hasattr(model, "to_model")
    )
    if own and cutoffs:
        raise ValueError(
            f"{' and '.join(cutoffs)}: a {type(model).__name__} carries its own "
            "cutoffs; give them to it (PyOcto's model classes take km)"
        )
    if isinstance(model, TravelTimeModel):
        return model
    if not isinstance(model, xr.Dataset) and hasattr(model, "to_model"):
        return model.to_model(station_ids)
    tol = float(DEFAULTS.value("tolerance", tolerance))
    if isinstance(model, tuple | list) and len(model) == 2:
        vp, vs = (float(v) for v in model)
        return TravelTimeModel.homogeneous(vp, vs, tol, **cutoffs)
    surface = {}
    if isinstance(model, xr.Dataset | pd.DataFrame):
        if isinstance(model, xr.Dataset):
            require_1d(model, "Octo", _THREE_D_ALTERNATIVE)
            model = check_layered_model(model)
        if xdist is None or zdist is None:
            raise ValueError("a table from a velocity model needs xdist and zdist")
        datum = min(_model_top(model), 0.0)
        surface = {"datum": datum}
        if isinstance(model, xr.Dataset):
            surface |= {
                "surface_p_velocity": float(velocity_at(model, datum, "P")),
                "surface_s_velocity": float(velocity_at(model, datum, "S")),
            }
        model = table_of(
            model,
            float(DEFAULTS.value("table_spacing", table_spacing)),
            xdist,
            zdist - datum,
            solver=DEFAULTS.value("solver", solver),
            shift=-datum,
        )
    if isinstance(model, TravelTimeTable):
        return TravelTimeModel.table(model, tol, **cutoffs, **surface)
    raise TypeError(
        "model must be a TravelTimeModel, a PyOcto model, a (vp, vs) pair, a "
        "TravelTimeTable, a 1D seis velocity model (xarray.Dataset or its file) "
        f"or a velocity DataFrame, not {type(model).__name__}"
    )


def _model_top(model: xr.Dataset | pd.DataFrame) -> float:
    """The depth (m) of the top of a 1D Dataset or a velocity DataFrame
    (its first row; ``table_of`` checks the columns)."""
    depth = np.asarray(model["depth"], dtype=float) if "depth" in model else []
    return float(depth[0]) if len(depth) else 0.0


def _check_search_depths(
    model: TravelTimeModel, zlim, station_z, name: str = "model", used=None
) -> None:
    """
    Refuse a search the travel times of a table model cannot serve.

    A table model (``kind == "table"``) has no travel times above its top
    (its ``datum``), and it moves every station vertically to its top: a
    station below the top gets a negative correction, which is wrong (even
    a negative travel time) for sources above the station. PyOcto accepts
    that approximation below sea level (stations in boreholes), which is
    kept; a search above sea level that reaches above such a station is
    refused. A station-specific model (``kind == "station_tables"``) has
    no travel times to a station from sources above its own table's top,
    ``z_padding_thickness`` above the station; PyOcto searches there
    silently (NaN travel times), which is refused.

    Parameters
    ----------
    model : TravelTimeModel
        A resolved model; homogeneous models are not checked.
    zlim : tuple of float
        The search volume's depths (m below sea level).
    station_z : array_like of float
        The stations' depths (m below sea level).
    name : str, default "model"
        The model's name in the message.
    used : array_like of bool, optional
        The stations with picks (default all): a station without picks
        needs no travel times.

    Raises
    ------
    ValueError
        If ``zlim[0]`` is above the table's top (above a station's table's
        top, for a station-specific model), or above sea level and above a
        station that is below the table's top.
    """
    sz = np.asarray(station_z, dtype=float)
    used = np.ones(len(sz), bool) if used is None else np.asarray(used, bool)
    if model.kind == "station_tables":
        _check_station_tables(model, float(zlim[0]), sz, used, name)
        return
    if model.kind != "table":
        return
    top, z0 = model.datum, float(zlim[0])
    if z0 < top:
        raise ValueError(
            f"zlim[0] = {z0} m is above the top of the {name}'s travel-time table "
            f"({top} m below sea level), which has no travel times from sources "
            "above it: raise zlim[0], or give a velocity model that starts at or "
            "above it (a table built from a 1D model starts at the model's top, or "
            "at sea level)"
        )
    below = sz[used & (sz > top) & (z0 < np.minimum(sz, 0.0))]
    if len(below):
        deepest = float(below.max())
        raise ValueError(
            f"zlim[0] = {z0} m reaches above {len(below)} station(s) below the top "
            f"of the {name}'s travel-time table ({top} m below sea level), the "
            f"deepest at {deepest} m: one table moves the stations to its top, "
            "which gives wrong travel times from sources above a station below it; "
            f"set zlim[0] to at least {min(deepest, 0.0)} m, or give one table per "
            "station (StationSpecificVelocityModel1D)"
        )


def _check_station_tables(
    model: TravelTimeModel, z0: float, sz: np.ndarray, used: np.ndarray, name: str
) -> None:
    """`_check_search_depths()` of a station-specific model: refuse a
    search top ``z0`` above the table of any ``used`` station (a model
    without a table per station is left to the associator's own error)."""
    pad = model.z_padding_thickness
    if len(pad) != len(sz):
        return
    top = np.where(used, sz - pad, -np.inf)
    short = top > z0
    if not short.any():
        return
    worst = int(np.argmax(top))
    raise ValueError(
        f"zlim[0] = {z0} m is above the top of the {name}'s travel-time tables of "
        f"{int(short.sum())} station(s), which have no travel times from sources "
        f"above them; the deepest top is {float(top[worst])} m below sea level (a "
        f"station at {float(sz[worst])} m with {float(pad[worst])} m of padding): "
        f"raise zlim[0] to at least {float(top[worst])} m, or rebuild the tables "
        "with a z_padding_thickness of at least "
        f"{float((sz - z0)[used].max()) / 1000.0} km "
        "(StationSpecificVelocityModel1D.create_model, in PyOcto's km)"
    )


def table_extent(sx, sy, xlim, ylim, zlim, margin: float) -> tuple[float, float]:
    """
    The epicentral distance and depth a travel-time table needs (in the
    units of the arguments).

    Parameters
    ----------
    sx, sy : array_like of float
        Station coordinates.
    xlim, ylim, zlim : tuple of float
        The search volume.
    margin : float
        Added to both.

    Returns
    -------
    xdist : float
        Distance from every station to the farthest corner of the search
        area, plus ``margin``.
    zdist : float
        Depth (below sea level) of the bottom of the search volume, plus
        ``margin``.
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
    Station rows and phase codes (0 P, 1 S) of a PyOcto pick table.

    Parameters
    ----------
    picks : pandas.DataFrame
        PyOcto picks: ``station`` ids of ``station_ids`` and ``phase``
        strings whose first character is ``"P"`` or ``"S"`` (as PyOcto reads
        them).
    station_ids : sequence of str
        The station ids, in station order; unique.

    Returns
    -------
    station : numpy.ndarray
        The station row of each pick (int64); -1, which leaves the pick
        out, at unknown stations or for other phases.
    phase : numpy.ndarray
        The phase code of each pick (int64).

    Raises
    ------
    ValueError
        If ``station_ids`` repeats an id.

    Warns
    -----
    MissingStationWarning
        For picks at unknown stations.
    PickSkippedWarning
        For picks of other phases.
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
    *,
    km: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Associate PyOcto tables with resolved models.

    Parameters
    ----------
    picks : pandas.DataFrame
        PyOcto picks: columns station, phase and time (s).
    stations : pandas.DataFrame
        PyOcto stations: columns id, x, y, z (m) and optionally p_residual
        and s_residual (s; NaN is 0).
    model : TravelTimeModel
        The association model.
    location_model : TravelTimeModel or None
        The location model (None for ``model``).
    settings : Mapping
        The settings of `associate_arrays()` with the limits (``xlim``,
        ``ylim``, ``zlim``, ``time_before``).
    km : bool, default False
        Stations, limits, settings and events in PyOcto's km instead (the
        compatibility layer, `seis.associate.octo.compat`).

    Returns
    -------
    events : pandas.DataFrame
        PyOcto's events: idx, time, x, y, z (m, or km) and picks.
    assignments : pandas.DataFrame
        Bare assignments: event_idx, pick_idx (the row of ``picks``) and
        residual.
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
        _km=km,
        **residuals,
        **settings,
    )
    return _frames(out)


#: Settings of `resolve_model()` (``table_spacing`` and ``solver`` too).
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
    Associate a PyOcto pick table with a PyOcto station table, in metres.

    Picks at unknown stations or of other phases are left out with a
    warning.

    Parameters
    ----------
    picks : pandas.DataFrame
        Columns station (an id of ``stations``), phase (``"P"`` or ``"S"``,
        by its first character) and time (s, any epoch); its columns are
        carried into the assignments.
    stations : pandas.DataFrame
        Columns id, x, y, z (m; z is minus the elevation) and optionally
        p_residual and s_residual (s; NaN is 0). (PyOcto's own tables, in
        km, are associated by `OctoAssociator`.)
    velocity_model : object
        The association model: anything `resolve_model()` takes.
    xlim, ylim, zlim : tuple of float
        The search volume (m), as for `associate_arrays()`; zlim must not
        reach above the top of a table model or of the table of a station
        with picks of a station-specific model.
    time_before : float
        The overlap of the time slices (s), as for `associate_arrays()`.
    location_model : object, optional
        The location model (default ``velocity_model``), of the same kinds.
    **params
        ``tolerance``, the cutoffs, ``table_spacing`` and ``solver``, passed
        to `resolve_model()`; the others are those of `associate_arrays()`.

    Returns
    -------
    events : pandas.DataFrame
        PyOcto's events: idx, time, x, y, z (m) and picks (the number of
        picks).
    assignments : pandas.DataFrame
        event_idx, pick_idx (the row of ``picks``), residual, and the columns
        of ``picks``.

    Raises
    ------
    TypeError
        If ``params`` holds an unknown setting.
    ValueError
        If a setting has a bad value, or ``zlim`` reaches above the top of a
        table model or of the table of a station with picks of a
        station-specific model.

    See Also
    --------
    associate_arrays : Gives the raw arrays.
    """
    model_kw = {k: params.pop(k) for k in _MODEL_SETTINGS if k in params}
    # Bad values fail before the picks are read.
    _po.check_params(**_settings(params, "associate_tables"))
    velocity_model, location_model = map(model_file, (velocity_model, location_model))
    require_columns(stations, ("id", "x", "y", "z"), "stations")
    ids = stations["id"].astype(str).tolist()
    require_columns(picks, ("station", "phase", "time"), "picks")
    used = stations["id"].astype(str).isin(picks["station"].astype(str)).to_numpy()
    xdist, zdist = table_extent(
        stations["x"],
        stations["y"],
        xlim,
        ylim,
        zlim,
        2 * float(DEFAULTS.value("padding", None)),
    )
    assoc = resolve_model(velocity_model, ids, xdist=xdist, zdist=zdist, **model_kw)
    _check_search_depths(assoc, zlim, stations["z"], "velocity model", used)
    loc = None
    if location_model is not None:
        loc = resolve_model(location_model, ids, xdist=xdist, zdist=zdist, **model_kw)
        _check_search_depths(loc, zlim, stations["z"], "location model", used)

    limits = {"xlim": xlim, "ylim": ylim, "zlim": zlim, "time_before": time_before}
    events, assignments = run_df(picks, stations, assoc, loc, limits | params)
    return events, merge_picks(assignments, picks)


def merge_picks(assignments: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """
    The assignments followed by the columns of their pick rows.

    A pick of two events appears twice, also from picks that forbid
    duplicate labels.

    Parameters
    ----------
    assignments : pandas.DataFrame
        Assignments with a pick_idx column (the row of ``picks``).
    picks : pandas.DataFrame
        The picks.

    Returns
    -------
    pandas.DataFrame
        One row per assignment.
    """
    rows = picks.set_flags(allows_duplicate_labels=True)
    rows = rows.iloc[assignments["pick_idx"].to_numpy()].reset_index(drop=True)
    return pd.concat([assignments.reset_index(drop=True), rows], axis=1)


# ------------------------------------------------------------------ catalog


def station_projection(latitude, longitude) -> Projection:
    """
    A transverse Mercator projection centred on the given coordinates.

    The projection (WGS84, m) is centred on the middle of the coordinates,
    across the antimeridian when they span more than 180 degrees of
    longitude (PyOcto's ``get_crs``).

    Parameters
    ----------
    latitude : array_like of float
        Latitudes (degrees).
    longitude : array_like of float
        Longitudes (degrees).

    Returns
    -------
    seis.core.proj.Projection
        The projection.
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
    Associate unassociated picks into events with Octo.

    Octo is based on PyOcto (Münchmeyer, 2024).

    Parameters
    ----------
    picks
        A pick table: network, station, location, channel, phase_hint and
        time (``datetime64``, ``UTCDateTime``, or seconds since 1970)
        columns, as the picks table of `seis.core.tables.EventTables`
        or ``obsplus.picks_to_df``; other pick columns of that table (e.g.
        ``resource_id``, ``time_errors``-style uncertainties, evaluation
        mode) are kept, extra columns (e.g. ``probability``) are ignored.
        P and S picks are associated, first arrivals such as ``Pg`` and
        ``Sn`` included (`seis.core.select.phase_kind()`); others are left
        out with a `PickSkippedWarning`.
    stations
        An ObsPy Inventory or a station DataFrame
        (`seis.core.stations.channel_table()`). A station of the
        associator is a network, station and location code, at the
        receiver of its first pick (`seis.core.stations.StationLookup`:
        by channel, else location, else station, in the epoch of the pick
        time; elevation less burial depth); picks without coordinates are
        left out with a `MissingStationWarning`.
    velocity_model
        The association model: a 1D seis model (a Dataset,
        `seis.core.velocity.layered_model()`; a travel-time table is
        built with seis's eikonal ``solver``, ``table_spacing`` m, from
        the model's top (or sea level, if the model starts below it) down
        past the search volume; stations are moved to the table's top at
        the model's velocities there), a ``(vp, vs)`` pair of velocities
        (m/s), the path of a 1D model file (`seis.io.as_velocity_model()`:
        a CSV table, ...), or anything `resolve_model()` takes (PyOcto's
        table files through ``TravelTimeTable.read(path)`` and
        ``StationSpecificVelocityModel1D(directory, tolerance)``).
    location_model
        The model that locates the events (default ``velocity_model``), of
        the same kinds.
    projection
        The map projection (m) of the search; default a transverse
        Mercator projection centred on the picked stations
        (`station_projection()`).
    xlim, ylim, zlim
        The search volume (m; zlim below sea level, negative above it).
        xlim and ylim default to the projected stations' extent plus
        ``padding`` m on each side. zlim bounds the association's search
        only: a locator run on the result can move events outside it.
    padding
        Margin (m) of the default xlim and ylim and of the travel-time
        tables beyond the search volume.
    time_before
        Overlap of the time slices (s); default the longest travel time of
        the location model from the search volume to a station, plus the
        tolerance.
    tolerance : float, optional
        Time (s) added on each side of a node's window of predicted arrival
        times in the octree search (the window already spans the node's
        extent), default 2.0. Larger for a cruder model or a sparser
        network. A PyOcto model object carries its own search tolerance;
        this one is still added to the default ``time_before``.
    association_cutoff_distance : float, optional
        Only picks at stations within this distance (m) of a search node
        take part in the octree search; default None, no cutoff. A
        `TravelTimeModel` or a PyOcto model object (whose classes take km)
        carries its own, and giving this one with it raises ``ValueError``.
    location_cutoff_distance : float, optional
        Stations farther than this (m) from a trial source have no travel
        time, so they do not take part in locating an event; default None,
        no cutoff. As ``association_cutoff_distance``, not with a
        `TravelTimeModel` or a PyOcto model object.
    table_spacing : float, optional
        Node spacing (m) of a travel-time table built from a 1D velocity
        model; default 1000.0.
    solver : str, optional
        The eikonal solver that builds such a table: ``"plfd"`` (default)
        or ``"fmm"``.
    **params
        The association settings of `associate_arrays()` (PyOcto's
        names; ``None`` takes the value of `DEFAULTS`).

    Returns
    -------
    seis.core.EventTables
        One event per association: a preferred origin (PyOcto's location:
        time, latitude, longitude, depth in m below sea level; method
        ``smi:local/seis/method/octo``, automatic), the event's picks and
        their arrivals (time residual, epicentral distance in degrees and
        azimuth). Events are ordered by time. It is what
        `seis.locate.hypoinverse.locate()`, `seis.locate.nonlinloc.locate()`,
        `seis.locate.growclust.relocate()` and `seis.locate.hypodd.relocate()` take,
        and `seis.core.to_obspy()` and `seis.core.to_pydantic()` convert.
        `associate_arrays()` gives the raw arrays.

    Raises
    ------
    ValueError
        If ``zlim`` reaches above the top of a travel-time table (a table
        model has no travel times from sources above its top; one built
        from a 1D model starts at the model's top or at sea level; a
        station-specific table starts its ``z_padding_thickness`` above its
        station), or above sea level and above a station that is below the
        table's top (the table moves stations to its top).

    Examples
    --------
    Associate the example's P and S picks, their event ids dropped:

    ```python
    import seis.associate.octo as octo
    from seis import core, examples

    ex = examples.load()
    picks = core.to_tables(ex.catalog).picks.drop(columns="event_id")
    events = octo.associate(picks, ex.inventory, ex.model)
    print(len(events.events), "events,", len(events.picks), "picks")  # 12, 384
    ```

    The defaults need S picks; for P picks only, see the
    [Octo guide](../user-guide/octo.qmd).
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
    warn_split_positions(keys[use], joined[use], "network, station and location")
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
    sz = -receiver_elevation(first)
    pad = float(DEFAULTS.value("padding", padding))
    xlim = xlim or (float(sx.min()) - pad, float(sx.max()) + pad)
    ylim = ylim or (float(sy.min()) - pad, float(sy.max()) + pad)
    zlim = tuple(DEFAULTS.value("zlim", zlim))
    # at least a node beyond the search volume: a table's last node is
    # not reached by its interpolation
    spacing = float(DEFAULTS.value("table_spacing", table_spacing))
    xdist, zdist = table_extent(sx, sy, xlim, ylim, zlim, max(2 * pad, spacing))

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
    _check_search_depths(assoc, zlim, sz, "velocity model")
    loc = assoc
    if location_model is not None:
        loc = resolve(location_model)
        _check_search_depths(loc, zlim, sz, "location model")
    if time_before is None:
        time_before = _time_before(loc, sx, sy, sz, xlim, ylim, zlim)
        time_before += float(DEFAULTS.value("tolerance", tolerance))
    reference = ns[use].min()
    seconds = seconds_since(ns, reference)
    station = pd.Index(ids).get_indexer(keys).astype(np.int64)
    station[~use] = -1
    phase = np.where(kind == "S", PHASE_CODES["S"], PHASE_CODES["P"]).astype(np.int64)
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
        "octo",
        time=from_seconds(out["time"], reference),
        latitude=lat,
        longitude=lon,
        depth=out["z"],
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
        "octo",
        origins,
        picks.assign(time=ns),
        arrival_origin=ev,
        arrival_pick=rows,
        phase=kind[rows],
        time_residual=out["assignment_residual"],
        distance=metres_to_degrees(dist_m),
        azimuth=np.asarray(az, dtype=float),
    )
