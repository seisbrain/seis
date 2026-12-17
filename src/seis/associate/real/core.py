"""Phase association with REAL."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import xarray as xr

import seis.io as sio
from seis._seis import real as _real
from seis.associate.real._warnings import MissingStationWarning, PickSkippedWarning
from seis.citations import cite
from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._checks import as_1d, require_columns
from seis.core._params import Defaults, reject_unknown
from seis.core.geo import gps2dist_azimuth
from seis.core.select import PHASE_CODES, phase_kind
from seis.core.stations import (
    StationLookup,
    StationsLike,
    receiver_elevation,
    warn_split_positions,
)
from seis.core.times import from_seconds, seconds_since, to_datetime64
from seis.core.velocity import check_layered_model

DEFAULTS = Defaults(dict(_real.DEFAULTS))
"""
Settings of the association, from the Rust binding (read-only;
``dict(DEFAULTS)`` is a mutable copy), in SI units: lengths in m
(``search_radius``, ``grid_spacing`` and ``association_cutoff_distance``
along the surface, at REAL's 111.19 km a degree; ``max_depth`` and
``depth_spacing`` below sea level), velocities in m/s, times in s, angles
and positions in degrees. ``None`` is computed from the data (see
`associate_arrays()`). The pick thresholds, ``std0``, ``dtps``, ``nrt``,
``drt``, ``nxd`` and ``rsel`` are the settings of LOC-FLOW for
machine-learning picks (Zhang et al., 2022).
"""

#: Metres of a degree of arc (REAL's 111.19 km).
M_PER_DEGREE = float(_real.M_PER_DEGREE)

#: Where a layered model goes until seis has a ray tracer for REAL.
_LAYERED = (
    "REAL takes constant velocities, a (vp, vs) pair, or a travel-time table "
    "(seis.associate.real.travel_time_table(), or REAL's own table file through "
    "seis.associate.real.io.read_travel_time_table()); layered models need a ray "
    "tracer and come with seis's TauP"
)

#: The variables of a travel-time table Dataset.
_TABLE_VARIABLES = (
    "p_time",
    "s_time",
    "p_ray_parameter",
    "s_ray_parameter",
    "p_vertical_slowness",
    "s_vertical_slowness",
)


def _settings(params: Mapping, function: str) -> dict:
    """The settings of ``params`` that are not None; ``TypeError`` for
    unknown names."""
    reject_unknown(function, {k: v for k, v in params.items() if k not in DEFAULTS})
    return {k: v for k, v in params.items() if v is not None}


def _constant(model: xr.Dataset) -> tuple[float, float]:
    """The velocities of a 1D model with constant ``vp`` and ``vs``;
    ``ValueError`` for a layered one."""
    model = check_layered_model(model)
    vp, vs = model["vp"].to_numpy(), model["vs"].to_numpy()
    if (vp != vp[0]).any() or (vs != vs[0]).any():
        raise ValueError(f"the velocity model has layers: {_LAYERED}")
    return float(vp[0]), float(vs[0])


def _check_table(table: xr.Dataset) -> xr.Dataset:
    """``table`` if it is a travel-time table of REAL (see
    `travel_time_table()`); ``ValueError`` otherwise."""
    missing = [v for v in _TABLE_VARIABLES if v not in table]
    if missing or set(table[_TABLE_VARIABLES[0]].dims) != {"depth", "distance"}:
        raise ValueError(
            "a travel-time table needs the variables "
            f"{list(_TABLE_VARIABLES)} on the dims (depth, distance); "
            f"missing {missing}"
        )
    return table


def _table_model(table: xr.Dataset, native: bool = False) -> _real.TravelTimeTable:
    """The binding's table of a travel-time table Dataset (``native``:
    REAL's units, for `seis.associate.real.compat`)."""
    table = _check_table(table).transpose("depth", "distance")
    depth, distance = xr.broadcast(table["depth"], table["distance"])
    columns = [
        np.ascontiguousarray(a.to_numpy(), dtype=np.float64).ravel()
        for a in (distance, depth, *(table[v] for v in _TABLE_VARIABLES))
    ]
    return _real.TravelTimeTable(*columns, _native=native)


def _model(velocity_model):
    """The binding's model of ``velocity_model``: a ``(vp, vs)`` tuple or
    a `seis.associate.real` travel-time table, and the table's ``vp0``
    and ``vs0`` attributes (m/s, None without them)."""
    if isinstance(velocity_model, (tuple, list)) and len(velocity_model) == 2:
        vp, vs = (float(v) for v in velocity_model)
        return (vp, vs), {}
    model = sio.as_velocity_model(
        velocity_model, program="REAL", only_1d="give a (vp, vs) pair"
    )
    if isinstance(model, xr.Dataset) and "p_time" in model:
        attrs = {k: float(model.attrs[k]) for k in ("vp0", "vs0") if k in model.attrs}
        return _table_model(model), attrs
    if isinstance(model, xr.Dataset):
        return _constant(model), {}
    raise TypeError(
        "velocity_model must be a (vp, vs) pair (m/s), a constant 1D model or a "
        f"travel-time table Dataset, not {type(velocity_model).__name__}"
    )


@cite("zhang2019real", "zhang2022locflow", "ingber1989")
def associate_arrays(
    station_latitude,
    station_longitude,
    station_elevation,
    pick_time,
    pick_station,
    pick_phase,
    pick_weight=None,
    *,
    velocity_model,
    station_network=None,
    station_code=None,
    _debug_input_addresses: bool | None = None,
    **params,
) -> dict:
    """
    Associate picks into events from arrays with REAL.

    Stations are rows of the ``station_*`` arrays and picks rows of the
    ``pick_*`` arrays. Arrays of the right dtype (float64, int64) are used
    without copying.

    Parameters
    ----------
    station_latitude, station_longitude : array_like of float
        Station coordinates (degrees).
    station_elevation : array_like of float
        Station elevations (m above sea level).
    pick_time : array_like of float
        Pick times (s, any epoch).
    pick_station : array_like of int
        The station row of each pick.
    pick_phase : array_like of int
        The phase of each pick: 0 for P, 1 for S.
    pick_weight : array_like of float, optional
        The weight of each pick (default 1): of two picks of a station and
        phase closer than a window, the one of larger weight is kept.
    velocity_model : tuple or xarray.Dataset
        A ``(vp, vs)`` pair (m/s; straight rays), a 1D model with constant
        velocities, or a travel-time table (`travel_time_table()`,
        `seis.associate.real.io.read_travel_time_table()`).
    station_network, station_code : sequence of str, optional
        The network and station codes of the stations, which the legacy
        mode compares as REAL does (default the row numbers).
    **params
        The association settings (``None`` takes the value of `DEFAULTS`;
        REAL's names): ``search_radius`` (m, half-width of the grid around
        the initiating station; default twice the median distance from a
        station to its nearest neighbour), ``max_depth`` and
        ``depth_spacing`` (m), ``grid_spacing`` (m, default a fifth of
        ``search_radius``), ``min_interevent_time`` (s), ``max_gap``
        (degrees), ``association_cutoff_distance`` (m, default the
        stations' extent and at most the table's largest distance less
        5.6 km), ``search_center`` (a fixed grid centre, (latitude,
        longitude)), ``latitude_center`` (degrees, default the stations'
        mean latitude), ``vp0`` and ``vs0`` (m/s, the window velocities;
        default the model's, required with a table without them),
        ``surface_p_velocity`` and ``surface_s_velocity`` (m/s, of the
        elevation correction; default the model's, or ``vp0`` and ``vs0``),
        ``use_elevation``, ``n_p_picks``, ``n_s_picks``, ``n_picks``,
        ``n_p_and_s_picks``, ``std0`` (s), ``dtps`` (s), ``nrt``, ``drt``,
        ``nxd``, ``rsel``, ``rweig``, ``rnps``, ``sacoef``, ``sanum``,
        ``seed`` and ``legacy_real`` (reproduce REAL's association exactly;
        see the crate's PORTING.md).

    Returns
    -------
    dict
        Columns per event (by grid origin time): ``grid_time`` (s, on the
        scale of ``pick_time``), ``grid_latitude``, ``grid_longitude``,
        ``grid_depth`` (m), ``std`` (s), ``gap`` (degrees), ``n_p``,
        ``n_s``, ``n_p_and_s``, ``weight``, the refined ``time``,
        ``latitude``, ``longitude``, ``depth`` (m) and ``rms`` (s), and
        ``n_picks``; per pick (grouped by event): ``pick_event``,
        ``pick_row``, ``pick_station``, ``pick_phase``, ``pick_time``,
        ``pick_weight``, ``pick_grid_residual`` (s),
        ``pick_grid_backazimuth`` (degrees), ``pick_residual`` (s, at the
        refined origin), ``pick_distance`` (degrees) and
        ``pick_backazimuth`` (degrees); and ``resolved``, the settings used
        (SI units; ``p_window`` and ``s_window`` are the travel times
        across one grid cell, s).

    Raises
    ------
    TypeError
        If ``params`` holds an unknown setting.
    ValueError
        If a setting or an array is invalid, or ``velocity_model`` is a
        layered model.
    """
    model, attrs = _model(velocity_model)
    settings = {**attrs, **_settings(params, "associate_arrays")}
    extra = {} if _debug_input_addresses is None else {"_debug_input_addresses": True}
    return _real.associate(
        as_1d(station_latitude, np.float64, "station_latitude"),
        as_1d(station_longitude, np.float64, "station_longitude"),
        as_1d(station_elevation, np.float64, "station_elevation"),
        as_1d(pick_time, np.float64, "pick_time"),
        as_1d(pick_station, np.int64, "pick_station"),
        as_1d(pick_phase, np.int64, "pick_phase"),
        as_1d(pick_weight, np.float64, "pick_weight"),
        model=model,
        station_network=None if station_network is None else list(station_network),
        station_code=None if station_code is None else list(station_code),
        **extra,
        **settings,
    )


def _usable_picks(hints, times) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The phase kind (`seis.core.select.phase_kind()`), the time
    (`seis.core.times.to_datetime64()`) and whether each pick can be
    associated (a P or S first arrival with a time), with one
    `PickSkippedWarning` for the others.
    """
    kind = phase_kind(hints)
    ns = to_datetime64(times)
    ok = (kind != "") & ~np.isnat(ns)
    aw.warn_events(
        PickSkippedWarning,
        "not P or S, or without a time, left out",
        pd.Series(hints)[~ok].astype(str),
        noun="pick(s)",
        count=int((~ok).sum()),
    )
    return kind, ns, ok


def _pick_inputs(kind, ns, use) -> tuple[np.ndarray, np.ndarray, np.datetime64]:
    """The pick times (s after midnight UTC of the earliest used pick's
    day), the phase codes, and that reference time."""
    if use.any():
        reference = ns[use].min().astype("datetime64[D]").astype("datetime64[ns]")
    else:
        reference = np.datetime64(0, "ns")
    seconds = np.where(use, seconds_since(ns, reference), 0.0)
    phase = np.where(kind == "S", PHASE_CODES["S"], PHASE_CODES["P"]).astype(np.int64)
    return seconds, phase, reference


def _weights(picks: pd.DataFrame) -> np.ndarray:
    """The weight of each pick: its ``probability``, else 1."""
    if "probability" not in picks.columns:
        return np.ones(len(picks))
    w = pd.to_numeric(picks["probability"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(w), w, 1.0)


def _check_model_params(params: Mapping, function: str) -> dict:
    """The settings, checked before any data is read."""
    settings = _settings(params, function)
    _real.check_params(**settings)
    return settings


@cite("zhang2019real", "zhang2022locflow", "ingber1989")
def associate_tables(
    picks: pd.DataFrame,
    stations: pd.DataFrame,
    velocity_model,
    **params,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Associate a pick table with a table of stations with REAL.

    The layer for stations given as a table; `associate()` takes an
    inventory. Picks are classified as `associate()` classifies them: P
    and S first arrivals count (`seis.core.select.phase_kind()`); other
    picks, picks without a time and picks at unknown stations are left out
    with a warning.

    Parameters
    ----------
    picks : pandas.DataFrame
        Columns station (an id of ``stations``), phase (the phase hint) and
        time (``datetime64``, ``UTCDateTime`` or seconds since 1970,
        `seis.core.times.to_datetime64()`), and optionally probability
        (the pick weight, default 1); its columns are carried into the
        assignments.
    stations : pandas.DataFrame
        Columns id, latitude, longitude (degrees) and elevation (m), and
        optionally network and code (compared by the legacy mode; default
        the id).
    velocity_model : tuple or xarray.Dataset
        As for `associate_arrays()`.
    **params
        The settings of `associate_arrays()`.

    Returns
    -------
    events : pandas.DataFrame
        One row per event, in time order: idx (the event's number), time
        (``datetime64[ns]``, UTC), latitude, longitude, depth (m), rms (s),
        gap (degrees), std (s), n_picks, n_p, n_s and n_p_and_s.
    assignments : pandas.DataFrame
        event_idx, pick_idx (the row of ``picks``), residual (s, observed
        minus predicted), distance (degrees), and the columns of ``picks``.

    Raises
    ------
    TypeError
        If ``params`` holds an unknown setting.
    ValueError
        If a setting has a bad value or ``stations`` repeats an id.

    Warns
    -----
    PickSkippedWarning
        For picks that are not P or S first arrivals or have no time.
    MissingStationWarning
        For picks at stations not in ``stations``.

    See Also
    --------
    associate_arrays : Gives the raw arrays.
    """
    settings = _check_model_params(params, "associate_tables")
    require_columns(stations, ("id", "latitude", "longitude", "elevation"), "stations")
    require_columns(picks, ("station", "phase", "time"), "picks")
    index = pd.Index(stations["id"].astype(str))
    if index.has_duplicates:
        dup = sorted(set(index[index.duplicated()]))
        raise ValueError(f"station ids must be unique; repeated: {dup}")
    picks = picks.reset_index(drop=True)
    kind, ns, ok = _usable_picks(picks["phase"], picks["time"])
    pick_ids = picks["station"].astype(str)
    station = index.get_indexer(pick_ids)
    aw.warn_events(
        MissingStationWarning,
        "without station information left out",
        pick_ids[ok & (station < 0)],
        noun="station(s) with picks",
    )
    use = ok & (station >= 0)
    seconds, phase, reference = _pick_inputs(kind, ns, use)
    codes = {
        "station_network": stations["network"].astype(str).tolist()
        if "network" in stations.columns
        else [""] * len(index),
        "station_code": stations["code"].astype(str).tolist()
        if "code" in stations.columns
        else index.tolist(),
    }
    out = associate_arrays(
        stations["latitude"].to_numpy(dtype=np.float64),
        stations["longitude"].to_numpy(dtype=np.float64),
        stations["elevation"].to_numpy(dtype=np.float64),
        seconds[use],
        station[use].astype(np.int64),
        phase[use],
        _weights(picks)[use],
        velocity_model=velocity_model,
        **codes,
        **settings,
    )
    rows = np.flatnonzero(use)[out["pick_row"]]
    events = pd.DataFrame(
        {
            "idx": np.arange(len(out["time"])),
            "time": from_seconds(out["time"], reference),
            "latitude": out["latitude"],
            "longitude": out["longitude"],
            "depth": out["depth"],
            "rms": out["rms"],
            "gap": out["gap"],
            "std": out["std"],
            "n_picks": out["n_picks"],
            "n_p": out["n_p"],
            "n_s": out["n_s"],
            "n_p_and_s": out["n_p_and_s"],
        }
    )
    assignments = pd.DataFrame(
        {
            "event_idx": out["pick_event"],
            "pick_idx": rows,
            "residual": out["pick_residual"],
            "distance": out["pick_distance"],
        }
    )
    picked = picks.set_flags(allows_duplicate_labels=True).iloc[rows]
    return events, pd.concat([assignments, picked.reset_index(drop=True)], axis=1)


def _receivers(picks: pd.DataFrame, stations) -> tuple[pd.DataFrame, pd.Series]:
    """
    ``picks`` joined to their receivers' coordinates (NaN without one), as
    `seis.core.select.join_stations()` joins them, and the station key of
    each pick: ``NET.STA.LOC`` of its receiver's channel, else of the pick.
    """
    lookup = StationLookup(stations)
    pos = lookup.resolve(picks, picks["time"])
    ch = lookup.channels
    joined = picks.copy()
    for col in ("latitude", "longitude", "elevation", "depth"):
        joined[col] = np.append(ch[col].to_numpy(dtype=np.float64), np.nan)[pos]
    own = picks["network"] + "." + picks["station"] + "." + picks["location"]
    codes = ch["network"] + "." + ch["station"] + "." + ch["location"]
    found = np.append(codes.to_numpy(dtype=object), "")[pos]
    return joined, pd.Series(np.where(pos >= 0, found, own), index=picks.index)


def _station_codes(keys: list[str]) -> tuple[list[str], list[str]]:
    """REAL's network and station codes of ``NET.STA.LOC`` keys: the
    station code, with the location where a network and station have
    several."""
    parts = [k.split(".") for k in keys]
    pairs = pd.Series([f"{p[0]}.{p[1]}" for p in parts])
    several = pairs.duplicated(keep=False).to_numpy()
    codes = [
        f"{p[1]}.{p[2]}" if many else p[1]
        for p, many in zip(parts, several, strict=True)
    ]
    return [p[0] for p in parts], codes


@cite("zhang2019real", "zhang2022locflow", "ingber1989")
def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model,
    **params,
) -> T.EventTables:
    """
    Associate unassociated picks into events with REAL.

    REAL (Zhang et al., 2019) starts a search at each P pick, earliest
    first: around the pick's station a grid of trial hypocentres is
    scanned, and the node that gathers the most P and S picks within
    windows of their predicted arrival times (then the smallest spread of
    the origin times they imply) makes a candidate event. Of candidates
    closer than ``min_interevent_time`` the one of more distance-weighted
    picks is kept; each event then takes its picks again, outliers and
    picks claimed by two events are resolved, and each event is relocated
    by very fast simulated annealing (Ingber, 1989). The defaults are
    LOC-FLOW's settings for machine-learning picks (Zhang et al., 2022).

    Parameters
    ----------
    picks
        A pick table: network, station, location, channel, phase_hint and
        time (``datetime64``, ``UTCDateTime``, or seconds since 1970)
        columns, as the picks table of `seis.core.tables.EventTables`
        or ``obsplus.picks_to_df``, and optionally ``probability`` (the
        pick weight, e.g. a picker's probability; default 1). Other pick
        columns of that table are kept. P and S picks are associated,
        first arrivals such as ``Pg`` and ``Sn`` included
        (`seis.core.select.phase_kind()`); others are left out with a
        `PickSkippedWarning`.
    stations
        An ObsPy Inventory or a station DataFrame
        (`seis.core.stations.channel_table()`). A station of the
        associator is the network, station and location code of the
        channel its picks resolve to, at the receiver of its first pick
        (`seis.core.stations.StationLookup`); picks without coordinates
        are left out with a `MissingStationWarning`.
    velocity_model
        A ``(vp, vs)`` pair of velocities (m/s; straight rays), a 1D model
        with constant velocities (a Dataset or the path of a model file,
        `seis.io.as_velocity_model()`), or a travel-time table
        (`travel_time_table()`, or REAL's own table file through
        `seis.associate.real.io.read_travel_time_table()`). Layered models
        raise ``ValueError``: they need a ray tracer, which comes with
        seis's TauP.
    **params
        The association settings of `associate_arrays()` (REAL's names;
        ``None`` takes the value of `DEFAULTS`).

    Returns
    -------
    seis.core.EventTables
        One event per association: a preferred origin (REAL's refined
        location: time, latitude, longitude, depth in m below sea level,
        the root-mean-square residual as standard error and the azimuthal
        gap; method ``smi:local/seis/method/real``, automatic), the
        event's picks and their arrivals (time residual at that origin,
        epicentral distance in degrees and azimuth). Events are ordered by
        time; each event's id, ``smi:local/seis/real/event/<digest>``,
        comes from its picks, so the same picks give the same ids on every
        run. It is what the locators take, and `seis.core.to_catalog()`
        converts. `associate_arrays()` gives the raw arrays.

    Raises
    ------
    TypeError
        If ``params`` holds an unknown setting.
    ValueError
        If a setting has a bad value or ``velocity_model`` is a layered
        model.

    Examples
    --------
    Associate the picks of a synthetic dataset in a constant-velocity
    medium:

    ```python
    import seis.associate.real as real
    from seis import core
    from seis.core.velocity import layered_model
    from seis.examples import make_synthetic

    model = layered_model([0.0], [6000.0], [3500.0])
    ds = make_synthetic(n_events=4, n_stations=16, model=model)
    picks = core.to_tables(ds.catalog).picks.drop(columns="event_id")
    events = real.associate(picks, ds.inventory, (6000.0, 3500.0))
    print(len(events.events), "events")  # 4
    ```
    """
    settings = _check_model_params(params, "associate")
    model, attrs = _model(velocity_model)
    require_columns(
        picks,
        ("network", "station", "location", "channel", "phase_hint", "time"),
        "picks",
    )
    picks = picks.reset_index(drop=True)
    for col in ("network", "station", "location", "channel"):
        picks[col] = picks[col].astype(object).where(picks[col].notna(), "").astype(str)
    kind, ns, ok = _usable_picks(picks["phase_hint"], picks["time"])
    joined, keys = _receivers(picks, stations)
    has_coords = joined["latitude"].notna().to_numpy()
    aw.warn_events(
        MissingStationWarning,
        "without coordinates left out",
        (picks["network"] + "." + picks["station"])[ok & ~has_coords],
        noun="station(s) with picks",
    )
    use = ok & has_coords
    warn_split_positions(keys[use], joined[use], "network, station and location")
    first = joined[use].assign(key=keys[use]).drop_duplicates("key")
    ids = first["key"].tolist()
    if len(ids) == 0:
        return T.EventTables()
    station = pd.Index(ids).get_indexer(keys).astype(np.int64)
    seconds, phase, reference = _pick_inputs(kind, ns, use)
    network, code = _station_codes(ids)
    out = _real.associate(
        first["latitude"].to_numpy(dtype=np.float64),
        first["longitude"].to_numpy(dtype=np.float64),
        np.ascontiguousarray(receiver_elevation(first), dtype=np.float64),
        seconds[use],
        station[use],
        phase[use],
        _weights(picks)[use],
        model=model,
        station_network=network,
        station_code=code,
        **{**attrs, **settings},
    )
    rows = np.flatnonzero(use)[out["pick_row"]]
    return _tables(out, picks, ns, reference, kind, joined, rows)


def _tables(out, picks, ns, reference, kind, joined, rows) -> T.EventTables:
    """The event tables of the associated events (``rows``: the pick row
    of each assignment)."""
    n = len(out["time"])
    ev = out["pick_event"]
    lat, lon = out["latitude"], out["longitude"]
    pairs = pd.DataFrame(
        {"event": ev, "station": out["pick_station"]}
    ).drop_duplicates()
    n_stations = np.bincount(pairs["event"].to_numpy(), minlength=n)
    origins = T.new_rows(
        "origins",
        "real",
        time=from_seconds(out["time"], reference),
        latitude=lat,
        longitude=lon,
        depth=out["depth"],
        evaluation_mode=["automatic"] * n,
        associated_phase_count=out["n_picks"].astype(float),
        used_phase_count=out["n_picks"].astype(float),
        associated_station_count=np.asarray(n_stations, dtype=float),
        used_station_count=np.asarray(n_stations, dtype=float),
        standard_error=out["rms"],
        azimuthal_gap=out["gap"],
    )
    _, az, _ = gps2dist_azimuth(
        np.asarray(lat)[ev],
        np.asarray(lon)[ev],
        joined["latitude"].to_numpy(dtype=float)[rows],
        joined["longitude"].to_numpy(dtype=float)[rows],
    )
    return T.new_events(
        "real",
        origins,
        picks.assign(time=ns),
        arrival_origin=ev,
        arrival_pick=rows,
        phase=kind[rows],
        time_residual=out["pick_residual"],
        distance=out["pick_distance"],
        azimuth=np.asarray(az, dtype=float),
    )


@cite("zhang2019real")
def travel_time_table(
    velocity_model,
    *,
    max_distance: float,
    max_depth: float,
    distance_spacing: float = 1000.0,
    depth_spacing: float = 1000.0,
) -> xr.Dataset:
    """
    A travel-time table of REAL for a velocity model.

    The table holds, for sources at depths 0 to ``max_depth`` and
    epicentral distances 0 to ``max_distance``, the P and S first-arrival
    times and their derivatives in distance (ray parameters) and depth
    (vertical slownesses), which REAL uses to correct the times of the
    nearest node. Today the velocities must be constant (straight rays);
    layered models come with seis's TauP.

    Parameters
    ----------
    velocity_model
        A ``(vp, vs)`` pair of velocities (m/s), or a 1D model with
        constant velocities (a Dataset or the path of a model file).
    max_distance : float
        Largest epicentral distance (m along the surface, at REAL's
        111.19 km a degree).
    max_depth : float
        Largest source depth (m below sea level).
    distance_spacing : float, default 1000.0
        Distance between nodes (m).
    depth_spacing : float, default 1000.0
        Depth between nodes (m).

    Returns
    -------
    xarray.Dataset
        ``p_time`` and ``s_time`` (s), ``p_ray_parameter`` and
        ``s_ray_parameter`` (s/m, dT/d distance), ``p_vertical_slowness``
        and ``s_vertical_slowness`` (s/m, dT/d depth) and the phase names
        ``p_phase`` and ``s_phase`` on the dims (depth, distance), both m;
        attrs ``vp0`` and ``vs0`` (m/s), the window velocities of a
        constant model.

    Raises
    ------
    ValueError
        For a layered model, or extents and spacings that are not
        positive and finite.
    """
    for name, v in (
        ("max_distance", max_distance),
        ("max_depth", max_depth),
        ("distance_spacing", distance_spacing),
        ("depth_spacing", depth_spacing),
    ):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be positive and finite, got {v}")
    if isinstance(velocity_model, (tuple, list)) and len(velocity_model) == 2:
        vp, vs = (float(v) for v in velocity_model)
        if not (vp > 0 and vs > 0 and np.isfinite(vp + vs)):
            raise ValueError(f"velocities must be positive and finite, got {vp}, {vs}")
    else:
        model = sio.as_velocity_model(
            velocity_model, program="REAL", only_1d="give a (vp, vs) pair"
        )
        if not isinstance(model, xr.Dataset):
            raise TypeError(
                "velocity_model must be a (vp, vs) pair or a 1D model, not "
                f"{type(velocity_model).__name__}"
            )
        vp, vs = _constant(model)
    nx = int(np.floor(max_distance / distance_spacing + 1e-9)) + 1
    nz = int(np.floor(max_depth / depth_spacing + 1e-9)) + 1
    if nx * nz > 1 << 20:
        raise ValueError(f"the table would have {nx * nz} nodes; at most {1 << 20}")
    distance = np.arange(nx) * float(distance_spacing)
    depth = np.arange(nz) * float(depth_spacing)
    z, x = np.meshgrid(depth, distance, indexing="ij")
    r = np.hypot(x, z)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = np.where(r > 0, x / r, 0.0)
        cz = np.where(r > 0, z / r, 0.0)
    data = {}
    for p, v in (("p", vp), ("s", vs)):
        data[f"{p}_time"] = r / v
        data[f"{p}_ray_parameter"] = cx / v
        data[f"{p}_vertical_slowness"] = cz / v
        data[f"{p}_phase"] = np.full(r.shape, p.upper())
    dims = ("depth", "distance")
    return xr.Dataset(
        {k: (dims, v) for k, v in data.items()},
        coords={"depth": depth, "distance": distance},
        attrs={"vp0": vp, "vs0": vs},
    )
