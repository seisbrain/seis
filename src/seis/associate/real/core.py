"""Phase association with REAL."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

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
_M_PER_DEGREE = float(_real.M_PER_DEGREE)

#: Where a layered model goes: its table.
_LAYERED = (
    "REAL takes constant velocities, a (vp, vs) pair, or a travel-time table; "
    "give a layered model's table, seis.taup.travel_time_table(model, "
    "max_distance=..., max_depth=...), with vp0 and vs0 (or REAL's own table "
    "file through seis.associate.real.io.read_travel_time_table())"
)

#: The dims of a travel-time table Dataset's variables, and the phases REAL
#: reads: the layout of `seis.taup.travel_time_table()`.
_TABLE_DIMS = ("phase", "distance", "depth")
_TABLE_PHASES = ("P", "S")


LIMITS = MappingProxyType(dict(_real.LIMITS))
"""
Largest inputs of a call (more are a ValueError): nodes of the search grid
(``max_grid_nodes``) and of a travel-time table (``max_table_nodes``),
annealing iterations (``max_annealing_iterations``, ``sanum``), and rows of
stations or picks given as broadcast arrays, which have no memory of their
own (``max_broadcast_rows``). Read-only.
"""

#: The settings `associate()` names in its signature.
_KEYWORDS = (
    "search_radius",
    "grid_spacing",
    "max_depth",
    "depth_spacing",
    "search_center",
    "latitude_center",
    "association_cutoff_distance",
    "max_gap",
    "min_interevent_time",
    "n_p_picks",
    "n_s_picks",
    "n_picks",
    "n_p_and_s_picks",
    "std0",
    "dtps",
    "nrt",
    "drt",
    "nxd",
    "rsel",
    "vp0",
    "vs0",
    "seed",
    "legacy_real",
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
    """``table`` if it is a travel-time table REAL can read (see
    `travel_time_table()`); ``ValueError`` otherwise."""
    if not (
        "time" in table
        and "ray_parameter" in table
        and ("vertical_slowness" in table or "takeoff_angle" in table)
    ):
        raise ValueError(
            "a travel-time table needs time, ray_parameter and vertical_slowness "
            "(or takeoff_angle) on the dims (phase, distance, depth)"
        )
    for name in ("time", "ray_parameter", "vertical_slowness", "takeoff_angle"):
        if name in table and set(table[name].dims) != set(_TABLE_DIMS):
            raise ValueError(
                f"the travel-time table's {name} has the dims {table[name].dims}, "
                "not (phase, distance, depth)"
            )
    if "phase_name" in table and not set(table["phase_name"].dims) <= set(_TABLE_DIMS):
        raise ValueError(
            f"the travel-time table's phase_name has the dims "
            f"{table['phase_name'].dims}, not (phase, distance, depth) or fewer"
        )
    for name in _TABLE_DIMS:
        if name not in table.coords or table[name].dims != (name,):
            raise ValueError(
                f"the travel-time table needs a {name} coordinate on its {name} dim"
            )
    names = [str(p) for p in table["phase"].to_numpy()]
    if len(set(names)) != len(names):
        raise ValueError(f"the travel-time table's phases repeat: {names}")
    labels = set(names)
    missing = [p for p in _TABLE_PHASES if p not in labels]
    if missing:
        raise ValueError(
            f"the travel-time table has no phase {missing} (its phases: "
            f"{sorted(labels)}); REAL reads P and S"
        )
    return table


def _vertical_slowness(table: xr.Dataset) -> xr.DataArray:
    """
    The vertical slowness (s/m, dT/d source depth) of a table: its own,
    or, from a table of `seis.taup.travel_time_table()`, derived from the
    ray parameter ``p`` and the takeoff angle ``i`` as REAL's table script
    does, ``-p / tan(i)``.

    That is ``-cos(i) u`` with ``u = p / sin(i)`` the slowness at the
    source, which a vertical ray (distance 0: ``p = 0``, ``sin(i) = 0``)
    does not give; there ``u`` is that of the nearest ray from the same
    depth (a node with an arrival), so that the vertical slowness is the
    source's ``u`` as well.
    """
    if "vertical_slowness" in table:
        return table["vertical_slowness"]
    # (distance last)
    angle = table["takeoff_angle"].transpose(..., "distance")
    takeoff = np.radians(angle.to_numpy())
    p = table["ray_parameter"].transpose(*angle.dims).to_numpy()
    arrives = np.isfinite(table["time"].transpose(*angle.dims).to_numpy())
    sin, cos = np.sin(takeoff), np.cos(takeoff)
    vertical = np.abs(sin) < 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(vertical | ~arrives, np.nan, p / sin)
        values = -p / np.tan(takeoff)
    # the slowness of the nearest ray from the same depth (NaN if none)
    n = u.shape[-1]
    index = np.arange(n)
    known = ~np.isnan(u)
    before = np.maximum.accumulate(np.where(known, index, -1), axis=-1)
    after = np.minimum.accumulate(np.where(known, index, n)[..., ::-1], axis=-1)
    after = after[..., ::-1]
    use_before = (before >= 0) & ((after == n) | (index - before <= after - index))
    take = np.where(use_before, before, after)
    padded = np.concatenate([u, np.full((*u.shape[:-1], 1), np.nan)], axis=-1)
    near = np.take_along_axis(padded, np.where(take < 0, n, take), axis=-1)
    values = np.where(vertical, -cos * near, values)
    return xr.DataArray(values, coords=angle.coords, dims=angle.dims)


def _check_nodes(name: str, values: xr.DataArray, complete: bool, why: str) -> None:
    """``ValueError`` naming the first node of ``values`` (a variable of a
    phase) that is infinite, or NaN when the table must be ``complete``."""
    a = values.to_numpy()
    bad = np.isinf(a) | (complete & np.isnan(a))
    if bad.any():
        node = values[np.unravel_index(int(np.argmax(bad)), a.shape)]
        raise ValueError(
            f"the travel-time table's {name} is {float(node):g} at distance "
            f"{float(node['distance']):g} m and depth {float(node['depth']):g} m; "
            f"{why}"
        )


def _table_columns(table: xr.Dataset, complete: bool = False) -> list[np.ndarray]:
    """
    REAL's table columns (SI) of a travel-time table Dataset: distance,
    depth, then the P and S times, ray parameters and vertical slownesses,
    a row per node, depth by depth over the distances. NaN marks a node
    without the arrival; ``complete`` refuses such nodes.
    """
    table = _check_table(table)
    nodes = table.sizes["distance"] * table.sizes["depth"]
    if nodes > LIMITS["max_table_nodes"]:
        raise ValueError(
            f"the travel-time table has {nodes} nodes; at most "
            f"{LIMITS['max_table_nodes']}"
        )
    depth, distance = xr.broadcast(table["depth"], table["distance"])
    for name, axis in (("distance", distance), ("depth", depth)):
        if not np.isfinite(axis.to_numpy()).all():
            raise ValueError(f"the travel-time table's {name} must be finite")
    by_phase = {p: table.sel(phase=p) for p in _TABLE_PHASES}
    why = (
        "legacy_real and REAL's table file need every node (REAL has no node "
        "without an arrival)"
        if complete
        else "NaN marks a node without the arrival; other values must be finite"
    )
    if "vertical_slowness" not in table:
        for p, t in by_phase.items():
            angle = t["takeoff_angle"].transpose("depth", "distance")
            _check_nodes(f"{p} takeoff_angle", angle, False, why)
    columns = [distance, depth]
    for column, get in (
        ("time", lambda t: t["time"]),
        ("ray_parameter", lambda t: t["ray_parameter"]),
        ("vertical_slowness", _vertical_slowness),
    ):
        for p, t in by_phase.items():
            values = get(t).transpose("depth", "distance")
            _check_nodes(f"{p} {column}", values, complete, why)
            columns.append(values)
    return [np.ascontiguousarray(a.to_numpy(), np.float64).ravel() for a in columns]


def _table_model(table: xr.Dataset, legacy: bool) -> _real.TravelTimeTable:
    """The binding's table of a travel-time table Dataset (complete for
    ``legacy``)."""
    return _real.TravelTimeTable(*_table_columns(table, complete=legacy))


def _model(velocity_model, legacy: bool):
    """The binding's model of ``velocity_model``: a ``(vp, vs)`` tuple or
    a `seis.associate.real` travel-time table, and the table's ``vp0``
    and ``vs0`` attributes (m/s, None without them)."""
    if isinstance(velocity_model, (tuple, list)) and len(velocity_model) == 2:
        vp, vs = (float(v) for v in velocity_model)
        return (vp, vs), {}
    model = sio.as_velocity_model(
        velocity_model, program="REAL", only_1d="give a (vp, vs) pair"
    )
    if isinstance(model, xr.Dataset) and "time" in model:
        attrs = {k: float(model.attrs[k]) for k in ("vp0", "vs0") if k in model.attrs}
        return _table_model(model, legacy), attrs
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
    ``pick_*`` arrays. Pick arrays of the right dtype (float64, int64) are
    read without copying; the stations, few, are copied with their codes.

    Parameters
    ----------
    station_latitude, station_longitude : array_like of float
        Station coordinates (degrees).
    station_elevation : array_like of float
        Station elevations (m above sea level).
    pick_time : array_like of float
        Pick times (s, any epoch). With ``legacy_real`` they are REAL's:
        seconds after the midnight of a day, as REAL drops picks after
        2,700,000 s and clamps windows before 0.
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
        `seis.associate.real.io.read_travel_time_table()`, or a table of
        that layout); NaN marks a node without the arrival, which gives a
        station no predicted time there (and no relocation trial is taken
        where one of the event's picks has none).
    station_network, station_code : sequence of str, optional
        The network and station codes of the stations, which the legacy
        mode compares as REAL does (default the row numbers).
    **params
        The settings of `associate()` (``None`` takes the value of
        `DEFAULTS`).

    Returns
    -------
    dict
        Columns per event (by grid origin time): ``grid_time`` (s, on the
        scale of ``pick_time``), ``grid_latitude``, ``grid_longitude``,
        ``grid_depth`` (m), ``std`` (s), ``gap`` (degrees, REAL's: of the
        grid node's azimuths), ``n_p``,
        ``n_s``, ``n_p_and_s``, ``weight``, the refined ``time``,
        ``latitude``, ``longitude``, ``depth`` (m) and ``rms`` (s), and
        ``n_picks``; per pick (grouped by event): ``pick_event``,
        ``pick_row``, ``pick_station``, ``pick_phase``, ``pick_time``,
        ``pick_weight``, ``pick_grid_residual`` (s),
        ``pick_grid_backazimuth`` (degrees), ``pick_residual`` (s, at the
        refined origin), ``pick_distance`` (m, REAL's arc at 111.19 km a
        degree, from the refined epicentre) and
        ``pick_backazimuth`` (degrees); and ``resolved``, the settings used
        (SI units; ``p_window`` and ``s_window`` are the travel times
        across one grid cell, s).

    Raises
    ------
    TypeError
        If ``params`` holds an unknown setting.
    ValueError
        If a setting or an array is invalid, or ``velocity_model`` is a
        layered model, or a table with infinite values in the columns
        REAL reads (or NaN nodes, with ``legacy_real``).

    Warns
    -----
    PickSkippedWarning
        With ``legacy_real``, for picks after REAL's 2,700,000 s.
    """
    station_latitude = _view(station_latitude, "station_latitude")
    station_longitude = _view(station_longitude, "station_longitude")
    station_elevation = _view(station_elevation, "station_elevation")
    pick_station = _view(pick_station, "pick_station")
    pick_phase = _view(pick_phase, "pick_phase")
    pick_weight = _view(pick_weight, "pick_weight")
    times = as_1d(_view(pick_time, "pick_time"), np.float64, "pick_time")
    if _legacy(params) and times is not None:
        rows = np.flatnonzero(times > _MAXTIME)
        aw.warn_events(PickSkippedWarning, _LATE, rows, noun="pick(s)")
    return _arrays(
        station_latitude, station_longitude, station_elevation, times,
        pick_station, pick_phase, pick_weight,
        velocity_model=velocity_model, station_network=station_network,
        station_code=station_code, _debug_input_addresses=_debug_input_addresses,
        **params,
    )  # fmt: skip


def _arrays(
    station_latitude,
    station_longitude,
    station_elevation,
    pick_time,
    pick_station,
    pick_phase,
    pick_weight,
    *,
    velocity_model,
    station_network,
    station_code,
    _debug_input_addresses=None,
    **params,
) -> dict:
    """`associate_arrays()` without its checks of the array views
    (`_view()`) and its warning, for the callers that give one aggregated
    warning of their own."""
    legacy = _legacy(params)
    model, attrs = _model(velocity_model, legacy)
    settings = {**attrs, **_settings(params, "associate_arrays")}
    extra = {} if _debug_input_addresses is None else {"_debug_input_addresses": True}
    return _real.associate(
        as_1d(station_latitude, np.float64, "station_latitude"),
        as_1d(station_longitude, np.float64, "station_longitude"),
        as_1d(station_elevation, np.float64, "station_elevation"),
        as_1d(pick_time, np.float64, "pick_time"),
        _as_index(pick_station, "pick_station"),
        _as_index(pick_phase, "pick_phase"),
        as_1d(pick_weight, np.float64, "pick_weight"),
        model=model,
        station_network=None if station_network is None else list(station_network),
        station_code=None if station_code is None else list(station_code),
        **extra,
        **settings,
    )


#: REAL's last pick time (s after the midnight of its day, ``MAXTIME``).
_MAXTIME = 2_700_000.0


def _legacy(settings: Mapping) -> bool:
    """Whether ``settings`` ask for ``legacy_real``."""
    value = settings.get("legacy_real")
    return bool(DEFAULTS["legacy_real"] if value is None else value)


#: Why `legacy_real` leaves picks out after `_MAXTIME`.
_LATE = (
    "more than 2,700,000 s (31.25 days) after the midnight the times start "
    "from left out (REAL's limit, kept by legacy_real; as REAL, a station's "
    "picks listed after one may go too)"
)


def _view(x, name: str) -> np.ndarray | None:
    """``x`` as a one-dimensional array without converting it (a view of
    an array or of what exposes one), None for None; ``ValueError`` for
    another dimension, or for one that repeats a value (stride 0) over
    more rows than ``LIMITS["max_broadcast_rows"]``, before any copy."""
    if x is None:
        return None
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, not {a.ndim}-dimensional")
    limit = LIMITS["max_broadcast_rows"]
    if a.strides[0] == 0 and a.size > limit:
        raise ValueError(
            f"{name} repeats one value over {a.size} rows; broadcast arrays "
            f"may have at most {limit}"
        )
    return a


def _warn_skipped(hints, skipped: np.ndarray, late: np.ndarray) -> None:
    """One `PickSkippedWarning` for the picks left out: not P or S first
    arrivals or without a time (``skipped``), and with ``legacy_real``
    those after REAL's 2,700,000 s (``late``)."""
    reasons = []
    if skipped.any():
        reasons.append(f"{int(skipped.sum())} not P or S, or without a time")
    if late.any():
        reasons.append(f"{int(late.sum())} {_LATE}")
    out = skipped | late
    aw.warn_events(
        PickSkippedWarning,
        "left out: " + "; ".join(reasons),
        pd.Series(hints)[out].astype(str),
        noun="pick(s)",
        count=int(out.sum()),
    )


def _as_index(x, name: str) -> np.ndarray:
    """``x`` as one-dimensional int64 (no copy when it is one); ``ValueError``
    for values that are not integers of int64's range, rather than
    truncating them."""
    a = np.asarray(x)
    kind = a.dtype.kind
    if kind == "f":
        ok = bool(
            np.isfinite(a).all()
            and (a == np.trunc(a)).all()
            and (abs(a) < 2.0**63).all()
        )
    else:
        ok = kind in "bi" or (
            kind == "u" and not (a.size and a.max() > np.iinfo(np.int64).max)
        )
    if not ok:
        raise ValueError(f"{name} must hold integers (of int64's range)")
    out = as_1d(a, np.int64, name)
    assert out is not None
    return out


def _usable_picks(hints, times) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The phase kind (`seis.core.select.phase_kind()`), the time
    (`seis.core.times.to_datetime64()`) and whether each pick can be
    associated (a P or S first arrival with a time); `_warn_skipped()`
    warns of the others.
    """
    kind = phase_kind(hints)
    ns = to_datetime64(times)
    ok = (kind != "") & ~np.isnat(ns)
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
    with a warning. As in `associate()`, only the stations with picks take
    part, so that the defaults that come from the stations (the search
    radius, the latitude centre and the cutoff distance) are the same.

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
        The settings of `associate()`.

    Returns
    -------
    events : pandas.DataFrame
        One row per event, in time order: idx (the event's number), time
        (``datetime64[ns]``, UTC), latitude, longitude, depth (m), rms (s),
        gap (degrees; REAL's, of the azimuths from the grid node), std
        (s), n_picks, n_p, n_s and n_p_and_s.
    assignments : pandas.DataFrame
        event_idx, pick_idx (the row of ``picks``), residual (s, observed
        minus predicted), distance (m, from the refined epicentre), and
        the columns of ``picks``.

    Raises
    ------
    TypeError
        If ``params`` holds an unknown setting.
    ValueError
        If a setting has a bad value or ``stations`` repeats an id.

    Warns
    -----
    PickSkippedWarning
        For picks that are not P or S first arrivals or have no time, and
        with ``legacy_real`` for picks after REAL's 2,700,000 s.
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
    _warn_skipped(picks["phase"], ~ok, use & _legacy(settings) & (seconds > _MAXTIME))
    # the stations with picks, as `associate()` takes them (the defaults
    # of the search grid and cutoff come from them)
    used = np.unique(station[use])
    kept = stations.iloc[used]
    row = np.full(len(index), -1, dtype=np.int64)
    row[used] = np.arange(len(used))
    codes = {
        "station_network": kept["network"].astype(str).tolist()
        if "network" in kept.columns
        else [""] * len(kept),
        "station_code": kept["code"].astype(str).tolist()
        if "code" in kept.columns
        else index[used].tolist(),
    }
    out = _arrays(
        kept["latitude"].to_numpy(dtype=np.float64),
        kept["longitude"].to_numpy(dtype=np.float64),
        kept["elevation"].to_numpy(dtype=np.float64),
        seconds[use],
        row[station[use]],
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
    *,
    search_radius: float | None = None,
    grid_spacing: float | None = None,
    max_depth: float | None = None,
    depth_spacing: float | None = None,
    search_center: tuple[float, float] | None = None,
    latitude_center: float | None = None,
    association_cutoff_distance: float | None = None,
    max_gap: float | None = None,
    min_interevent_time: float | None = None,
    n_p_picks: int | None = None,
    n_s_picks: int | None = None,
    n_picks: int | None = None,
    n_p_and_s_picks: int | None = None,
    std0: float | None = None,
    dtps: float | None = None,
    nrt: float | None = None,
    drt: float | None = None,
    nxd: float | None = None,
    rsel: float | None = None,
    vp0: float | None = None,
    vs0: float | None = None,
    seed: int | None = None,
    legacy_real: bool | None = None,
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
        raise ``ValueError``: give their table,
        `seis.taup.travel_time_table()`, with ``vp0`` and ``vs0``.
    search_radius : float, optional
        Half-width of the grid of trial hypocentres around the initiating
        station (m along the surface, at REAL's 111.19 km a degree; REAL's
        ``rx``). Default twice the median distance from a station to its
        nearest neighbour.
    grid_spacing : float, optional
        Horizontal spacing of the grid (m; ``dx``). Default a fifth of
        ``search_radius``.
    max_depth : float, optional
        Depth of the deepest node (m below sea level; ``rh``).
    depth_spacing : float, optional
        Vertical spacing of the grid (m; ``dh``).
    search_center : tuple of float, optional
        A fixed centre of the grid, (latitude, longitude) in degrees
        (``latref0``, ``lonref0``); default the initiating station.
    latitude_center : float, optional
        Latitude whose parallel sets the longitude spacing (degrees;
        REAL's ``-D`` latitude). Default the stations' mean latitude.
    association_cutoff_distance : float, optional
        Picks of stations farther from a node are not counted (m;
        ``GCarc0``). Default the stations' extent (the distance across the
        corners of their latitude and longitude ranges, the longitudes
        taken about their mean), and at most the table's largest distance.
        A value given is used as given; one beyond the table is refused.
        With ``legacy_real``, as REAL: capped at the extent of REAL's
        corners and 0.05 degrees inside the table's ``-G`` extent.
    max_gap : float, optional
        Largest azimuthal gap of an event (degrees; ``gap``).
    min_interevent_time : float, optional
        Of candidate events closer in time, the one with more weighted
        picks is kept (s; ``tint``; at least ``nrt`` times the S window).
    n_p_picks, n_s_picks, n_picks, n_p_and_s_picks : int, optional
        Fewest P picks, S picks, picks and stations with both of an event
        (``np0``, ``ns0``, ``nps0``, ``npsboth0``).
    std0 : float, optional
        Largest spread of the origin times implied by an event's picks (s).
    dtps : float, optional
        Smallest S minus P time of a station (s).
    nrt : float, optional
        Ratio of a pick's time window to the travel time across one grid
        cell.
    drt : float, optional
        After an event, picks within ``drt`` times the P window of its
        predicted P times stop initiating searches (ratio).
    nxd : float, optional
        Events whose nearest station is farther than ``nxd`` times the
        cutoff distance are dropped (ratio).
    rsel : float, optional
        Picks whose residuals exceed ``rsel`` times the event's spread are
        dropped (ratio).
    vp0, vs0 : float, optional
        Velocities of the windows (m/s). Default those of a constant model
        or the table's ``vp0`` and ``vs0`` attributes; required with a table
        without them.
    seed : int, optional
        Seed of the relocation's random streams, one per event.
    legacy_real : bool, optional
        Reproduce REAL's association exactly, accidents included (see the
        About page). Pick times then count from the midnight of the first
        pick's day, and, as REAL, picks more than 2,700,000 s (31.25 days)
        later are left out with a `PickSkippedWarning` (and, as REAL reads
        them, a station's picks listed after one of them may go too);
        travel-time tables must have every node.
    **params
        Further settings of `DEFAULTS`: ``use_elevation``,
        ``surface_p_velocity`` and ``surface_s_velocity`` (m/s, of the
        station elevation correction; default the model's), ``rweig``,
        ``rnps``, ``sacoef`` and ``sanum`` (iterations of each relocation
        stage; 0 keeps the grid node).

    Returns
    -------
    seis.core.EventTables
        One event per association: a preferred origin (REAL's refined
        location: time, latitude, longitude, depth in m below sea level,
        the root-mean-square residual as standard error and the azimuthal
        gap of its arrivals; method ``smi:local/seis/method/real``,
        automatic), the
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
        model or a table it cannot read (see `associate_arrays()`).

    Warns
    -----
    PickSkippedWarning
        For picks that are not P or S first arrivals or have no time, and
        with ``legacy_real`` for picks after REAL's 2,700,000 s.
    MissingStationWarning
        For picks at stations without coordinates.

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
    keywords = DEFAULTS.collect(locals(), _KEYWORDS)
    settings = _check_model_params({**params, **keywords}, "associate")
    model, attrs = _model(velocity_model, _legacy(settings))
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
    seconds, phase, reference = _pick_inputs(kind, ns, use)
    _warn_skipped(
        picks["phase_hint"], ~ok, use & _legacy(settings) & (seconds > _MAXTIME)
    )
    warn_split_positions(keys[use], joined[use], "network, station and location")
    first = joined[use].assign(key=keys[use]).drop_duplicates("key")
    ids = first["key"].tolist()
    if len(ids) == 0:
        return T.EventTables()
    station = pd.Index(ids).get_indexer(keys).astype(np.int64)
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
    _, az, _ = gps2dist_azimuth(
        np.asarray(lat)[ev],
        np.asarray(lon)[ev],
        joined["latitude"].to_numpy(dtype=float)[rows],
        joined["longitude"].to_numpy(dtype=float)[rows],
    )
    az = np.asarray(az, dtype=float)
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
        # the gap of the origin's own arrivals (REAL's is of the grid node's)
        azimuthal_gap=_gaps(ev, az, n),
    )
    return T.new_events(
        "real",
        origins,
        picks.assign(time=ns),
        arrival_origin=ev,
        arrival_pick=rows,
        phase=kind[rows],
        time_residual=out["pick_residual"],
        # QuakeML's degrees, REAL's arc
        distance=out["pick_distance"] / _M_PER_DEGREE,
        azimuth=az,
    )


def _gaps(event: np.ndarray, azimuth: np.ndarray, n: int) -> np.ndarray:
    """The largest azimuthal gap (degrees) between the ``azimuth`` of each
    of the ``n`` events (``event``: the event of each azimuth)."""
    gaps = np.full(n, 360.0)
    order = np.lexsort((azimuth, event))
    event, azimuth = event[order], azimuth[order]
    bounds = np.flatnonzero(np.diff(event)) + 1
    for e, a in zip(np.split(event, bounds), np.split(azimuth, bounds), strict=True):
        if len(a):
            gaps[e[0]] = np.diff(np.append(a, a[0] + 360.0)).max()
    return gaps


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
    nearest node. The velocities must be constant (straight rays); the
    table of a layered model is `seis.taup.travel_time_table()`'s, whose
    layout this one has and which REAL reads as it is: its vertical
    slownesses are derived from the ray parameters and takeoff angles as
    REAL's table script does.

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
        ``time`` (s), ``ray_parameter`` (s/m, dT/d distance),
        ``vertical_slowness`` (s/m, dT/d source depth), ``takeoff_angle``
        (degrees from the downward vertical at the source) and
        ``incidence_angle`` (degrees from the vertical at the receiver) on
        the dims (phase, distance, depth): phases ``"P"`` and ``"S"``,
        distances and depths in m; attrs ``vp0`` and ``vs0`` (m/s), the
        window velocities of a constant model.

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
    limit = LIMITS["max_table_nodes"]
    if nx * nz > limit:
        raise ValueError(f"the table would have {nx * nz} nodes; at most {limit}")
    distance = np.arange(nx) * float(distance_spacing)
    depth = np.arange(nz) * float(depth_spacing)
    x, z = np.meshgrid(distance, depth, indexing="ij")
    r = np.hypot(x, z)
    # (at the receiver itself, the vertical ray: 1/v down)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = np.where(r > 0, x / r, 0.0)
        cz = np.where(r > 0, z / r, 1.0)
    # straight rays up from the source: the angle from the vertical at the
    # receiver, and its supplement from the downward vertical at the source
    incidence = np.degrees(np.arctan2(x, z))
    slowness = 1.0 / np.array([vp, vs])[:, None, None]
    data = {
        "time": r * slowness,
        "ray_parameter": cx * slowness,
        "vertical_slowness": cz * slowness,
        "takeoff_angle": np.broadcast_to(180.0 - incidence, (2, nx, nz)),
        "incidence_angle": np.broadcast_to(incidence, (2, nx, nz)),
    }
    return xr.Dataset(
        {k: (_TABLE_DIMS, np.array(v)) for k, v in data.items()},
        coords={"phase": list(_TABLE_PHASES), "distance": distance, "depth": depth},
        attrs={"vp0": vp, "vs0": vs},
    )
