"""Phase association with REAL."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pandas as pd

import seis.io as sio
from seis._seis import real as _real
from seis.associate._picks import (
    new_associations,
    prepare,
    relative_inputs,
    unique_ids,
    usable_picks,
    warn_depth_edges,
)
from seis.citations import cite
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import as_1d, floats, positive, require_columns
from seis.core._params import Defaults, reject_unknown
from seis.core.geo import azimuthal_gaps
from seis.core.select import rejected, warn_rejected
from seis.core.stations import (
    StationsLike,
    receiver_elevation,
    warn_sea_level,
)
from seis.core.times import from_seconds
from seis.core.traveltime import _nodes
from seis.core.velocity import check_layered_model, is_layered, require_1d
from seis.warnings import EventSkippedWarning, MissingStationWarning, PickSkippedWarning

DEFAULTS = Defaults(dict(_real.DEFAULTS))
"""
Settings of the association, from the Rust binding (read-only;
``dict(DEFAULTS)`` is a mutable copy), in SI units: lengths in m
(``search_radius``, ``horizontal_spacing`` and ``max_station_distance``
along the surface, at REAL's 111.19 km a degree; ``max_depth`` and
``depth_spacing`` below sea level), velocities in m/s, times in s, angles
and positions in degrees. ``None`` is computed from the data (see
`associate_arrays()`). The pick thresholds, ``std0``, ``dtps``, ``nrt``,
``drt`` and ``rsel`` are the settings of LOC-FLOW for
machine-learning picks (Zhang et al., 2022).
"""

#: Metres of a degree of arc (REAL's 111.19 km).
_M_PER_DEGREE = float(_real.M_PER_DEGREE)

#: A smaller ``search_radius`` (m) is one in REAL's degrees.
_SHORTEST_RADIUS = 100.0

#: What to do instead of giving REAL a 3D velocity model.
_ONLY_1D = "give a (vp, vs) pair"

#: Where a layered model goes: its table.
_LAYERED = (
    "REAL takes constant velocities, a (vp, vs) pair, or a travel-time table; "
    "give a layered model's table, seis.taup.travel_time_table(model, "
    "max_distance=..., max_depth=...), with vp0 and vs0 (or REAL's own table "
    "file through seis.associate.real.io.read_travel_time_table())"
)

#: The phases REAL reads of a travel-time table, and the columns it needs
#: beside a vertical slowness or a takeoff angle.
_TABLE_PHASES = ("P", "S")
_TABLE_COLUMNS = ("phase", "depth", "distance", "time", "ray_parameter")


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
    "horizontal_spacing",
    "max_depth",
    "depth_spacing",
    "search_center",
    "latitude_center",
    "max_station_distance",
    "max_azimuthal_gap",
    "min_interevent_time",
    "min_p_picks",
    "min_s_picks",
    "min_picks",
    "min_p_and_s_picks",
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


def _constant(model) -> tuple[float, float]:
    """The velocities of a 1D model with constant ``vp`` and ``vs``;
    ``ValueError`` for a layered or a 3D one."""
    require_1d(model, "REAL", _ONLY_1D)
    if not is_layered(model):
        raise TypeError(
            "velocity_model: must be a (vp, vs) pair (m/s), a constant 1D model "
            "(seis.core.velocity.layered_model()) or, to associate, a travel-time "
            f"table (travel_time_table()), got {type(model).__name__}"
        )
    model = check_layered_model(model)
    vp, vs = model["vp"].to_numpy(), model["vs"].to_numpy()
    if (vp != vp[0]).any() or (vs != vs[0]).any():
        raise ValueError(f"the velocity model has layers: {_LAYERED}")
    return float(vp[0]), float(vs[0])


def _table_rows(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    The rows of a travel-time table that REAL reads, by phase, each depth by
    depth over the distances. ``ValueError`` unless they are a full grid, the
    same for P and S.
    """
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            "a travel-time table is a pandas.DataFrame with a row for each node, "
            f"not {type(table).__name__}"
        )
    missing = [c for c in _TABLE_COLUMNS if c not in table]
    if "vertical_slowness" not in table and "takeoff_angle" not in table:
        missing.append("vertical_slowness (or takeoff_angle)")
    if missing:
        raise ValueError(f"the travel-time table has no column {', '.join(missing)}")
    names = table["phase"].to_numpy(dtype=object)
    missing = [p for p in _TABLE_PHASES if not (names == p).any()]
    if missing:
        raise ValueError(
            f"the travel-time table has no phase {missing} (its phases: "
            f"{sorted({str(n) for n in names})}); REAL reads P and S"
        )
    read = np.isin(names, _TABLE_PHASES)
    names, table = names[read], table[read]
    axes = {}
    for name in ("distance", "depth"):
        labels = _floats(table, name)
        if not np.isfinite(labels).all():
            raise ValueError(f"the travel-time table's {name} must be finite")
        axes[name] = np.unique(labels, return_inverse=True)
    (distance, column), (depth, row) = axes["distance"], axes["depth"]
    nodes = len(distance) * len(depth)
    out = {}
    for phase in _TABLE_PHASES:
        here = names == phase
        node = row[here] * len(distance) + column[here]
        order = np.argsort(node, kind="stable")
        found = node[order]
        off = np.flatnonzero(found != np.arange(len(found)))
        first = int(off[0]) if len(off) else len(found)
        if first < max(nodes, len(found)):
            twice = first < len(found) and found[first] < first
            z, x = divmod(first - twice, len(distance))
            raise ValueError(
                "the travel-time table is not a full grid: it has "
                f"{'more than one' if twice else 'no'} row of {phase} at distance "
                f"{distance[x]:g} m and depth {depth[z]:g} m; each phase needs one "
                "for every distance at every depth"
            )
        out[phase] = table[here].iloc[order]
    if nodes > LIMITS["max_table_nodes"]:
        raise ValueError(
            f"the travel-time table has {nodes} nodes; at most "
            f"{LIMITS['max_table_nodes']}"
        )
    return out


def _floats(rows: pd.DataFrame, column: str) -> np.ndarray:
    return rows[column].to_numpy(dtype=np.float64, na_value=np.nan)


def _vertical_slowness(rows: pd.DataFrame) -> np.ndarray:
    """
    The vertical slowness (s/m, dT/d source depth) of the rows of a phase
    (`_table_rows()`): their own, or, in a table of
    `seis.taup.travel_time_table()`, derived from the ray parameter ``p`` and
    the takeoff angle ``i`` as REAL's table script does, ``-p / tan(i)``.

    That is ``-cos(i) u`` with ``u = p / sin(i)`` the slowness at the
    source, which a vertical ray (distance 0: ``p = 0``, ``sin(i) = 0``)
    does not give; there ``u`` is that of the nearest ray from the same
    depth (a node with an arrival), so that the vertical slowness is the
    source's ``u`` as well.
    """
    if "vertical_slowness" in rows:
        return _floats(rows, "vertical_slowness")
    depth = _floats(rows, "depth")
    n = int(np.count_nonzero(depth == depth[0]))  # (the distances)
    takeoff, p, time = (
        _floats(rows, c).reshape(-1, n)
        for c in ("takeoff_angle", "ray_parameter", "time")
    )
    takeoff = np.radians(takeoff)
    sin, cos = np.sin(takeoff), np.cos(takeoff)
    vertical = np.abs(sin) < 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(vertical | ~np.isfinite(time), np.nan, p / sin)
        values = -p / np.tan(takeoff)
    # the slowness of the nearest ray from the same depth (NaN if none)
    index = np.arange(n)
    known = ~np.isnan(u)
    before = np.maximum.accumulate(np.where(known, index, -1), axis=-1)
    after = np.minimum.accumulate(np.where(known, index, n)[..., ::-1], axis=-1)
    after = after[..., ::-1]
    use_before = (before >= 0) & ((after == n) | (index - before <= after - index))
    take = np.where(use_before, before, after)
    padded = np.concatenate([u, np.full((len(u), 1), np.nan)], axis=-1)
    near = np.take_along_axis(padded, np.where(take < 0, n, take), axis=-1)
    return np.where(vertical, -cos * near, values).ravel()


def _check_nodes(name: str, rows: pd.DataFrame, values, complete: bool) -> None:
    """``ValueError`` naming the first of the ``rows`` of a phase whose
    ``values`` are infinite, or NaN when the table must be ``complete``."""
    bad = np.isinf(values) | (complete & np.isnan(values))
    if bad.any():
        k = int(np.argmax(bad))
        node = rows.iloc[k]
        why = (
            "legacy_real and REAL's table file need every node (REAL has no node "
            "without an arrival)"
            if complete
            else "NaN marks a node without the arrival; other values must be finite"
        )
        raise ValueError(
            f"the travel-time table's {name} is {values[k]:g} at distance "
            f"{node['distance']:g} m and depth {node['depth']:g} m; {why}"
        )


def _table_columns(
    by_phase: dict[str, pd.DataFrame], complete: bool = False
) -> list[np.ndarray]:
    """
    REAL's table columns (SI) of the rows of each phase (`_table_rows()`):
    distance, depth, then the P and S times, ray parameters and vertical
    slownesses. NaN marks a node without the arrival; ``complete`` refuses
    such nodes.
    """
    rows = by_phase["P"]
    if "vertical_slowness" not in rows:
        for p, t in by_phase.items():
            _check_nodes(f"{p} takeoff_angle", t, _floats(t, "takeoff_angle"), False)
    columns = [_floats(rows, "distance"), _floats(rows, "depth")]
    for column, get in (
        ("time", lambda t: _floats(t, "time")),
        ("ray_parameter", lambda t: _floats(t, "ray_parameter")),
        ("vertical_slowness", _vertical_slowness),
    ):
        for p, t in by_phase.items():
            values = get(t)
            _check_nodes(f"{p} {column}", t, values, complete)
            columns.append(values)
    return [np.ascontiguousarray(c) for c in columns]


def _model(velocity_model, legacy: bool):
    """The binding's model of ``velocity_model``: a ``(vp, vs)`` tuple or
    a `seis.associate.real` travel-time table, and the table's ``vp0``
    and ``vs0`` attributes (m/s, None without them)."""
    if isinstance(velocity_model, (tuple, list)) and len(velocity_model) == 2:
        vp, vs = (float(v) for v in velocity_model)
        return (vp, vs), {}
    model = sio.as_velocity_model(velocity_model, program="REAL", only_1d=_ONLY_1D)
    if is_layered(model) and not {"time", "distance"}.isdisjoint(model):
        attrs = {k: float(model.attrs[k]) for k in ("vp0", "vs0") if k in model.attrs}
        columns = _table_columns(_table_rows(model), complete=legacy)
        return _real.TravelTimeTable(*columns), attrs
    return _constant(model), {}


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
    velocity_model : tuple, pandas.DataFrame or path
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
        _warn.warn_events(PickSkippedWarning, _LATE, rows, noun="pick(s)")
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
        station_network=station_network,
        station_code=station_code,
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
        raise ValueError(f"{name}: must be one-dimensional, got {a.ndim}-dimensional")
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
    _warn.warn_events(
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
        raise ValueError(f"{name}: must hold integers (of int64's range)")
    out = as_1d(a, np.int64, name)
    assert out is not None
    return out


def _weights(picks: pd.DataFrame) -> np.ndarray:
    """The weight of each pick: its ``probability``, else 1."""
    if "probability" not in picks.columns:
        return np.ones(len(picks))
    w = pd.to_numeric(picks["probability"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(w), w, 1.0)


def _warn_events(out: dict) -> None:
    """One `EventSkippedWarning` when more than one in ten candidate events
    of a binding's result were left out by ``nxd`` or ``std0``, and one
    `SearchEdgeWarning` for events at the deepest depth searched."""
    resolved, n = out["resolved"], len(out["time"])
    far, spread = resolved["n_too_far"], resolved["n_spread"]
    lost = far + spread
    if lost > 0.1 * (n + lost):
        rules = {
            "nearest station beyond nxd times the stations' extent": far,
            "spread of the origin times above std0 (raise it, or give a finer "
            "horizontal_spacing)": spread,
        }
        reasons = "; ".join(f"{rule}: {k}" for rule, k in rules.items() if k)
        _warn.warn(
            EventSkippedWarning,
            f"{lost} of {n + lost} candidate events left out: {reasons}",
        )
    bottom = resolved["max_depth"]
    # (the relocation stops at the deepest depth itself)
    warn_depth_edges(out["depth"], "max_depth", 0.0, bottom, within=1.0)


def _check_model_params(params: Mapping, function: str) -> dict:
    """The settings, checked before any data is read; ``ValueError`` for a
    ``search_radius`` in degrees."""
    settings = _settings(params, function)
    _real.check_params(**settings)
    # (the binding has checked that it is a number, of whatever type)
    radius = float(settings.get("search_radius", _SHORTEST_RADIUS))
    if radius < _SHORTEST_RADIUS:
        raise ValueError(
            f"search_radius: must be in metres and at least {_SHORTEST_RADIUS:g}, got "
            f"{radius:g} (REAL's option is in degrees: {radius:g} degrees are "
            f"{radius * _M_PER_DEGREE:.0f} m)"
        )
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
    picks, rejected ones (``evaluation_status``, where ``picks`` has it),
    picks without a time and picks at unknown stations are left out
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
    velocity_model : tuple, pandas.DataFrame or path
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
        For picks that are not P or S first arrivals or have no time, for
        rejected picks, and with ``legacy_real`` for picks after REAL's
        2,700,000 s.
    MissingStationWarning
        For picks at stations not in ``stations``.
    MissingElevationWarning
        For stations without an elevation, taken at sea level.
    EventSkippedWarning, SearchEdgeWarning
        As `associate()`.

    See Also
    --------
    associate_arrays : Gives the raw arrays.
    """
    settings = _check_model_params(params, "associate_tables")
    require_columns(stations, ("id", "latitude", "longitude", "elevation"), "stations")
    require_columns(picks, ("station", "phase", "time"), "picks")
    index = unique_ids(stations["id"].astype(str))
    picks = picks.reset_index(drop=True)
    kind, ns, ok = usable_picks(picks["phase"], picks["time"])
    pick_ids = picks["station"].astype(str)
    station = index.get_indexer(pick_ids)
    _warn.warn_events(
        MissingStationWarning,
        "without station information left out",
        pick_ids[ok & (station < 0)],
        noun="station(s) with picks",
    )
    bad = rejected(picks)
    warn_rejected(picks.loc[ok & bad, "station"])
    use = ok & ~bad & (station >= 0)
    seconds, phase, reference = relative_inputs(kind, ns, use, midnight=True)
    _warn_skipped(picks["phase"], ~ok, use & _legacy(settings) & (seconds > _MAXTIME))
    # the stations with picks, as `associate()` takes them (the defaults
    # of the search grid and cutoff come from them)
    used = np.unique(station[use])
    kept = stations.iloc[used]
    latitude, longitude, elevation = (
        floats(kept[c], f"stations.{c}") for c in ("latitude", "longitude", "elevation")
    )
    unknown = np.isnan(elevation)
    warn_sea_level(index[used][unknown])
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
        latitude,
        longitude,
        np.where(unknown, 0.0, elevation),
        seconds[use],
        row[station[use]],
        phase[use],
        _weights(picks)[use],
        velocity_model=velocity_model,
        **codes,
        **settings,
    )
    _warn_events(out)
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


@cite("zhang2019real", "zhang2022locflow", "ingber1989")
def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model,
    *,
    search_radius: float | None = None,
    horizontal_spacing: float | None = None,
    max_depth: float | None = None,
    depth_spacing: float | None = None,
    search_center: tuple[float, float] | None = None,
    latitude_center: float | None = None,
    max_station_distance: float | None = None,
    max_azimuthal_gap: float | None = None,
    min_interevent_time: float | None = None,
    min_p_picks: int | None = None,
    min_s_picks: int | None = None,
    min_picks: int | None = None,
    min_p_and_s_picks: int | None = None,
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
        (`seis.core.select.phase_kind()`); others, and rejected ones
        (``evaluation_status``), are left out with a `PickSkippedWarning`.
        Every reading of a station takes part: which of them are of one
        event is what the association finds.
    stations
        An Inventory (seis's or ObsPy's) or a station DataFrame
        (`seis.core.stations.channel_table()`). A station of the
        associator is a network and station code, at the receiver of its first
        location code with picks: two sensors of a station
        (location codes) count as one, and of their picks of one phase in one
        window that of the larger ``probability`` is used, else the earlier.
        Picks without coordinates (`seis.core.stations.StationLookup`) are left
        out with a `MissingStationWarning`, and picks of a sensor at another
        position give a `StationPositionWarning`.
    velocity_model
        A ``(vp, vs)`` pair of velocities (m/s; straight rays), a 1D model
        with constant velocities (`seis.core.velocity.layered_model()`, or the
        path of a model file), or a travel-time table
        (`travel_time_table()`, or REAL's own table file through
        `seis.associate.real.io.read_travel_time_table()`). Layered models
        raise ``ValueError``: give their table,
        `seis.taup.travel_time_table()`, with ``vp0`` and ``vs0``.
    search_radius : float, optional
        Half-width of the grid of trial hypocentres around the initiating
        station (m along the surface, at REAL's 111.19 km a degree; REAL's
        ``rx``). Default twice the median distance from a station to its
        nearest neighbour. Less than 100 m is refused as a radius in degrees.
    horizontal_spacing : float, optional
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
    max_station_distance : float, optional
        Picks of stations farther from a node are not counted (m;
        ``GCarc0``); ``inf`` is no limit (180 degrees), with constant velocities.
        Default the stations' extent (the distance across the corners of their latitude
        and longitude ranges, the longitudes taken about their mean), and at most the
        table's largest distance. A value given is used as given; one beyond the table
        is refused. With ``legacy_real``, as REAL: capped at the extent of REAL's
        corners and 0.05 degrees inside the table's ``-G`` extent.
    max_azimuthal_gap : float, optional
        Largest azimuthal gap of an event (degrees; ``gap``).
    min_interevent_time : float, optional
        Of candidate events closer in time, the one with more weighted
        picks is kept (s; ``tint``; at least ``nrt`` times the S window).
    min_p_picks, min_s_picks, min_picks, min_p_and_s_picks : int, optional
        Fewest P picks, S picks, picks and stations with both of an event
        (``np0``, ``ns0``, ``nps0``, ``npsboth0``).
    std0 : float, optional
        Largest spread of the origin times implied by an event's picks (s).
        On a grid coarser than some 8 km that of true events is larger: raise
        it to 2 there (by default, with stations more than 20 km apart).
    dtps : float, optional
        Smallest S minus P time of a station (s).
    nrt : float, optional
        Ratio of a pick's time window to the travel time across one grid
        cell.
    drt : float, optional
        After an event, picks within ``drt`` times the P window of its
        predicted P times stop initiating searches (ratio).
    nxd : float, optional
        Events whose nearest station is farther, with their depth, than
        ``nxd`` times the cutoff distance are dropped (ratio). Default no limit,
        and REAL's 0.5 with ``legacy_real``, which drops most events under a
        network of a few km, as they are deeper than it is wide.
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
        For picks that are not P or S first arrivals or have no time, for
        rejected picks, and with ``legacy_real`` for picks after REAL's
        2,700,000 s.
    MissingStationWarning
        For picks at stations without coordinates.
    StationPositionWarning
        For stations with picks of receivers at different positions: that of
        the first location code is used.
    MissingElevationWarning
        For stations without an elevation, taken at sea level.
    EventSkippedWarning
        When more than one in ten candidate events are left out by ``std0`` or
        ``nxd``, with the number by each.
    SearchEdgeWarning
        For events at the deepest depth searched (``max_depth``, or the last node
        with ``sanum=0``), and for a ``max_depth`` of less than 500 m.

    Examples
    --------
    Associate the picks of a synthetic dataset in a constant-velocity
    medium:

    ```python
    import seis.associate.real as real
    from seis.core.velocity import layered_model
    from seis.examples import make_synthetic

    model = layered_model([0.0], [6000.0], [3500.0])
    ds = make_synthetic(n_events=4, n_stations=16, model=model)
    picks = ds.catalog.picks.drop(columns="event_id")
    events = real.associate(picks, ds.inventory, (6000.0, 3500.0))
    print(len(events.events), "events")  # 4
    ```
    """
    keywords = DEFAULTS.collect(locals(), _KEYWORDS)
    settings = _check_model_params({**params, **keywords}, "associate")
    model, attrs = _model(velocity_model, _legacy(settings))
    prepared = prepare(picks, stations, MissingStationWarning)
    picks, use = prepared.picks, prepared.use
    seconds, phase, reference = relative_inputs(
        prepared.kind, picks["time"].to_numpy(), use, midnight=True
    )
    late = use & _legacy(settings) & (seconds > _MAXTIME)
    _warn_skipped(picks["phase_hint"], ~prepared.usable, late)
    first = prepared.stations
    if len(first) == 0:
        return T.EventTables()
    out = _real.associate(
        first["latitude"].to_numpy(dtype=np.float64),
        first["longitude"].to_numpy(dtype=np.float64),
        np.ascontiguousarray(receiver_elevation(first), dtype=np.float64),
        seconds[use],
        prepared.station[use],
        phase[use],
        _weights(picks)[use],
        model=model,
        station_network=first["network"].tolist(),
        station_code=first["station"].tolist(),
        **{**attrs, **settings},
    )
    _warn_events(out)
    event = out["pick_event"]
    origins, arrivals = new_associations(
        "real",
        prepared,
        reference,
        time=out["time"],
        latitude=out["latitude"],
        longitude=out["longitude"],
        depth=out["depth"],
        n_picks=out["n_picks"],
        event=event,
        pick=np.flatnonzero(use)[out["pick_row"]],
        residual=out["pick_residual"],
    )
    origins = origins.assign(
        used_station_count=origins["associated_station_count"],
        standard_error=out["rms"],
        # the gap of the origin's own arrivals (REAL's is of the grid node's)
        azimuthal_gap=azimuthal_gaps(event, arrivals["azimuth"], len(origins)),
    )
    # QuakeML's degrees, REAL's arc
    arrivals["distance"] = out["pick_distance"] / _M_PER_DEGREE
    return T.new_events("real", origins, picks, **arrivals)


@cite("zhang2019real")
def travel_time_table(
    velocity_model,
    *,
    max_distance: float,
    max_depth: float,
    distance_spacing: float = 1000.0,
    depth_spacing: float = 1000.0,
) -> pd.DataFrame:
    """
    A travel-time table of REAL for a velocity model.

    The table holds, for sources at depths 0 to ``max_depth`` and
    epicentral distances 0 to ``max_distance``, the P and S first-arrival
    times and their derivatives in distance (ray parameters) and depth
    (vertical slownesses), which REAL uses to correct the times of the
    nearest node. The velocities must be constant (straight rays); the
    table of a layered model is `seis.taup.travel_time_table()`'s, whose
    columns this one has and which REAL reads as it is: its vertical
    slownesses are derived from the ray parameters and takeoff angles as
    REAL's table script does.

    Parameters
    ----------
    velocity_model
        A ``(vp, vs)`` pair of velocities (m/s), or a 1D model with
        constant velocities (`seis.core.velocity.layered_model()`, or the path
        of a model file).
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
    pandas.DataFrame
        A row for each node: ``phase`` (``"P"`` or ``"S"``), ``depth`` of the
        source and ``distance`` (m), ``time`` (s), ``ray_parameter`` (s/m,
        dT/d distance), ``vertical_slowness`` (s/m, dT/d source depth),
        ``takeoff_angle`` (degrees from the downward vertical at the source)
        and ``incidence_angle`` (degrees from the vertical at the receiver).
        The rows go phase by phase and depth by depth over the distances. The
        attrs are ``vp0`` and ``vs0`` (m/s), the window velocities of a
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
        positive(name, v)
    if isinstance(velocity_model, (tuple, list)) and len(velocity_model) == 2:
        vp, vs = (float(v) for v in velocity_model)
        if not (vp > 0 and vs > 0 and np.isfinite(vp + vs)):
            raise ValueError(f"velocities: must be finite and positive, got {vp}, {vs}")
    else:
        model = sio.as_velocity_model(velocity_model, program="REAL", only_1d=_ONLY_1D)
        vp, vs = _constant(model)
    nx = int(np.floor(max_distance / distance_spacing + 1e-9)) + 1
    nz = int(np.floor(max_depth / depth_spacing + 1e-9)) + 1
    limit = LIMITS["max_table_nodes"]
    if nx * nz > limit:
        raise ValueError(f"the table would have {nx * nz} nodes; at most {limit}")
    distance = np.arange(nx) * float(distance_spacing)
    depth = np.arange(nz) * float(depth_spacing)
    x, z = np.meshgrid(distance, depth)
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
        "takeoff_angle": np.broadcast_to(180.0 - incidence, (2, nz, nx)),
        "incidence_angle": np.broadcast_to(incidence, (2, nz, nx)),
    }
    table = _nodes(_TABLE_PHASES, depth, distance)
    table = table.assign(**{k: v.ravel() for k, v in data.items()})
    table.attrs = {"vp0": vp, "vs0": vs}
    return table
