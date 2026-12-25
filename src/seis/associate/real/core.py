"""Phase association with REAL."""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis._seis import real as _real
from seis.associate._picks import (
    constant_velocities,
    new_associations,
    prepare,
    relative_inputs,
    warn_depth_edges,
    warn_no_event,
)
from seis.citations import cite
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import each, floats, positive
from seis.core._params import (
    Defaults,
    check_settings,
    compiled_names,
    takes_settings,
)
from seis.core.stations import StationsLike, receiver_elevation
from seis.core.velocity import _read_1d, check_layered_model, velocity_at
from seis.taup import travel_time_table
from seis.warnings import EventSkippedWarning, PickSkippedWarning

#: The parameters of the binding that are options of `associate()`.
_OPTIONS = (
    "horizontal_spacing",
    "max_depth",
    "depth_spacing",
    "max_station_distance",
    "min_picks",
    "min_p_picks",
    "min_s_picks",
    "max_rms",
)

SETTINGS = Defaults({k: v for k, v in _real.DEFAULTS.items() if k not in _OPTIONS})
"""
The ``settings`` of `associate()` and their defaults, under REAL's own names,
velocities in m/s, times in s and angles in degrees. Give only those that you
change. The function's docstring says what each one does.
"""

#: Metres of a degree of arc (REAL's 111.19 km).
_M_PER_DEGREE = float(_real.M_PER_DEGREE)

#: A smaller ``search_radius`` (m) is one in REAL's degrees, or in km.
_SHORTEST_RADIUS = 100.0

#: The widest default ``horizontal_spacing`` (m). S needs 1.2 s for it; from 5 km on
#: the origin times of an event's picks scatter by more than ``max_rms``.
_WIDEST_SPACING = 4_000.0


def _floats(rows: pd.DataFrame, column: str) -> np.ndarray:
    return rows[column].to_numpy(dtype=np.float64, na_value=np.nan)


def _vertical_slowness(rows: pd.DataFrame) -> np.ndarray:
    """
    The vertical slowness (s/m, dT/d source depth) of the rows of a phase of
    `seis.taup.travel_time_table()`, from the ray parameter ``p`` and the takeoff
    angle ``i`` as REAL's table script does, ``-p / tan(i)``.

    That is ``-cos(i) u`` with ``u = p / sin(i)`` the slowness at the
    source, which a vertical ray (distance 0: ``p = 0``, ``sin(i) = 0``)
    does not give; there ``u`` is that of the nearest ray from the same
    depth (a node with an arrival), so that the vertical slowness is the
    source's ``u`` as well.
    """
    depth = _floats(rows, "depth")
    n = int(np.count_nonzero(depth == depth[0]))  # (the distances)
    takeoff, p, time = (
        _floats(rows, c).reshape(-1, n)
        for c in ("takeoff_angle", "ray_parameter", "travel_time")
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


def _windows(model: pd.DataFrame, depth_max: float) -> dict[str, float]:
    """REAL's average velocities ``vp0`` and ``vs0`` (m/s) of a layered
    ``model``: those of a vertical ray from ``depth_max`` to sea level."""
    ends = np.r_[0.0, model["depth"], depth_max or 1.0]
    ends = np.unique(ends.clip(0.0, ends[-1]))
    thickness, middle = np.diff(ends), (ends[1:] + ends[:-1]) / 2
    return {
        f"v{phase.lower()}0": float(
            thickness.sum() / (thickness / velocity_at(model, middle, phase)).sum()
        )
        for phase in ("P", "S")
    }


def _directions(latitude, longitude) -> np.ndarray:
    """The unit vectors (rows) from the centre of a sphere to places (degrees)."""
    lat, lon = np.radians(np.atleast_1d(latitude)), np.radians(np.atleast_1d(longitude))
    return np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


def _reach(places: pd.DataFrame, params: dict) -> float:
    """
    How far (m) a station may be from a place where REAL looks for an event: its
    grid is ``search_radius`` wide on each side of a station, or of ``latref0``
    and ``lonref0``, and the refined location goes two of its steps further.
    """
    lat, lon = places["latitude"].to_numpy(), places["longitude"].to_numpy()
    each("stations.latitude", lat, np.abs(lat) <= 90, "must be between -90 and 90")
    stations = centres = _directions(lat, lon)
    latitudes = lat
    if params.get("latref0") is not None:
        centres = _directions(params["latref0"], params["lonref0"])
        latitudes = np.array([params["latref0"]])
    cosine = min((stations @ centre).min() for centre in centres)
    farthest = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))) * _M_PER_DEGREE
    step = params["horizontal_spacing"] or params["search_radius"] / 5
    half = params["search_radius"] + 3 * step
    # (its width in longitude is that of the stations' mean latitude)
    nearest = max(np.abs(latitudes).min() - half / _M_PER_DEGREE, 0.0)
    wide = np.cos(np.radians(nearest)) / np.cos(np.radians(lat.mean()))
    reach = farthest + half * np.hypot(1.0, max(wide, 1.0))
    # REAL measures between geocentric latitudes, which are up to 0.7 % farther
    # apart than the geographic ones here.
    return min(1.01 * reach, 180 * _M_PER_DEGREE)


def _times(model: pd.DataFrame, places: pd.DataFrame, params: dict, legacy: bool):
    """
    The binding's table of the travel times of a layered ``model``
    (`seis.taup.travel_time_table()`), as fine and as far as the search needs:
    nodes at half the spacing of the sources tried, whichever is smaller, down
    to ``depth_max`` and out to `_reach()`. Between the nodes REAL corrects the
    times by their slownesses.
    """
    horizontal = params["horizontal_spacing"] or params["search_radius"] / 5
    spacing = min(horizontal, params["depth_spacing"]) / 2
    reach, bottom = _reach(places, params), params["max_depth"]
    if legacy:
        # (REAL doesn't use the last 0.05 degrees of a table)
        reach += 0.06 * _M_PER_DEGREE
    if (reach / spacing + 2) * (bottom / spacing + 2) > _real.LIMITS["max_table_nodes"]:
        raise ValueError(
            "horizontal_spacing, depth_spacing: too small for travel times out to "
            f"{reach:.0f} m and down to {bottom:g} m, got {2 * spacing:g} m"
        )
    table = travel_time_table(
        model,
        grid_spacing=spacing,
        distance_max=reach,
        depth_max=max(bottom, spacing),
    )
    if legacy:
        # REAL reads its table as if it began one step out, as its own does.
        table = table[table["distance"] > 0]
    p, s = (table[table["phase"] == phase] for phase in ("P", "S"))
    columns = [_floats(p, "distance"), _floats(p, "depth")]
    for name in ("travel_time", "ray_parameter"):
        columns += [_floats(p, name), _floats(s, name)]
    columns += [_vertical_slowness(p), _vertical_slowness(s)]
    return _real.TravelTimeTable(*columns)


#: REAL's last pick time (s after the midnight of its day, ``MAXTIME``).
_MAXTIME = 2_700_000.0


def _weights(picks: pd.DataFrame, use: np.ndarray) -> np.ndarray:
    """The weight of each pick: its ``probability``, 1 where it has none or is not
    in ``use``."""
    if "probability" not in picks.columns:
        return np.ones(len(picks))
    w = floats(picks["probability"].where(use), "picks.probability")
    each("picks.probability", w, ~np.isinf(w), "must be finite, or missing")
    return np.where(np.isnan(w), 1.0, w)


def _warn_events(out: dict) -> None:
    """One `EventSkippedWarning` where ``nxd`` or ``max_rms`` leave no event of a
    binding's result, and one `SearchEdgeWarning` for events at the deepest depth
    searched."""
    resolved = out["resolved"]
    far, spread = resolved["n_too_far"], resolved["n_spread"]
    if far + spread and not len(out["time"]):
        rules = {
            "nearest station beyond nxd times max_station_distance": far,
            "origin times of the picks apart by more than max_rms (raise it, or give "
            "a finer horizontal_spacing)": spread,
        }
        reasons = "; ".join(f"{rule}: {k}" for rule, k in rules.items() if k)
        _warn.warn(
            EventSkippedWarning,
            f"no events: all {far + spread} candidates left out: {reasons}",
        )
    # (the relocation stops at the deepest depth itself)
    warn_depth_edges(out["depth"], 0.0, resolved["max_depth"], within=1.0)


@cite("zhang2019real", "zhang2022locflow", "ingber1989", "crotwell1999")
@compiled_names(max_depth="depth_max")
@takes_settings(SETTINGS)
def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike | tuple[float, float],
    *,
    search_radius: float,
    horizontal_spacing: float | None = None,
    depth_max: float = 20_000.0,
    depth_spacing: float = 2_000.0,
    max_station_distance: float | None = None,
    min_picks: int = 8,
    min_p_picks: int = 3,
    min_s_picks: int = 0,
    max_rms: float = 0.5,
    settings: Mapping | None = None,
) -> T.EventTables:
    """
    Put the picks of many stations together into events.

    REAL (Zhang et al., 2019) takes each P pick as the first of an event,
    tries a grid of sources around its station for the one that explains the
    most picks, and refines the location.

    Parameters
    ----------
    picks : pandas.DataFrame
        A pick table, as a picker of `seis.pick` gives it: ``network``,
        ``station``, ``phase_hint`` and ``time``. P and S first arrivals
        (``Pg``, ``Sn`` ...) are used. Of two close picks of a station and
        phase the one with the larger ``probability`` counts, if there is such
        a column.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    velocity_model : pandas.DataFrame, str, PathLike or tuple of float
        A 1D model (`seis.core.velocity.layered_model()`), the path of a file
        of one, or constant velocities, ``(vp, vs)`` (m/s).
    search_radius : float
        How far (m) around the station of the first P pick the event is
        searched: about the distance between stations, such as 40000 for a
        regional network.
    horizontal_spacing : float, optional
        Horizontal spacing (m) of the sources tried; a fifth of
        ``search_radius``, and at most 4000, if not given.
    depth_max : float, default 20000.0
        Deepest source tried (m below sea level). The first is at 0.
    depth_spacing : float, default 2000.0
        Vertical spacing (m) of the sources tried.
    max_station_distance : float, optional
        Farthest station (m) from a source whose picks count, more the nearer
        they are; the extent of the network if not given. ``inf`` is no limit, and
        gives all stations nearly the same weight.
    min_picks : int, default 8
        Fewest picks of an event, P and S together.
    min_p_picks, min_s_picks : int, default 3 and 0
        Fewest P picks and S picks of an event.
    max_rms : float, default 0.5
        Largest scatter (s) of the origin times that the picks of an event give:
        the root of their mean squared difference from the median, over one less
        than their number.
    settings : dict, optional
        REAL's other parameters by its own names, only those you change, such as
        ``{"tint": 10.0}``:

        - ``tint``, default 0: Of two events closer in time (s), one is left out:
          the one whose picks have less weight, or with about the same weight more
          scatter. Never less than ``nrt`` times the time of S across a cell of the
          grid, so that 0 leaves out close events too.
        - ``gap``, default 360: Largest azimuthal gap (degrees) of an event; 360 is
          no limit.
        - ``nxd``, default None: Largest distance of the nearest station from an
          event, its depth included, as a share of ``max_station_distance``; None:
          no limit.
        - ``nrt``, default 1.2: Width of the time windows in which a source finds
          its picks, in units of the time across a cell of the grid.
        - ``drt``, default 0: The P picks within so many windows of an event start
          no search of their own; with 0 only its first.
        - ``dtps``, default 0.1: An S pick is at least so much (s) after the
          station's P pick.
        - ``rsel``, default 4: The final picks of an event are within so many
          standard deviations of their times.
        - ``rweig``, default 0.85: Smallest mean weight of an event's picks, which
          falls with the distance of the station.
        - ``rnps``, default 2: ``rweig`` counts for events of at most so many times
          ``min_picks`` picks.
        - ``vp0``, default None: Average P velocity (m/s), from which the time
          windows follow; None: that of a vertical ray from ``depth_max`` to sea
          level.
        - ``vs0``, default None: Average S velocity (m/s), as ``vp0`` for P.
        - ``s_vp0``, default None: P velocity (m/s) between sea level and the
          stations; None: ``vp0``, whether given or not.
        - ``s_vs0``, default None: S velocity (m/s) between sea level and the
          stations; None: ``vs0``.
        - ``ielev``, default True: Use the elevations of the stations.
        - ``latref0``, default None: Search around this latitude (degrees) and
          ``lonref0``, not the station of the first P pick.
        - ``lonref0``, default None: The longitude (degrees), with ``latref0``.
        - ``SAnum``, default 1000: Trials of each of the two stages of the refined
          location; 0 leaves the event at the source tried.
        - ``SAcoef``, default 0.99: How slowly the trials close in.
        - ``seed``, default 0: Seed of the trials.

    Returns
    -------
    seis.core.EventTables
        The events, in order of time, each with an origin, its RMS residual,
        and its picks, for any function that takes a catalog
        (`seis.core.to_catalog()` makes an ObsPy catalog of them).

    Examples
    --------
    ```python
    import seis.associate.real as real
    from seis import examples

    ex = examples.load()
    picks = ex.catalog.picks.drop(columns="event_id")
    events = real.associate(picks, ex.inventory, ex.model, search_radius=40_000.0)
    print(len(events.events), "events,", len(events.picks), "picks")
    ```

    More in the [REAL guide](../user-guide/real.qmd).
    """
    return run(
        picks,
        stations,
        velocity_model,
        settings=settings,
        search_radius=search_radius,
        horizontal_spacing=horizontal_spacing,
        depth_max=depth_max,
        depth_spacing=depth_spacing,
        max_station_distance=max_station_distance,
        min_picks=min_picks,
        min_p_picks=min_p_picks,
        min_s_picks=min_s_picks,
        max_rms=max_rms,
    )


def run(
    picks,
    stations,
    velocity_model,
    *,
    settings,
    depth_max,
    legacy_real: bool = False,
    **options,
) -> T.EventTables:
    """`associate()`, or `legacy.associate()`; the other ``options`` go to the
    binding as they are."""
    settings = check_settings(settings, SETTINGS)
    if settings.get("SAnum") == 0:
        settings = check_settings(settings, SETTINGS, ("SAcoef", "seed"), "SAnum 0")
    if settings.get("ielev") is False:
        settings = check_settings(settings, SETTINGS, ("s_vp0", "s_vs0"), "ielev False")
    params = options | {"max_depth": depth_max} | settings
    # Bad values fail before the picks are read.
    positive("max_rms", params["max_rms"])
    _real.check_params(**params)
    if params["search_radius"] < _SHORTEST_RADIUS:
        raise ValueError(
            f"search_radius: must be in metres and at least {_SHORTEST_RADIUS:g}, got "
            f"{params['search_radius']:g}"
        )
    # (None is a fifth of the radius, which Rust takes in degrees as REAL does.)
    wide = params["search_radius"] / 5 > _WIDEST_SPACING
    if params["horizontal_spacing"] is None and wide and not legacy_real:
        params["horizontal_spacing"] = _WIDEST_SPACING
    if not isinstance(velocity_model, tuple | list):
        # (`travel_time_table()` warns of one in km.)
        velocity_model = check_layered_model(
            _read_1d(velocity_model, "REAL", "give a 1D model")
        )
        # Depths are from sea level, so what the model has above it is left out:
        # REAL moves the stations there itself.
        velocity_model = velocity_model[
            velocity_model["depth"].shift(-1, fill_value=np.inf) > 0
        ]
        velocity_model = velocity_model.assign(
            depth=velocity_model["depth"].clip(lower=0.0)
        )
        speeds = velocity_model[["vp", "vs"]].drop_duplicates()
        if len(speeds) == 1:
            velocity_model = tuple(speeds.iloc[0])
    if not isinstance(velocity_model, pd.DataFrame):
        velocity_model = constant_velocities(velocity_model)
    prepared = prepare(picks, stations)
    picks, use, places = prepared.picks, prepared.use, prepared.stations
    if not len(places):
        return T.EventTables()
    if isinstance(velocity_model, pd.DataFrame):
        params = _windows(velocity_model, params["max_depth"]) | params
        model = _times(velocity_model, places, params, legacy_real)
    else:
        model = velocity_model
    seconds, phase, reference = relative_inputs(
        prepared.kind, picks["time"].to_numpy(), use, midnight=True
    )
    if legacy_real:
        _warn.warn_events(
            PickSkippedWarning,
            "more than 2,700,000 s (31.25 days) after the first midnight left out, as "
            "in REAL (a station's picks listed after one may go too)",
            np.flatnonzero(use & (seconds > _MAXTIME)),
            noun="pick(s)",
        )
    out = _real.associate(
        places["latitude"].to_numpy(dtype=np.float64),
        places["longitude"].to_numpy(dtype=np.float64),
        np.ascontiguousarray(receiver_elevation(places), dtype=np.float64),
        seconds[use],
        prepared.station[use],
        phase[use],
        _weights(picks, use)[use],
        model=model,
        station_network=places["network"].tolist(),
        station_code=places["station"].tolist(),
        legacy_real=legacy_real,
        **params,
    )
    if not len(out["time"]):
        warn_no_event(prepared, options)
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
    origins = origins.assign(standard_error=out["rms"])
    # QuakeML's degrees, REAL's arc
    arrivals["distance"] = out["pick_distance"] / _M_PER_DEGREE
    return T.new_events("real", origins, picks, **arrivals)
