"""Phase association with Octo."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis._seis import octo as _octo
from seis.associate._picks import (
    layers_or_velocities,
    new_associations,
    prepare,
    relative_inputs,
    warn_depth_edges,
    warn_no_event,
)
from seis.associate.octo.models import (
    StationTables,
    TravelTimeModel,
    eikonal_table,
    search_area,
)
from seis.citations import cite
from seis.citations._bib import EIKONAL
from seis.core import tables as T
from seis.core._checks import each, not_negative, positive
from seis.core._params import (
    Defaults,
    check_settings,
    compiled_names,
    takes_settings,
)
from seis.core.earth import LayeredModel, ModelLike
from seis.core.geo import wrap_longitude
from seis.core.stations import (
    POSITION_TOLERANCE,
    StationsLike,
    receiver_elevation,
)

#: The parameters of the binding that are options of `associate()`.
_OPTIONS = ("min_picks", "min_p_picks", "min_s_picks", "max_residual")

SETTINGS = Defaults({k: v for k, v in _octo.DEFAULTS.items() if k not in _OPTIONS})
"""
The ``settings`` of `associate()` and their defaults, under PyOcto's own names,
lengths in m and times in s. Give only those that you change. The function's
docstring says what each one does.
"""

#: The settings of the travel times, which the association itself doesn't take.
_MODEL_SETTINGS = (
    "tolerance",
    "association_cutoff_distance",
    "location_cutoff_distance",
)


@cite("lomax2000", *EIKONAL)
@compiled_names(min_depth="depth_min", max_depth="depth_max")
@takes_settings(SETTINGS)
def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model: ModelLike | StationTables | None = None,
    *,
    velocity_p: float | None = None,
    velocity_s: float | None = None,
    margin: float = 20_000.0,
    depth_min: float = 0.0,
    depth_max: float = 40_000.0,
    min_picks: int = 8,
    min_p_picks: int = 3,
    min_s_picks: int = 0,
    max_residual: float = 1.5,
    settings: Mapping | None = None,
) -> T.EventTables:
    """
    Put the picks of many stations together into events.

    Octo, seis's port of PyOcto (Münchmeyer, 2024), searches space and time
    for the origins that explain the most picks, in ever smaller boxes.

    Parameters
    ----------
    picks : pandas.DataFrame
        A pick table, as a picker of `seis.pick` gives it: ``network``,
        ``station``, ``phase_hint`` and ``time``. P and S first arrivals
        (``Pg``, ``Sn`` ...) are used.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    velocity_model : LayeredModel, pandas.DataFrame, str or PathLike, optional
        The layers, with ``vs``: a model, a table or the path of a file. To search
        above stations, the tables of `station_tables()`.
    velocity_p, velocity_s : float, optional
        The P and S velocity (m/s) of the whole earth, in place of a ``velocity_model``.
    margin : float, default 20000.0
        How far (m) outside the network events are searched: beyond the
        westernmost, easternmost, southernmost and northernmost station.
    depth_min, depth_max : float, default 0.0 and 40000.0
        The depths searched (m below sea level, negative above it).
    min_picks : int, default 8
        Fewest picks of an event, P and S together.
    min_p_picks, min_s_picks : int, default 3 and 0
        Fewest stations of an event with a P pick, and with an S pick.
    max_residual : float, default 1.5
        How far (s) a pick may be from the time predicted for it, for the
        event to take it.
    settings : dict, optional
        PyOcto's other parameters by its own names, only those you change, such as
        ``{"min_interevent_time": 10.0}``:

        - ``min_interevent_time``, default 3: Of two events closer in time (s), the
          one with fewer picks is left out.
        - ``max_pick_overlap``, default 4: Of two events that share more picks, the
          one with fewer is left out.
        - ``tolerance``, default 2: How far (s) a pick may be from what a box of the
          search predicts to count for it. It may be smaller than ``max_residual``,
          which decides what the event takes.
        - ``association_cutoff_distance``, default None: A box counts only stations
          this close (m). It leaves no station out: the event found may have picks
          of farther ones.
        - ``location_cutoff_distance``, default None: The location uses only
          stations this close (m).
        - ``time_slicing``, default 1200: Length (s) of the slices of time searched
          one by one.
        - ``time_before``, default None: How far (s) each slice reaches back; None:
          the longest S travel time (P where there is no S) and ``tolerance``.
        - ``min_node_size``, default 10000: Size (m) of the boxes at which an event
          is tried.
        - ``min_node_size_location``, default 1500: Size (m) of the boxes at which
          its location ends.
        - ``min_pick_fraction``, default 0.25: Picks beyond the distance at which
          fewer of the stations have one do not count.
        - ``refinement_iterations``, default 3: How often an event is located and
          its picks are taken again.
        - ``location_split_depth``, default 6: How often the location halves a box
          at a time.
        - ``location_split_return``, default 4: How many of these it goes back up
          from the best one.
        - ``exponential_edt``, default False: Locate with a misfit that gives
          outliers little weight.
        - ``edt_pick_std``, default 1: Standard deviation (s) of the picks. No
          effect unless ``exponential_edt`` is True.
        - ``delta``, default 1000: Spacing (m) of the nodes of the travel-time table
          that is made of a layered model.

    Returns
    -------
    seis.core.EventTables
        The events, in order of time, each with a rough origin and its picks,
        for any function that takes a catalog (`seis.core.to_catalog()` makes
        an ObsPy catalog of them).

    Examples
    --------
    ```python
    import seis.associate.octo as octo
    from seis import examples

    ex = examples.load()
    picks = ex.catalog.picks.drop(columns="event_id")
    events = octo.associate(picks, ex.inventory, ex.model)
    print(len(events.events), "events,", len(events.picks), "picks")  # 12, 384
    ```

    More in the [Octo guide](../user-guide/octo.qmd).
    """
    return run(
        picks,
        stations,
        velocity_model,
        velocity_p,
        velocity_s,
        margin=margin,
        depth_range=(depth_min, depth_max),
        settings=settings,
        min_picks=min_picks,
        min_p_picks=min_p_picks,
        min_s_picks=min_s_picks,
        max_residual=max_residual,
    )


def run(
    picks,
    stations,
    velocity_model,
    velocity_p,
    velocity_s,
    *,
    margin,
    depth_range,
    settings,
    **options,
) -> T.EventTables:
    """`associate()`; ``options`` go to the binding as they are."""
    unused, given = (), ""
    if isinstance(velocity_model, StationTables) and velocity_p is velocity_s is None:
        unused = ("delta", "location_cutoff_distance")
        given = "station tables"
    else:
        velocity_model = layers_or_velocities(
            "Octo", velocity_model, velocity_p, velocity_s
        )
        if isinstance(velocity_model, tuple):
            unused, given = ("delta",), "constant velocities"
    settings = check_settings(settings, SETTINGS, unused, given)
    if not settings.get("exponential_edt"):
        unused, given = ("edt_pick_std",), "exponential_edt False"
        settings = check_settings(settings, SETTINGS, unused, given)
    fraction = settings.get("min_pick_fraction", 0.0)
    each("settings: min_pick_fraction", fraction, fraction <= 1, "must be at most 1")
    travel = {k: settings.pop(k) for k in _MODEL_SETTINGS if k in settings}
    travel = {"tolerance": SETTINGS["tolerance"], **travel}
    delta = settings.pop("delta", SETTINGS["delta"])
    time_before = settings.pop("time_before", None)
    params = options | settings
    # Bad values fail before the picks are read.
    not_negative("margin", margin)
    positive("max_residual", options["max_residual"])
    _octo.check_params(depth_range=depth_range, time_before=time_before, **params)
    prepared = prepare(picks, stations)
    places = prepared.stations
    if not len(places):
        return T.EventTables()
    depth = -receiver_elevation(places)
    projection, x, y, xlim, ylim, reach = search_area(places, margin)
    if isinstance(velocity_model, StationTables):
        _check_covered(velocity_model, *depth_range, reach)
        _check_receivers(velocity_model, places["key"], depth)
        model = velocity_model.model(places["key"], **travel)
    elif isinstance(velocity_model, LayeredModel):
        deepest = depth_range[1] + 2 * margin
        model = _table_model(velocity_model, reach, deepest, delta, travel)
        _check_search_top(model.datum, depth_range[0], depth)
    else:
        model = TravelTimeModel.homogeneous(*velocity_model, **travel)
    if time_before is None:
        time_before = _time_before(model, x, y, depth, xlim, ylim, depth_range)
        time_before += travel["tolerance"]
    seconds, phase, reference = relative_inputs(
        prepared.kind, prepared.picks["time"].to_numpy(), prepared.use
    )
    out = _octo.associate(
        x,
        y,
        np.ascontiguousarray(depth, dtype=np.float64),
        seconds,
        prepared.station,
        phase,
        model=model,
        xlim=xlim,
        ylim=ylim,
        depth_range=depth_range,
        time_before=time_before,
        **params,
    )
    if not len(out["time"]):
        warn_no_event(prepared, options)
    # (an event is at the centre of a node no larger than this)
    node = params.get("min_node_size_location", SETTINGS["min_node_size_location"])
    x, y = out["x"], out["y"]
    inside = np.min([x - xlim[0], xlim[1] - x, y - ylim[0], ylim[1] - y], axis=0)
    warn_depth_edges(
        out["depth"],
        *depth_range,
        within=node / 2,
        above=bool(depth.min() < depth_range[0] - node),
        outer=int((inside <= node / 2).sum()),
    )
    latitude, longitude = projection.to_latlon(out["x"], out["y"])
    origins, arrivals = new_associations(
        "octo",
        prepared,
        reference,
        time=out["time"],
        latitude=latitude,
        longitude=wrap_longitude(longitude),
        depth=out["depth"],
        n_picks=out["n_picks"],
        event=out["assignment_event"],
        pick=out["assignment_pick"],
        residual=out["assignment_residual"],
    )
    squares = np.bincount(
        out["assignment_event"], out["assignment_residual"] ** 2, len(origins)
    )
    origins = origins.assign(standard_error=np.sqrt(squares / out["n_picks"]))
    return T.new_events("octo", origins, prepared.picks, **arrivals)


def _table_model(
    model: LayeredModel, reach: float, deepest: float, delta: float, travel: dict
) -> TravelTimeModel:
    """
    The travel times of a layered model in a table, for distances up to ``reach``
    and depths down to ``deepest`` (m below sea level). It starts at the model's
    top, or at sea level if the model starts below it, and moves the stations to
    that depth at the model's velocities there.
    """
    top = min(float(model.to_frame()["depth_min"].iloc[0]), 0.0)
    surface = model.at(depth=top)
    return TravelTimeModel.table(
        eikonal_table(model, delta, reach, deepest - top, top=top),
        datum=top,
        surface_p_velocity=surface["vp"],
        surface_s_velocity=surface["vs"],
        **travel,
    )


def _check_search_top(datum: float, top: float, station_depth: np.ndarray) -> None:
    """
    Refuse a search that starts at a depth ``top`` (m below sea level) from
    where one travel-time table, whose top is at ``datum``, has no times, or
    wrong ones: it moves every station to its top, which gives one below it a
    negative correction, wrong for sources above the station. PyOcto accepts that
    below sea level (stations in boreholes), which is kept.
    """
    if top < datum:
        raise ValueError(
            f"depth_min = {top:g} m is above the top of the velocity model "
            f"({datum:g} m below sea level): start the model at depth_min"
        )
    below = (station_depth > datum) & (top < np.minimum(station_depth, 0.0))
    if below.any():
        raise ValueError(
            f"depth_min = {top:g} m is above {int(below.sum())} station(s): give the "
            "velocity model's station_tables()"
        )


def _check_covered(
    tables: StationTables, top: float, bottom: float, reach: float
) -> None:
    """Refuse a search that ``tables`` don't serve: they have no travel times
    there, and events would be missed in silence."""
    assert tables.covers is not None, "read by the compat module alone"
    least, most, far = tables.covers
    if top < least or bottom > most or reach > far:
        raise ValueError(
            "the station tables are for another search: give station_tables() and "
            "associate() the same depth_min, depth_max and margin"
        )


def _check_receivers(tables: StationTables, keys, depth: np.ndarray) -> None:
    """Refuse stations at other depths (m below sea level) than those of their
    ``tables``, whose layers are then at wrong depths."""
    moved = [
        f"{key} ({tables.depths[key]:g} m, now {z:g} m)"
        for key, z in zip(keys, depth, strict=True)
        if abs(tables.depths.get(key, z) - z) > POSITION_TOLERANCE
    ]
    if moved:
        raise ValueError(
            "the station tables are for other depths of the stations (below sea "
            f"level): {', '.join(moved[:5])}. Make them again with these stations"
        )


def _time_before(model, sx, sy, sz, xlim, ylim, depth_range) -> float:
    """The longest S travel time of ``model`` to a station from points of
    the search volume (a 9 x 9 x 5 grid, which also finds points within
    cutoff distances; P where S is not defined)."""
    best = np.nan
    grid = np.meshgrid(
        np.linspace(*xlim, 9), np.linspace(*ylim, 9), np.linspace(*depth_range, 5)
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
            "give time_before in settings"
        )
    return float(best)
