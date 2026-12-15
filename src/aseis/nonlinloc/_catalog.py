"""
The catalog API of :mod:`aseis.nonlinloc` (:func:`locate`): picks and
station coordinates in, new preferred origins out. Catalogs are read and
results returned through the shared event tables
(:mod:`aseis.core.tables`), so ObsPy and obsplus pydantic catalogs and
event tables are all accepted.
"""

from __future__ import annotations

import functools
import math
from typing import Any, cast

import numpy as np
import pandas as pd
import xarray as xr
from obspy.geodetics import kilometers2degrees

from aseis.core import tables as T
from aseis.core._objects import event_keys
from aseis.core.geo import EARTH_RADIUS_KM
from aseis.core.grid import geometry, projection_of
from aseis.core.proj import Projection, as_projection
from aseis.core.select import join_stations, phase_picks
from aseis.core.stations import StationsLike
from aseis.core.times import epoch_seconds, to_datetime64
from aseis.core.velocity import VelocityModel
from aseis.nonlinloc.core import (
    _MODEL_VARIABLE,
    DEFAULTS,
    DROP_REASONS,
    PROGRAM,
    REASONS,
    STATUS,
    DuplicatePickWarning,
    EventSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
    _centre_projection,
    _default,
    _grid_list,
    _grid_phase,
    _solver,
    _station_rows,
    _velocity_model,
    _warn,
    locate_arrays,
    station_label,
    travel_time_grids,
)

#: Kilometres per degree of the arrival and quality distances (ObsPy's
#: ``kilometers2degrees``, a 6371 km sphere).
KM_PER_DEG = math.pi * EARTH_RADIUS_KM / 180.0

#: Keywords of :func:`aseis.reference.nonlinloc.locate` and their names here.
RENAMED = {
    "margin_km": "margin",
    "max_depth_km": "max_depth",
    "octtree": "octree (with num_scatter for the scatter count)",
    "default_uncertainty": "pick_uncertainty",
}


def _renamed_keywords(func):
    """Raise a TypeError naming the replacement of a renamed keyword."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        old = sorted(k for k in kwargs if k in RENAMED)
        if old:
            raise TypeError(
                f"{func.__name__}() keyword {old[0]!r} is now {RENAMED[old[0]]!r}"
            )
        return func(*args, **kwargs)

    return wrapper


def _nodes_inside(lo: float, hi: float, spacing: float) -> int:
    """Nodes ``lo + i * spacing`` from ``lo`` up to ``hi`` at most."""
    n = math.floor((hi - lo) / spacing) + 1
    if n > 1 and lo + (n - 1) * spacing > hi:  # rounded past hi
        n -= 1
    return n


def _search_grid(xy_points, z_top, max_depth, margin, spacing):
    """
    The automatic search grid: horizontally, nodes from the stations' box
    minus ``margin`` (as the reference wrapper's LOCGRID) and inside the
    box plus ``margin``, so any grid covering that box (as those of
    ``travel_time_grids`` with the same ``margin``) covers it whatever the
    spacing; vertically, from ``z_top`` down to ``max_depth``.
    """
    origin, shape = [], []
    for v in xy_points:
        lo, hi = min(v) - margin, max(v) + margin
        origin.append(lo)
        shape.append(_nodes_inside(lo, hi, spacing))
    nz = math.ceil((max_depth - z_top) / spacing - 1e-9) + 1
    return [*shape, nz], [*origin, z_top], [spacing] * 3


def _model_search_grid(bounds, search_grid, max_depth, spacing):
    """
    The search grid of a 3D model with node ``(origin, spacing, shape)``
    ``bounds``: by default nodes from the model's first node to its last
    (to ``max_depth``); a given ``search_grid`` or ``max_depth`` must lie
    inside the model.
    """
    origin, sp, shape = bounds
    hi = [o + (n - 1) * s for o, s, n in zip(origin, sp, shape, strict=True)]
    model_hi = list(hi)
    if max_depth is not None:
        if not origin[2] < float(max_depth) <= hi[2]:
            raise ValueError(
                f"max_depth {max_depth} is outside the 3D velocity model "
                f"(depth {origin[2]} to {hi[2]} km)"
            )
        hi[2] = float(max_depth)
    if search_grid is None:
        n = []
        for lo, h, top in zip(origin, hi, model_hi, strict=True):
            # a whole number of steps rounded below it keeps its last node
            # while that node is inside the model (and the grids)
            count = (h - lo) / spacing
            k = round(count)
            if abs(count - k) < 1e-9 and lo + k * spacing <= top:
                n.append(k + 1)
            else:
                n.append(_nodes_inside(lo, h, spacing))
        return n, list(origin), [spacing] * 3
    g_shape, g_origin, g_sp = search_grid
    for a, name in enumerate(("x", "y", "depth")):
        lo = float(g_origin[a])
        top = lo + (int(g_shape[a]) - 1) * float(g_sp[a])
        if lo < origin[a] or top > hi[a]:
            raise ValueError(
                f"search_grid {name} {lo} to {top} km is outside the 3D velocity "
                f"model ({origin[a]} to {hi[a]} km)"
            )
    return search_grid


def _positive(name: str, value) -> float:
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return v


def _projection(grids, projection: Projection | None) -> Projection | None:
    """
    The map projection of a location: that of the grids, which must agree
    with each other and with ``projection``. Catalogs need latitudes and
    longitudes, so grids without one (``TRANSFORM NONE``) need
    ``projection``, and ``NONE`` itself is refused.
    """
    if projection is not None and projection.kind == "identity":
        raise ValueError("locating a catalog needs a map projection, not NONE")
    if grids is None:
        return projection
    found = set()
    for g in grids:
        p = projection_of(g)
        found.add("NONE" if p is None or p.kind == "identity" else p.to_string())
    if len(found) > 1:
        raise ValueError(
            "the grids use different projections (NONE: no projection): "
            f"{sorted(found)}"
        )
    (text,) = found or {"NONE"}
    if text == "NONE":
        if projection is None:
            raise ValueError(
                "the grids have no map projection (TRANSFORM NONE); give projection="
            )
        return projection
    if projection is not None and projection.to_string() != text:
        raise ValueError(
            f"projection {projection.to_string()!r} is not that of the grids ({text!r})"
        )
    return Projection.from_string(text)


def _known_phases(grids, phase_ids) -> set[str]:
    """Phase codes NLLoc resolves: those of the grids and phase ids."""
    ids = DEFAULTS["phase_ids"] if phase_ids is None else phase_ids
    phases = {_grid_phase(g) for g in grids}
    known = {p for p in phases if isinstance(p, str)}
    return known | {c for p, codes in ids for c in (p, *codes)}


def _check_parameters(search_grid, params: dict) -> None:
    """Validate the location parameters by a call without events."""
    empty = np.zeros(0)
    grid = search_grid if search_grid is not None else ([2, 2, 2], [0.0] * 3, [1.0] * 3)
    locate_arrays([], [], empty, empty, np.zeros(1, np.int64), [], grid, **params)


NSLC = ["network", "station", "location", "channel"]


def _positions(catalog, event_ids: pd.Series) -> np.ndarray:
    """
    The position in ``catalog`` of each event of its tables (``event_ids``):
    the row itself for tables input, else the position of the event whose
    table id (``aseis.core._objects.event_keys``) it is.
    """
    if T.object_kind(catalog) == "tables":
        return np.arange(len(event_ids))
    pos = pd.Index(event_keys(T.events_of(catalog))).get_indexer(event_ids)
    assert (pos >= 0).all(), "events of the tables not in the catalog"
    return pos


def _collect(tables: T.EventTables, stations: StationsLike, uncertainty: float):
    """
    The usable P and S picks of the events of ``tables``
    (:func:`aseis.core.select.phase_picks`), in event order and, within an
    event, in pick order, with ``event`` (row of ``tables.events``),
    ``label`` (the station's grid label) and ``error`` (s): the pick's
    uncertainty when finite and above 0, ``uncertainty`` when missing or
    0. Picks without a time, on channels without coordinates or with an
    infinite or negative uncertainty are left out with a warning each.
    """
    ev = tables.events
    picks = phase_picks(tables, ("P", "S"), arrivals=False)
    picks["event"] = pd.Index(ev["event_id"]).get_indexer(picks["event_id"])
    # to_tables gives every pick an event row
    assert (picks["event"] >= 0).all(), "picks without an event row"
    # Tables given as such may list picks in any order.
    order = np.argsort(picks["event"].to_numpy(), kind="stable")
    picks = picks.iloc[order].reset_index(drop=True)
    timed = picks["time"].notna().to_numpy()
    joined = join_stations(picks[NSLC], stations, how="left")
    found = joined["latitude"].notna().to_numpy()
    # the shared rule (aseis.core.select.derived_uncertainty): NaN (not
    # given) and 0 take the default; an infinite or negative value (which an
    # invalid bound always gives) is an error of the pick
    unc = picks["derived_uncertainty"].to_numpy(dtype=np.float64)
    bad = ~np.isnan(unc) & ~(np.isfinite(unc) & (unc >= 0))
    _warn(
        PickSkippedWarning,
        "pick(s) without a time left out",
        picks.loc[~timed, "resource_id"].tolist(),
    )
    lost = picks[timed & ~found]
    _warn(
        MissingStationWarning,
        "pick(s) on channels without coordinates left out",
        (
            lost["network"]
            + "."
            + lost["station"]
            + "."
            + lost["location"]
            + "."
            + lost["channel"]
        ).tolist(),
    )
    _warn(
        PickSkippedWarning,
        "pick(s) with an infinite or negative time uncertainty left out",
        [
            f"{r} ({u})"
            for r, u in zip(
                picks.loc[timed & found & bad, "resource_id"],
                unc[timed & found & bad],
                strict=True,
            )
        ],
    )
    use = timed & found & ~bad
    picks = picks[use].reset_index(drop=True)
    unc = unc[use]
    picks["error"] = np.where(unc > 0, unc, uncertainty)
    picks["label"] = [
        station_label(n, s, loc)
        for n, s, loc in zip(
            picks["network"], picks["station"], picks["location"], strict=True
        )
    ]
    return picks


@_renamed_keywords
def locate(
    catalog,
    stations: StationsLike,
    velocity_model: VelocityModel | xr.Dataset | None = None,
    *,
    grids=None,
    projection=None,
    search_grid=None,
    grid_spacing: float | None = None,
    search_spacing: float | None = None,
    margin: float | None = None,
    max_depth: float | None = None,
    pick_uncertainty: float | None = None,
    solver: str | None = None,
    search: str | None = None,
    octree=None,
    num_scatter: int | None = None,
    method: str | None = None,
    sigma_time: float | None = None,
    correlation_length: float | None = None,
    gau2=None,
    min_phases: int | None = None,
    max_phases: int | None = None,
    min_s_phases: int | None = None,
    max_station_distance: float | None = None,
    min_station_distance: float | None = None,
    duplicates: str | None = None,
    angles: bool | None = None,
    phase_ids=None,
    delays=None,
    exclude=None,
    seed: int | None = None,
    keep_scatter: bool | None = None,
    keep_pdf: bool | None = None,
    legacy_nonlinloc: bool | None = None,
    output: str | None = None,
    inplace: bool = False,
    return_arrays: bool = False,
):
    """
    Locate the events of a catalog, as NLLoc does.

    Travel times come from ``grids`` (e.g. :func:`travel_time_grids` or
    :func:`aseis.core.grid.read_grid` of Grid2Time files, labelled
    ``NET_STA_LOC``) or are computed from ``velocity_model`` for the picked
    stations (2D grids of a 1D model, 3D grids of a 3D model; see
    :func:`travel_time_grids` for how their times compare with
    NonLinLoc's). Each event's P and S picks are located by oct-tree search
    on a grid covering all ``stations`` plus ``margin`` km (its nodes within
    ``margin`` of the stations' box), down to ``max_depth`` km, or with a 3D
    model on the model's own volume (see Notes). The search grid,
    projection and depths depend only on the stations and parameters, so
    an event gets the same location alone or with others (events outside
    the grid end on its boundary and are rejected). Parameters that are None
    take their value from :data:`DEFAULTS`.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        Events with P and S picks (phase hints P, Pg, Pn, S...): an ObsPy or
        obsplus pydantic catalog or event, or event tables (anything
        :func:`aseis.core.tables.to_tables` reads).
    stations : Inventory or DataFrame
        Coordinates of the picked channels.
    velocity_model : VelocityModel or xarray.Dataset, optional
        Layered model (depths km below sea level), or a 3D model grid
        (:func:`aseis.core.velocity.velocity_grid`), if ``grids`` is None.
    grids : mapping or iterable of grids, optional
        Travel-time grids, as in :func:`locate_arrays`; their projection is
        used.
    projection : Projection or str, optional
        Map projection (:class:`aseis.core.proj.Projection` or its text); by
        default that of the grids or of a 3D model, or azimuthal
        equidistant around ``stations``.
    search_grid : tuple, optional
        ``(shape, origin, spacing)`` of the search grid (km, depth below
        sea level), instead of the automatic one.
    grid_spacing : float, default 0.5
        Node spacing (km) of travel-time grids computed from a 1D model.
    search_spacing : float, default 1.0
        Node spacing (km) of the automatic search grid.
    margin : float, default 30.0
        Horizontal margin (km) of the automatic search grid around the
        stations; not with a 3D model.
    max_depth : float, default 40.0
        Bottom (km below sea level) of the automatic search grid; with
        ``grids``, by default the bottom of the shallowest grid, with a 3D
        model that of the model (see Notes).
    pick_uncertainty : float, default 0.05
        Error (s) of picks without a time uncertainty.
    solver : str, default "plfd"
        Solver of computed travel-time grids, ``"plfd"`` or ``"fmm"`` (see
        :func:`travel_time_grids`).
    search : str, default "octree"
        ``"octree"`` or ``"grid"``, as in :func:`locate_arrays`.
    octree : tuple, default (10, 10, 5, 0.01, 20000, True)
        Oct-tree parameters, as in :func:`locate_arrays`.
    num_scatter : int, default 1000
        Number of pdf samples, as in :func:`locate_arrays`.
    method : str, default "EDT_OT_WT"
        Likelihood, as in :func:`locate_arrays`.
    sigma_time : float, default 0.2
        Travel-time error (s), as in :func:`locate_arrays`.
    correlation_length : float, default 0.0
        Correlation length (km), as in :func:`locate_arrays`.
    gau2 : tuple or bool, default (0.02, 0.05, 2.0)
        ``LOCGAU2`` parameters, as in :func:`locate_arrays`.
    min_phases : int, default 4
        Fewest phases to locate an event.
    max_phases : int, default 2000
        Most phases used.
    min_s_phases : int, default 0
        Fewest S phases to locate an event.
    max_station_distance : float, default 9999.0
        Ignore stations farther from the search grid centre (km).
    min_station_distance : float, default -1.0
        Ignore stations nearer to the search grid centre (km; ≤ 0 turns it
        off).
    duplicates : str, default "reject"
        Repeated station-phase picks, as in :func:`locate_arrays`.
    angles : bool, default True
        Report take-off angles from the grids' angle grids.
    phase_ids : sequence of (str, list of str), optional
        ``LOCPHASEID`` pairs, as in :func:`locate_arrays`.
    delays : sequence of (str, str, float), default ()
        ``LOCDELAY`` station corrections, as in :func:`locate_arrays`.
    exclude : sequence of (str, str), default ()
        ``LOCEXCLUDE`` arrivals to ignore, as in :func:`locate_arrays`.
    seed : int, default 0
        Random seed of the pdf samples (see Notes).
    keep_scatter : bool, default False
        Return the pdf samples (with ``return_arrays``).
    keep_pdf : bool, default False
        Return the pdf (with ``return_arrays``).
    legacy_nonlinloc : bool, default False
        Reproduce the original's defects, as in :func:`locate_arrays`.
    output : str, optional
        ``"obspy"``, ``"pydantic"`` or ``"tables"``; by default the kind of
        ``catalog`` (:func:`aseis.core.tables.check_output`).
    inplace : bool, default False
        Add the origins to the events of ``catalog`` instead of to copies
        (needs ``output`` of the input's kind).
    return_arrays : bool, default False
        Also return the result of :func:`locate_arrays` (pdf, scatter...).

    Returns
    -------
    Catalog or EventTables, or tuple
        The catalog, as ``output``, in which each located event has a new
        preferred origin: time, latitude, longitude and depth (m) of the
        maximum-likelihood point; errors from the covariance; the 68%
        confidence ellipsoid (m); quality (phase and station counts, RMS,
        gaps, distances in degrees); arrivals linked to the picks
        (residual, posterior weight, distance in degrees, azimuth, take-off
        angle from down, station correction); and comments with the search
        summary and the rectangular coordinates. Events not located keep
        their origins. With ``return_arrays``, ``(catalog, arrays)``:
        ``arrays["event_index"]`` maps result rows to the events' positions
        in ``catalog`` (rows of its events table for tables input), also
        when the event tables leave an event out. Results share unchanged
        objects with the input; deepcopy to edit them (every output event
        has its own lists, but picks, unchanged origins and other children
        are the input's objects).

    Warns
    -----
    LocationFailedWarning
        One warning listing the events not located.
    PickSkippedWarning
        One per reason, listing the picks left out (no time, an infinite or
        negative uncertainty, or dropped by the location).
    MissingStationWarning
        Picks on channels without coordinates.
    DuplicatePickWarning
        Picks dropped as duplicates.
    EventSkippedWarning
        Events without usable picks.

    Notes
    -----
    With ``grids``, the automatic search grid starts no higher than the
    grids and ends at their bottom; its horizontal extent is not reduced,
    so the grids must reach it (as those of :func:`travel_time_grids` with
    the same ``margin`` do, for any ``search_spacing``). Picks of smaller
    grids are dropped as ``grid_too_small`` with a
    :class:`PickSkippedWarning`.

    With a 3D model, the travel-time grids are on the model's nodes and in
    its frame (:func:`travel_time_grids`), and the automatic search grid
    spans the model, from its first node to its last (to ``max_depth``)
    with ``search_spacing``. ``grid_spacing`` and ``margin`` are refused, a
    ``projection`` other than the model's, a ``max_depth`` or a
    ``search_grid`` outside the model raise ``ValueError``, and picks of
    stations outside the model are dropped (with a
    :class:`GridFailedWarning` and a :class:`PickSkippedWarning`), as are
    S picks when the model has no ``vs``.

    The random stream of each event is :func:`aseis.core.tables.stream_ids`
    of its row of the event tables: of its resource id (a repeat shares
    the stream of the first), or of its content when it has none.

    All warnings subclass :class:`NonLinLocWarning` and, where one exists,
    the shared kind of :mod:`aseis.core.warnings`. Events that the event
    tables leave out are unchanged too, with the shared warnings of
    :mod:`aseis.core.tables`.
    """
    # parameters first, so errors come before any work on the catalog
    params: dict[str, Any] = {
        "search": search,
        "octree": octree,
        "num_scatter": num_scatter,
        "method": method,
        "sigma_time": sigma_time,
        "correlation_length": correlation_length,
        "gau2": gau2,
        "min_phases": min_phases,
        "max_phases": max_phases,
        "min_s_phases": min_s_phases,
        "max_station_distance": max_station_distance,
        "min_station_distance": min_station_distance,
        "duplicates": duplicates,
        "angles": angles,
        "phase_ids": phase_ids,
        "delays": delays,
        "exclude": exclude,
        "seed": seed,
        "keep_scatter": keep_scatter,
        "keep_pdf": keep_pdf,
        "legacy_nonlinloc": legacy_nonlinloc,
    }
    output = T.check_output(output, source=catalog, inplace=inplace)
    if grids is None and velocity_model is None:
        raise ValueError("give a velocity_model or grids")
    grids = None if grids is None else _grid_list(grids)
    model = None
    if grids is None and isinstance(velocity_model, xr.Dataset):
        if grid_spacing is not None or margin is not None:
            raise ValueError(
                "grid_spacing and margin: a 3D velocity model fixes the grids and "
                "the search volume (its nodes and bounds); leave them out"
            )
        model, *bounds, projection = _velocity_model(velocity_model, projection)
    uncertainty = _positive(
        "pick_uncertainty", _default("pick_uncertainty", pick_uncertainty)
    )
    spacing = _positive("search_spacing", _default("search_spacing", search_spacing))
    grid_spacing = _positive("grid_spacing", _default("grid_spacing", grid_spacing))
    margin = float(_default("margin", margin))
    if not (math.isfinite(margin) and margin >= 0):
        raise ValueError(f"margin must be finite and >= 0, got {margin!r}")
    solver = _solver(solver)
    if max_depth is not None and not math.isfinite(float(max_depth)):
        raise ValueError(f"max_depth must be finite, got {max_depth!r}")
    projection = _projection(grids, as_projection(projection))
    if model is not None:
        search_grid = _model_search_grid(bounds, search_grid, max_depth, spacing)
    _check_parameters(search_grid, params)

    # NonLinLoc reads picks (and the phases of the reference origin's
    # arrivals), so an unreadable origin leaves out only that origin
    tables = T.to_tables(catalog, need_origin=False)
    ev = tables.events
    picks = _collect(tables, stations, uncertainty)
    order = np.unique(picks["event"].to_numpy(dtype=np.int64))
    skipped = np.setdiff1d(np.arange(len(ev)), order)
    _warn(
        EventSkippedWarning,
        "event(s) without usable picks skipped",
        ev["event_id"].to_numpy(dtype=object)[skipped].tolist(),
    )
    if not len(order):
        out = T.output_results(catalog, tables, {}, output=output, inplace=inplace)
        return (out, None) if return_arrays else out

    # The projection, search grid and depths come from the stations and
    # the parameters only, so an event's location does not depend on the
    # other events of the call (convention 12).
    every = _station_rows(stations)
    lat = np.array([v[0] for v in every.values()])
    lon = np.array([v[1] for v in every.values()])
    if projection is None:
        projection = _centre_projection(lat, lon)
    lab = list(dict.fromkeys(picks["label"]))
    ax, ay = projection.to_xy(lat, lon)
    az = np.array([v[2] for v in every.values()])
    if search_grid is None:
        if max_depth is None:
            max_depth = (
                DEFAULTS["max_depth"]
                if grids is None
                else min(
                    o[-1] + (n[-1] - 1) * s[-1] for o, s, n in map(geometry, grids)
                )
            )
        bottom = float(max_depth)
        z_top = math.floor(az.min() / spacing) * spacing - spacing
        if grids is not None:
            # inside the grids: NLLoc rejects grids the search grid leaves
            z_top = max([z_top, *(geometry(g)[0][-1] for g in grids)])
            bottom = z_top + math.floor((bottom - z_top) / spacing) * spacing
        search_grid = _search_grid((ax, ay), z_top, bottom, margin, spacing)
    shape, origin, sp = search_grid
    if model is not None:
        # the phases the model has velocities of; picks of the others have
        # no grid
        phases = [p for p in ("P", "S") if _MODEL_VARIABLE[p] in model.data_vars]
        computed = travel_time_grids(
            stations, model, phases=phases, labels=lab, solver=solver
        )
        grids = list(computed.values())
    elif grids is None:
        # reach from each station to the far corners of the search grid,
        # and the top above every station: the grids of the picked stations
        # are those computed for all stations
        cx = [origin[0], origin[0] + (shape[0] - 1) * sp[0]]
        cy = [origin[1], origin[1] + (shape[1] - 1) * sp[1]]
        reach = max(
            math.hypot(a - x, b - y)
            for x, y in zip(ax, ay, strict=True)
            for a in cx
            for b in cy
        )
        bottom = origin[2] + (shape[2] - 1) * sp[2]
        top = min(
            origin[2], math.floor(az.min() / grid_spacing) * grid_spacing - grid_spacing
        )
        computed = travel_time_grids(
            stations,
            cast(VelocityModel, velocity_model),
            projection=projection,
            grid_spacing=grid_spacing,
            max_distance=1.05 * reach + 2 * grid_spacing,
            max_depth=bottom + grid_spacing,
            top=top,
            mode="2D",
            labels=lab,
            solver=solver,
        )
        grids = list(computed.values())

    known = _known_phases(grids, phase_ids)
    # the pick's own phase code (Pn, Pg...) selects grids, phase ids,
    # delays and exclusions, unless only its P/S is known
    hint = picks["phase_hint"].astype(str).str.strip().to_numpy(dtype=object)
    phase = np.where(
        np.isin(hint, list(known)), hint, picks["phase"].to_numpy(dtype=object)
    )
    event = picks["event"].to_numpy(dtype=np.int64)
    offsets = np.append(np.searchsorted(event, order), len(picks))
    stream = T.stream_ids(ev)[order]
    result = locate_arrays(
        picks["label"].tolist(),
        phase.tolist(),
        epoch_seconds(picks["time"].to_numpy()),
        picks["error"].to_numpy(dtype=np.float64),
        offsets.astype(np.int64),
        grids,
        search_grid,
        stream=stream,
        projection=projection,
        **params,
    )
    result["event_index"] = _positions(catalog, ev["event_id"])[order]
    dropped = [
        (int(k), DROP_REASONS[int(r)])
        for k, r in zip(result["dropped_pick"], result["dropped_reason"], strict=True)
    ]
    ids = picks["resource_id"].to_numpy(dtype=object)
    _warn(
        DuplicatePickWarning,
        "pick(s) dropped as duplicates",
        [str(ids[k]) for k, r in dropped if r == "duplicate"],
    )
    _warn(
        PickSkippedWarning,
        "pick(s) not used",
        [f"{ids[k]} ({r})" for k, r in dropped if r != "duplicate"],
    )
    results = _results(tables, picks, order, result, projection)
    out = T.output_results(catalog, tables, results, output=output, inplace=inplace)
    return (out, result) if return_arrays else out


def _results(
    tables: T.EventTables,
    picks: pd.DataFrame,
    order: np.ndarray,
    res: dict,
    projection: Projection,
) -> dict[str, pd.DataFrame]:
    """
    New ``origins`` and ``arrivals`` rows (:func:`aseis.core.tables.new_rows`)
    of the located events (rows ``order`` of ``tables.events``, the
    results ``res`` of :func:`locate_arrays`), and one
    :class:`LocationFailedWarning` for the others.
    """
    ids = tables.events["event_id"].to_numpy(dtype=object)[order]
    status = np.array([STATUS[int(v)] for v in res["status"]], dtype=object)
    located = status == "located"
    failed = []
    for k in np.flatnonzero(~located):
        reason = REASONS[int(res["reason"][k])]
        why = status[k] if reason == "none" else f"{status[k]}, {reason}"
        failed.append(f"{ids[k]} ({why})")
    _warn(LocationFailedWarning, "event(s) not located", failed)
    rows = np.flatnonzero(located)
    n = len(rows)
    origin_ids = np.asarray(T.new_ids(PROGRAM, "origin", n), dtype=object)
    # covariance in the east-north frame: the rectangular frame is rotated
    # clockwise by the projection's rotation, and rectangular azimuths are
    # geographic ones plus the rotation
    rot = projection.rotation
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    r2 = np.array([[c, -s], [s, c]])
    cov = res["covariance"][rows]
    h = r2 @ cov[:, :2, :2] @ r2.T
    lat = res["latitude"][rows]
    hypo = res["hypocenter"][rows]
    ce = res["confidence_ellipsoid"][rows]
    ellipse = res["ellipse"][rows]
    has_ce = np.isfinite(ce).all(axis=1)

    def ce_col(values) -> np.ndarray:
        return np.where(has_ce, values, np.nan)

    info = np.asarray(res["search_info"], dtype=object)[rows]
    comments = [
        (
            f"NonLinLoc (aseis): {info[j]}; prob_max {res['prob_max'][k]:.6g}; "
            f"Vp/Vs {res['vp_vs'][k]:.4g} ({int(res['vp_vs_pairs'][k])} pairs)",
            f"rectangular x {hypo[j, 0]:.4f} y {hypo[j, 1]:.4f} km "
            f"({projection.trans or projection.to_string()})",
        )
        for j, k in enumerate(rows)
    ]
    # arrivals of the located events, in the order of the results
    arrival_row = np.full(len(order), -1, dtype=np.int64)
    arrival_row[rows] = np.arange(n)
    a_event = res["arrival_event"].astype(np.int64)
    keep = located[a_event]
    a_origin = arrival_row[a_event[keep]]
    a_pick = res["arrival_pick"][keep].astype(np.int64)
    used = res["arrival_ignored"][keep] == 0
    delay = res["arrival_delay"][keep]
    net = picks["network"].to_numpy(dtype=object)[a_pick]
    sta = picks["station"].to_numpy(dtype=object)[a_pick]
    stations = pd.DataFrame({"o": a_origin, "n": net, "s": sta}).drop_duplicates()
    hint = picks["phase_hint"].astype(str).to_numpy(dtype=object)[a_pick]
    a_phase = np.where(hint != "", hint, picks["phase"].to_numpy(dtype=object)[a_pick])
    origins = T.new_rows(
        "origins",
        PROGRAM,
        event_id=ids[rows],
        resource_id=origin_ids,
        time=to_datetime64(res["origin_time"][rows]),
        latitude=lat,
        longitude=res["longitude"][rows],
        depth=hypo[:, 2] * 1000.0,
        latitude_uncertainty=np.sqrt(np.maximum(h[:, 1, 1], 0.0)) / KM_PER_DEG,
        longitude_uncertainty=np.sqrt(np.maximum(h[:, 0, 0], 0.0))
        / (KM_PER_DEG * np.cos(np.radians(lat))),
        depth_uncertainty=1000.0 * np.sqrt(np.maximum(cov[:, 2, 2], 0.0)),
        depth_confidence_level=68.3,
        min_horizontal_uncertainty=ce_col(1000.0 * ellipse[:, 1]),
        max_horizontal_uncertainty=ce_col(1000.0 * ellipse[:, 2]),
        azimuth_max_horizontal_uncertainty=ce_col((ellipse[:, 0] + 90.0 - rot) % 180.0),
        semi_major_axis_length=ce_col(1000.0 * ce[:, 0]),
        semi_minor_axis_length=ce_col(1000.0 * ce[:, 1]),
        semi_intermediate_axis_length=ce_col(1000.0 * ce[:, 2]),
        major_axis_plunge=ce_col(ce[:, 3]),
        major_axis_azimuth=ce_col((ce[:, 4] - rot) % 360.0),
        major_axis_rotation=ce_col(ce[:, 5]),
        preferred_description=np.where(has_ce, "confidence ellipsoid", "").astype(
            object
        ),
        confidence_level=ce_col(np.full(n, 68.3)),
        associated_phase_count=res["associated_phase_count"][rows].astype(np.float64),
        used_phase_count=res["used_phase_count"][rows].astype(np.float64),
        associated_station_count=np.bincount(
            stations["o"].to_numpy(dtype=np.int64), minlength=n
        ).astype(np.float64),
        used_station_count=res["used_station_count"][rows].astype(np.float64),
        standard_error=res["rms"][rows],
        azimuthal_gap=res["azimuthal_gap"][rows],
        secondary_azimuthal_gap=res["secondary_azimuthal_gap"][rows],
        minimum_distance=kilometers2degrees(res["minimum_distance"][rows]),
        maximum_distance=kilometers2degrees(res["maximum_distance"][rows]),
        median_distance=kilometers2degrees(res["median_distance"][rows]),
        comments=comments,
    )
    arrivals = T.new_rows(
        "arrivals",
        PROGRAM,
        event_id=ids[rows][a_origin],
        origin_id=origin_ids[a_origin],
        pick_id=picks["resource_id"].to_numpy(dtype=object)[a_pick],
        phase=a_phase,
        time_residual=res["arrival_residual"][keep],
        time_weight=np.where(used, res["arrival_weight"][keep], 0.0),
        distance=kilometers2degrees(res["arrival_distance"][keep]),
        azimuth=res["arrival_azimuth"][keep],
        takeoff_angle=res["arrival_takeoff_angle"][keep],
        time_correction=np.where(delay != 0.0, delay, np.nan),
    )
    return {"origins": origins, "arrivals": arrivals}
