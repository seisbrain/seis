"""
Earthquake location with the Rust rewrite of NonLinLoc: travel-time grids
(Vel2Grid and Grid2Time, with fast-marching or Podvin-Lecomte solvers) and the
probabilistic, non-linear location of NLLoc (oct-tree or grid search).

Catalog functions follow ObsPy/QuakeML conventions: depths in metres
below sea level, times as ``UTCDateTime``, distances in degrees in
arrivals. Array functions use NonLinLoc's rectangular frame in metres (x
east, y north, z depth below sea level), m/s and float seconds since
1970-01-01; NonLinLoc's files keep the program's km.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

import seis.io as sio
from seis._patch import Patch, Spool
from seis._seis import nonlinloc as _nll
from seis.citations import cite
from seis.citations._bib import EIKONAL
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import not_negative, positive
from seis.core._params import Defaults, reject_unknown
from seis.core.grid import (
    _nll_arrays,
    geometry,
    make_grid,
    projection_of,
    station_label,
    time_grids,
)
from seis.core.proj import Projection, _centre_projection, as_projection
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    receiver_elevation,
    warn_split_positions,
)
from seis.core.times import epoch_seconds
from seis.core.velocity import (
    _is_3d,
    check_velocity_grid,
    check_velocity_model,
    grids_of,
    is_layered,
)
from seis.locate import _delays
from seis.locate.nonlinloc._catalog import collect, label_delays, result_rows
from seis.warnings import (
    DuplicatePickWarning,
    GridFailedWarning,
    LocationFailedWarning,
    PickSkippedWarning,
    PoorFitWarning,
    SearchEdgeWarning,
)

DEFAULTS = Defaults(
    {
        **_nll.DEFAULTS,
        # node spacing (m) of the velocity and travel-time grids
        "grid_spacing": 500.0,
        # node spacing (m) of the search grid
        "search_spacing": 1000.0,
        # horizontal margin (m) around the stations
        "margin": 30000.0,
        # bottom of the grids and search grid (m below sea level)
        "max_depth": 40000.0,
        # error (s) of picks without a time uncertainty
        "pick_uncertainty": 0.05,
    }
)
"""
Defaults of every parameter that is None in a signature.

Read-only; ``dict(DEFAULTS)`` gives a copy. The location and grid
parameters come from the Rust crate; the grid sizing and pick values
(``grid_spacing``, ``search_spacing``, ``margin``, ``max_depth``,
``pick_uncertainty``) are those of this Python layer.
"""

LIMITS = MappingProxyType(dict(_nll.LIMITS))
"""
Largest inputs of a call (more are a ``ValueError``), read-only:
``max_grid_nodes`` nodes of a travel-time or 3D model grid,
``max_search_nodes`` nodes of a grid search, ``max_octree_nodes`` oct-tree
cells, ``max_scatter`` scatter samples (``n_samples``), ``max_picks``
the largest ``max_picks`` (an event's arrivals beyond ``max_picks`` are
not used, not refused) and ``max_events`` events of a call.
"""

STATUS = dict(_nll.STATUS)
"""
Meaning of the ``status`` codes of `locate_arrays()` (0: located).

The reason an event was not located is a separate code
(`REASONS`), as are those of dropped picks and ignored arrivals.
"""
REASONS = dict(_nll.REASONS)
"""
Meaning of the ``reason`` codes of `locate_arrays()`: why an event
was not located (0: none). Reason codes, not a status.
"""
DROP_REASONS = dict(_nll.DROP_REASONS)
"""Meaning of the ``dropped_reason`` codes of `locate_arrays()`: why a pick
was dropped."""
IGNORE_REASONS = dict(_nll.IGNORE_REASONS)
"""Meaning of the ``arrival_ignored`` codes of `locate_arrays()`: why an
arrival was not used (0: used)."""

#: The location parameters of the binding (``**params``), which fills
#: their defaults.
_ENGINE_KEYWORDS = (
    "search",
    "octree",
    "n_samples",
    "method",
    "sigma_time",
    "correlation_length",
    "gau2",
    "min_picks",
    "max_picks",
    "min_s_picks",
    "vp_vs_ratio",
    "max_station_grid_distance",
    "min_station_grid_distance",
    "duplicates",
    "use_prior_weights",
    "angles",
    "phase_ids",
    "projection",
    "delays",
    "exclude",
    "seed",
    "keep_scatter",
    "keep_pdf",
    "legacy_nonlinloc",
)
#: Those that `locate()` passes on as they are (it sets the projection, gives
#: one pick of each station and phase, uses every pick's weight and returns no
#: pdf).
_CATALOG_KEYWORDS = tuple(
    k
    for k in _ENGINE_KEYWORDS
    if k
    not in ("projection", "duplicates", "use_prior_weights", "keep_scatter", "keep_pdf")
)

#: Keywords of `seis.test.reference.nonlinloc.locate()` and their names here.
_REPLACED = {
    "octtree": "octree (with n_samples for the scatter count)",
    "default_uncertainty": "pick_uncertainty",
}


def _solver(solver: str | None) -> str:
    """The travel-time solver, checked before any work."""
    solver = DEFAULTS.value("solver", solver)
    if solver not in ("fmm", "plfd"):
        raise ValueError(f"solver: must be 'fmm' or 'plfd', got {solver!r}")
    return solver


# ------------------------------------------------------------- grids


def _layers(model: pd.DataFrame, z_top: float) -> np.ndarray:
    """``(n, 7)`` layer table (new) of a checked 1D model; the first layer is
    extended up to ``z_top``."""
    depth = model["depth"].to_numpy(copy=True)
    depth[0] = min(depth[0], z_top)
    n = len(depth)
    return np.column_stack(
        [
            depth,
            model["vp"],
            np.zeros(n),
            model["vs"],
            np.zeros(n),
            np.full(n, 2700.0),  # density (kg/m³)
            np.zeros(n),
        ]
    )


def _station_rows(stations: StationsLike, *, warn: bool = True):
    """
    label: (latitude, longitude, z m) of each grid label (``NET_STA_LOC``),
    at its first channel's receiver (`seis.core.stations.receiver_elevation()`,
    at sea level without an elevation), with one warning (unless not ``warn``)
    for labels whose channels are at different positions; and the ``(n, 3)``
    latitude, longitude and z of the distinct receivers of every channel epoch
    (sorted), which size and centre the grids and the search: a station counts
    once, however many channels it lists, in any order.
    """
    table = at_sea_level(channel_table(stations))
    labels = [
        station_label(n, s, loc)
        for n, s, loc in zip(
            table["network"], table["station"], table["location"], strict=True
        )
    ]
    if warn:
        warn_split_positions(labels, table, "grid label")
    every = np.column_stack(
        [
            table["latitude"].to_numpy(dtype=np.float64),
            table["longitude"].to_numpy(dtype=np.float64),
            -receiver_elevation(table),
        ]
    )
    rows = {}
    for label, position in zip(labels, every, strict=True):
        rows.setdefault(label, tuple(map(float, position)))
    return rows, np.unique(every, axis=0)


#: Keywords that size the grids of a 1D model; a 3D model's grids are on
#: its own nodes.
_SIZING = ("grid_spacing", "margin", "max_distance", "max_depth", "top")

#: Velocity variable of each phase of a 3D model.
_MODEL_VARIABLE = {"P": "vp", "S": "vs"}


def _grids(r: dict, mode, origin, spacing, projection, attrs) -> list[Patch]:
    """The ``TIME``/``TIME2D`` grid of one result, and its angles if any."""
    kw = dict(origin=origin, spacing=spacing, projection=projection, **attrs)
    two = ""
    times, angles = r["times"], r.get("angles")
    if mode == "2D":
        # a 2D grid keeps its header x axis (one node) in x0 and dx
        two = "2D"
        kw.update(origin=origin[1:], spacing=spacing[1:])
        kw.update(x0=float(origin[0]), dx=float(spacing[0]))
        times = times[0]
        angles = None if angles is None else angles[0]
    grids = [make_grid(times, grid_type=f"TIME{two}", **kw)]
    if angles is not None:
        grids.append(make_grid(angles, grid_type=f"ANGLE{two}", **kw))
    return grids


def _velocity_model(model, projection):
    """
    ``(model, origin, spacing, shape, frame)`` of a 3D velocity model: checked
    (`seis.core.velocity.check_velocity_grid()`) within the node limit, in
    its own frame (which ``projection``, if given, must be), and with cubic
    cells to rounding of the node coordinates, whose common spacing is
    returned for all three axes.
    """
    limit = LIMITS["max_grid_nodes"]
    if _is_3d(model) and any(grid.size > limit for grid in model):
        raise ValueError(f"the 3D velocity model has more than {limit} nodes")
    vp = grids_of(check_velocity_grid(model))["vp"]
    frame = projection_of(vp)
    assert frame is not None  # (check_velocity_grid)
    if projection is not None and as_projection(projection) != frame:
        raise ValueError(
            f"projection {projection!r} is not the frame of the 3D velocity model "
            f"({frame.to_string()!r}); leave it out"
        )
    origin, spacing, shape = geometry(vp)
    # spacings inferred from node coordinates differ in the last bits
    if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0.0):
        raise ValueError(f"the model needs equal spacings on all axes, not {spacing}")
    return model, list(origin), [spacing[0]] * 3, list(shape), frame


def _model_inputs(model: Spool, phases: list[str], projection, mode):
    """``(models, origin, spacing, projection)`` of a 3D velocity model."""
    model, origin, spacing, _, frame = _velocity_model(model, projection)
    if mode != "3D":
        raise ValueError(
            "a 3D velocity model needs mode='3D' (2D grids assume a 1D model)"
        )
    models, grids = [], grids_of(model)
    for phase in phases:
        name = _MODEL_VARIABLE.get(phase)
        if name is None:
            raise ValueError(f"phase: must be 'P' or 'S', got {phase!r}")
        if name not in grids:
            raise ValueError(f"phase {phase} needs {name} in the 3D velocity model")
        # SLOW_LEN = spacing / velocity of each cell, as Vel2Grid makes it
        models.append(_nll.model_grid(grids[name].data, spacing[0]))
    return models, origin, spacing, frame


@cite(*EIKONAL)
def travel_time_grids(
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike,
    *,
    projection=None,
    phases: Sequence[str] = ("P", "S"),
    grid_spacing: float | None = None,
    margin: float | None = None,
    max_distance: float | None = None,
    max_depth: float | None = None,
    top: float | None = None,
    mode: str | None = None,
    labels: Sequence[str] | None = None,
    directory=None,
    max_memory: int | None = None,
    solver: str | None = None,
) -> Spool:
    """
    Compute travel-time grids for each station and phase.

    This is NonLinLoc's Vel2Grid and Grid2Time (without take-off angles;
    see `travel_time_angle_grids()`) in one call, for a 1D model
    or a 3D model grid. Two solvers compute the times (``solver``), neither
    reproducing Grid2Time's numbers exactly (see Notes). To reproduce NLLoc
    numbers, compute the grids with NonLinLoc's Grid2Time and read them
    with `seis.io.read_grid()`.

    Parameters
    ----------
    stations : Inventory or DataFrame
        Station coordinates (see `seis.core.channel_table()`); one
        grid per network, station and location, labelled ``NET_STA_LOC``
        (`seis.core.grid.station_label()`), at the first channel's
        receiver (`seis.core.stations.receiver_elevation()`: the
        elevation less the burial depth); a label whose channels or epochs
        are at different positions gives a
        `seis.warnings.StationPositionWarning`.
    velocity_model : pandas.DataFrame, seis.Spool, str or PathLike
        1D model (`seis.core.velocity.layered_model()`), depths in m
        below sea level, velocities in m/s; the top layer is extended up to the highest
        station. Or a 3D model grid
        (`seis.core.velocity.velocity_grid()`, equal spacings on all
        axes): the grids are on its nodes and in its frame (see Notes). Or
        the path of a model file, read with
        `seis.io.as_velocity_model()` (a control file's ``LAYER``
        statements, NonLinLoc model grids, a CSV table, NetCDF, ...).
    projection : Projection or str, optional
        Map projection (`seis.core.proj.Projection` or its text) of
        the rectangular frame; by default azimuthal equidistant around the
        mean station position, or the frame of a 3D model (any other is a
        ``ValueError``).
    phases : sequence of str, default ("P", "S")
        Phases to compute: ``"P"`` and/or ``"S"``.
    grid_spacing : float, default 500.0
        Node spacing (m); 1D models only.
    margin : float, default 30000.0
        Horizontal margin (m) around the stations; the grids cover the
        stations plus ``margin``, which holds the default search grid of
        `locate()` (2D grids reach from each station to the far
        corners of that box, plus one node); 1D models only.
    max_distance : float, optional
        Reach (m) of 2D grids from each station, instead of ``margin``:
        distance nodes 0, `grid_spacing`, ... up to the first at or beyond
        `max_distance`, so `max_distance=400000` with `grid_spacing=1000`
        gives 401 nodes, as NLLoc's `VGGRID 2 401 ... 1.0 1.0 1.0`.
    max_depth : float, default 40000.0
        Bottom of the grids (m below sea level); 1D models only.
    top : float, optional
        Top of the grids (m below sea level, negative above); the grids
        always reach one node above the highest station, so a deeper
        ``top`` has no effect; 1D models only.
    mode : str, default "2D" ("3D" with a 3D model)
        ``"2D"`` (distance-depth grids, enough for a 1D model) or ``"3D"``.
    labels : sequence of str, optional
        Compute the grids of these station labels only; they are still
        sized, and the default projection centred, from all ``stations``.
        A label not among ``stations`` raises ``ValueError``.
    directory : str or Path, optional
        Write each grid there as it is computed, as Grid2Time does
        (``<directory>/seis.<phase>.<label>.time`` and ``.angle``), and
        return the grids memory-mapped from those files.
    max_memory : int, default 2147483648
        Bytes of working memory of the stations computed at the same time
        (see Notes); at least one station runs.
    solver : str, default "plfd"
        ``"plfd"`` (Podvin-Lecomte) or ``"fmm"`` (fast marching).

    Returns
    -------
    seis.Spool
        A ``TIME2D`` or ``TIME`` grid (`seis.core.grid`) per station and
        phase with ``station``, ``source``, ``phase`` and ``projection``
        attrs: ``grids.select(station="XX_S01_--", phase="P")[0]``. Stations
        whose grid fails (e.g. below the grid, or outside a 3D model) are
        left out with a `GridFailedWarning`. `travel_time_angle_grids()`
        also computes take-off angles.

    Notes
    -----
    The solvers:

    * ``"plfd"`` (default): Podvin-Lecomte finite differences, Grid2Time's
      method, 6-8 times as fast as ``"fmm"`` in 3D and 2.5-3 times in 2D.
      It differs from Grid2Time by at most 1.0% of the travel time (mean
      0.1%) and is never less accurate than Grid2Time on the test models,
      but late by up to 0.049 s on gradient models and 0.042 s with the
      source 250 m above a 1:5 contrast, where fast marching errs by up
      to 0.027 and 0.025 s.
    * ``"fmm"``: an independent fast-marching eikonal solver. 2D grids are
      solved on the station's plane alone (Grid2Time solves a slab of two
      planes), and second-order differences are not taken across velocity
      interfaces, where the time has a kink. Against exact solutions on
      500 m grids it is the more accurate solver on most gradient and
      layered models; it is early where a head wave overtakes the direct
      wave (up to 0.048 s at a 1:5 contrast, Grid2Time 0.047 s late) and
      in steep gradients (velocity rising by 0.3 and 1 m/s per m from 1000
      and 1500 m/s, over 5% per cell). On layered test models it differs
      from Grid2Time by at most 0.7% (2D) and 1.2% (3D) of the travel
      time, 1.4% with a low-velocity zone.

    A 3D model holds cell values, as NonLinLoc's model grids do: the value
    at a node is the velocity of the cell that extends from it in +x, +y
    and +depth. Each is converted to Grid2Time's slowness times length
    (``spacing / velocity``) and the times are computed on the model's
    nodes, so a 1D model sampled with
    `seis.core.velocity.layered_to_grid()` on the nodes of a 1D
    call's 3D grids gives those grids exactly. ``grid_spacing``,
    ``margin``, ``max_distance``, ``max_depth`` and ``top`` are refused
    with a 3D model, and so is ``mode="2D"``. A station outside the model
    fails with a `GridFailedWarning`.

    ``max_memory`` counts each station running as 20 bytes per travel-time
    grid node plus 3.6 MB for the refined grid around the station in 3D
    with ``"fmm"``, and 8 bytes per node, 12 per node of a 2D grid, plus a
    few MB with ``"plfd"``. Finished grids are not counted; with
    ``directory`` they are not held in memory either.
    """
    return _travel_time_grids(
        stations,
        velocity_model,
        False,
        projection=projection,
        phases=phases,
        grid_spacing=grid_spacing,
        margin=margin,
        max_distance=max_distance,
        max_depth=max_depth,
        top=top,
        mode=mode,
        labels=labels,
        directory=directory,
        max_memory=max_memory,
        solver=solver,
    )


@cite(*EIKONAL)
def travel_time_angle_grids(
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike,
    *,
    projection=None,
    phases: Sequence[str] = ("P", "S"),
    grid_spacing: float | None = None,
    margin: float | None = None,
    max_distance: float | None = None,
    max_depth: float | None = None,
    top: float | None = None,
    mode: str | None = None,
    labels: Sequence[str] | None = None,
    directory=None,
    max_memory: int | None = None,
    solver: str | None = None,
) -> Spool:
    """
    Compute travel-time grids with take-off angles for each station and phase.

    `travel_time_grids()` (it takes the same parameters) with Grid2Time's
    take-off angles: next to each travel-time grid is the (packed) grid of
    its angles (``ANGLE2D`` or ``ANGLE``; see
    `seis.core.grid.unpack_angles()` and
    `seis.core.grid.travel_time_and_angles()`), the grids
    `locate()` reports take-off angles from. With ``directory``, the
    ``.angle`` files are written next to the ``.time`` files. See the Notes
    of `travel_time_grids()` for the solvers, 3D models and ``max_memory``.

    Parameters
    ----------
    stations : Inventory or DataFrame
        Station coordinates (see `seis.core.channel_table()`); one
        grid per network, station and location, labelled ``NET_STA_LOC``
        (`seis.core.grid.station_label()`), at the first channel's
        receiver (`seis.core.stations.receiver_elevation()`: the
        elevation less the burial depth); a label whose channels or epochs
        are at different positions gives a
        `seis.warnings.StationPositionWarning`.
    velocity_model : pandas.DataFrame, seis.Spool, str or PathLike
        1D model (`seis.core.velocity.layered_model()`), depths in m
        below sea level, velocities in m/s; the top layer is extended up to the highest
        station. Or a 3D model grid
        (`seis.core.velocity.velocity_grid()`, equal spacings on all
        axes): the grids are on its nodes and in its frame. Or the path of
        a model file, read with `seis.io.as_velocity_model()` (a control
        file's ``LAYER`` statements, NonLinLoc model grids, a CSV table,
        NetCDF, ...).
    projection : Projection or str, optional
        Map projection (`seis.core.proj.Projection` or its text) of
        the rectangular frame; by default azimuthal equidistant around the
        mean station position, or the frame of a 3D model (any other is a
        ``ValueError``).
    phases : sequence of str, default ("P", "S")
        Phases to compute: ``"P"`` and/or ``"S"``.
    grid_spacing : float, default 500.0
        Node spacing (m); 1D models only.
    margin : float, default 30000.0
        Horizontal margin (m) around the stations; the grids cover the
        stations plus ``margin``, which holds the default search grid of
        `locate()` (2D grids reach from each station to the far
        corners of that box); 1D models only.
    max_distance : float, optional
        Reach (m) of 2D grids from each station, instead of ``margin``.
    max_depth : float, default 40000.0
        Bottom of the grids (m below sea level); 1D models only.
    top : float, optional
        Top of the grids (m below sea level, negative above); the grids
        always reach one node above the highest station, so a deeper
        ``top`` has no effect; 1D models only.
    mode : str, default "2D" ("3D" with a 3D model)
        ``"2D"`` (distance-depth grids, enough for a 1D model) or ``"3D"``.
    labels : sequence of str, optional
        Compute the grids of these station labels only; they are still
        sized, and the default projection centred, from all ``stations``.
        A label not among ``stations`` raises ``ValueError``.
    directory : str or Path, optional
        Write each grid there as it is computed, as Grid2Time does
        (``<directory>/seis.<phase>.<label>.time`` and ``.angle``), and
        return the grids memory-mapped from those files.
    max_memory : int, default 2147483648
        Bytes of working memory of the stations computed at the same time
        (see `travel_time_grids()`); at least one station runs.
    solver : str, default "plfd"
        ``"plfd"`` (Podvin-Lecomte) or ``"fmm"`` (fast marching).

    Returns
    -------
    seis.Spool
        The grids of `travel_time_grids()`, each followed by its angle grid,
        which has the same attrs but for ``grid_type``:
        ``grids.select(station="XX_S01_--", phase="P", grid_type="ANGLE*")``.
        Stations whose grid fails are left out with a `GridFailedWarning`.
    """
    return _travel_time_grids(
        stations,
        velocity_model,
        True,
        projection=projection,
        phases=phases,
        grid_spacing=grid_spacing,
        margin=margin,
        max_distance=max_distance,
        max_depth=max_depth,
        top=top,
        mode=mode,
        labels=labels,
        directory=directory,
        max_memory=max_memory,
        solver=solver,
    )


def _travel_time_grids(
    stations,
    velocity_model,
    angles: bool,
    *,
    projection,
    phases,
    grid_spacing,
    margin,
    max_distance,
    max_depth,
    top,
    mode,
    labels,
    directory,
    max_memory,
    solver,
    warn=True,
):
    """`travel_time_grids()`, with angles `travel_time_angle_grids()`
    (``warn``: warn about labels with channels at several positions)."""
    velocity_model = sio.as_velocity_model(velocity_model, program="NonLinLoc")
    if _is_3d(velocity_model):
        given = [
            n
            for n, v in zip(
                _SIZING,
                (grid_spacing, margin, max_distance, max_depth, top),
                strict=True,
            )
            if v is not None
        ]
        if given:
            raise ValueError(
                f"{', '.join(given)}: a 3D velocity model's grids are on its own "
                "nodes; leave these out"
            )
        mode = "3D" if mode is None else mode
    else:
        velocity_model = check_velocity_model(velocity_model)
    spacing = float(DEFAULTS.value("grid_spacing", grid_spacing))
    margin = float(DEFAULTS.value("margin", margin))
    max_depth = float(DEFAULTS.value("max_depth", max_depth))
    mode = DEFAULTS.value("mode", mode)
    max_memory = int(DEFAULTS.value("max_memory", max_memory))
    solver = _solver(solver)
    if max_memory < 0:
        raise ValueError(f"max_memory: must be >= 0, got {max_memory}")
    if mode not in ("2D", "3D"):
        raise ValueError(f"mode: must be '2D' or '3D', got {mode!r}")
    phases = list(phases)
    if not phases:
        raise ValueError("no phases")
    if _is_3d(velocity_model):
        models, origin, spacings, projection = _model_inputs(
            velocity_model, phases, projection, mode
        )
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
    # the grids' size and projection come from all stations (every channel
    # epoch), so grids computed for some of them are those of all (and
    # cover locate's default search volume)
    rows, every = _station_rows(stations, warn=warn)
    if labels is None:
        lab = list(rows)
    else:
        wanted = {str(v) for v in labels}
        unknown = sorted(wanted.difference(rows))
        if unknown:
            raise ValueError(f"labels not among the stations: {unknown}")
        lab = [k for k in rows if k in wanted]
    if not lab:
        raise ValueError("no stations")
    lat, lon, z = every.T
    if projection is None:
        projection = _centre_projection(lat, lon)
    projection = as_projection(projection)
    assert projection is not None  # (not None in, not None out)
    x, y = projection.to_xy(lat, lon)
    sources = np.array([rows[k] for k in lab])
    sx, sy = projection.to_xy(sources[:, 0], sources[:, 1])
    outside = [k for k, a, b in zip(lab, sx, sy, strict=True) if not np.isfinite(a + b)]
    if outside or not np.isfinite(x + y).all():
        raise ValueError(
            f"stations outside the domain of projection {projection.to_string()!r}: "
            f"{outside or 'other channels or epochs'}"
        )
    xyz = np.column_stack([sx, sy, sources[:, 2]])
    if is_layered(velocity_model):
        models, origin, spacings = _layer_inputs(
            velocity_model,
            x,
            y,
            z,
            phases,
            spacing,
            margin,
            max_distance,
            max_depth,
            top,
            mode,
        )
    res = _nll.grid2time(
        models,
        origin,
        spacings,
        lab,
        xyz,
        phase=phases,
        mode=mode,
        angles=angles,
        max_memory=max_memory,
        directory=None if directory is None else str(directory),
        projection=projection,
        solver=solver,
    )
    jobs = [
        (phase, label, sxyz)
        for phase in phases
        for label, sxyz in zip(lab, xyz, strict=True)
    ]
    out: list[Patch] = []
    failed = []
    for (phase, label, sxyz), r in zip(jobs, res, strict=True):
        if "error" in r:
            failed.append(f"{label} {phase}: {r['error']}")
            continue
        if "root" in r:
            out += sio.read_grid(r["root"] + ".time", "nonlinloc.grid", phase=phase)
            continue
        attrs = dict(station=label, source=tuple(map(float, sxyz)), phase=phase)
        out += _grids(r, mode, origin, spacings, projection, attrs)
    _warn.warn_events(
        GridFailedWarning,
        "failed",
        failed,
        noun="travel-time grid(s)",
        count=len(failed),
    )
    return Spool(out)


def _layer_inputs(
    model: pd.DataFrame,
    x,
    y,
    z,
    phases,
    spacing,
    margin,
    max_distance,
    max_depth,
    top,
    mode,
):
    """``(models, origin, spacing)`` of the grids of a 1D model around the stations."""
    z_top = math.floor(z.min() / spacing) * spacing - spacing
    if top is not None:
        z_top = min(z_top, math.floor(float(top) / spacing) * spacing)
    nz = math.ceil((max_depth - z_top) / spacing) + 1
    if mode == "2D":
        if max_distance is None:
            # from each station to the corners of the stations' box plus
            # margin, which holds locate's automatic search grid for any
            # search spacing, plus one node
            cx = np.array([x.min() - margin, x.max() + margin])
            cy = np.array([y.min() - margin, y.max() + margin])
            reach = np.hypot(
                x[:, None, None] - cx[None, :, None],
                y[:, None, None] - cy[None, None, :],
            ).max()
            ny = math.ceil(float(reach) / spacing) + 2
        else:
            reach = positive("max_distance", max_distance)
            # nodes up to the first at or beyond max_distance (rounded so
            # that a multiple of the spacing is the last node), at least two
            ny = max(math.ceil(round(reach / spacing, 9)), 1) + 1
        shape = [2, ny, nz]
        origin = [0.0, 0.0, z_top]
    else:
        x0 = math.floor((x.min() - margin) / spacing) * spacing
        y0 = math.floor((y.min() - margin) / spacing) * spacing
        nx = math.ceil((x.max() + margin - x0) / spacing) + 1
        ny = math.ceil((y.max() + margin - y0) / spacing) + 1
        shape = [nx, ny, nz]
        origin = [x0, y0, z_top]
    layers = _layers(model, z_top)
    # all phases in one call: their stations share the threads
    models = [
        _nll.vel2grid(layers, shape, origin, [spacing] * 3, wave=phase)
        for phase in phases
    ]
    return models, origin, [spacing] * 3


# ------------------------------------------------------------- locate


def _grid_pairs(grids) -> list[tuple[Patch, Patch | None]]:
    """The travel-time grids given, each with a phase, and their angle grids."""
    pairs = time_grids(grids)
    for times, _ in pairs:
        if not isinstance(times.attrs.get("phase"), str):
            raise ValueError(
                "locate needs travel-time grids with a phase; that of station "
                f"{times.attrs['station']} has {times.attrs.get('phase')!r}"
            )
    return pairs


def _grid_inputs(pairs) -> dict:
    """The parallel ``grid_*`` lists of the binding."""
    times, angles, labels, phases, modes, origins, spacings, sources = (
        [] for _ in range(8)
    )
    for t, a in pairs:
        values, origin, spacing = _nll_arrays(t)
        times.append(values)
        angles.append(None if a is None else _nll_arrays(a)[0])
        labels.append(t.attrs["station"])
        phases.append(t.attrs["phase"])
        modes.append("2D" if t.ndim == 2 else "3D")
        origins.append(origin)
        spacings.append(spacing)
        sources.append(t.attrs["source"])
    return {
        "grid_times": times,
        "grid_station": labels,
        "grid_phase": phases,
        "grid_mode": modes,
        "grid_origin": np.array(origins, dtype=float).reshape(-1, 3),
        "grid_spacing": np.array(spacings, dtype=float).reshape(-1, 3),
        "grid_source": np.array(sources, dtype=float).reshape(-1, 3),
        "grid_angles": angles,
    }


def _model_error_replaced(method: str | None, gau2) -> bool:
    """Whether ``gau2`` takes the place of ``sigma_time``: in every EDT method,
    unless it is False (``GAU_ANALYTIC`` reads only ``sigma_time``)."""
    gau2 = DEFAULTS.value("gau2", gau2)
    off = np.ndim(gau2) == 0 and not gau2
    return DEFAULTS.value("method", method) != "GAU_ANALYTIC" and not off


def _check_sigma_time(sigma_time, method: str | None, gau2) -> None:
    """Refuse a ``sigma_time`` that would change nothing."""
    if sigma_time is not None and _model_error_replaced(method, gau2):
        raise ValueError(
            "sigma_time: must be left out while gau2 is on, which replaces it (give "
            "gau2=False with it, or the model error as gau2=(fraction, min, max)), "
            f"got {sigma_time!r}"
        )


def _check_octree(octree) -> None:
    """``TypeError`` for an ``octree`` in the form of NonLinLoc's ``LOCSEARCH OCT``
    (with the scatter count)."""
    if octree is not None and not (
        len(octree) == 6 and isinstance(octree[5], bool | np.bool_)
    ):
        raise TypeError(
            "octree is (nx, ny, nz, min_node_size, max_nodes, "
            "stop_on_min_node_size) with a bool last; the scatter count is "
            f"n_samples, got {octree!r}"
        )


def _search_inputs(search_grid) -> dict:
    """The ``search_*`` arguments of the binding of a ``(shape, origin,
    spacing)`` search grid."""
    shape, origin, spacing = search_grid
    return {
        "search_shape": [int(v) for v in shape],
        "search_origin": [float(v) for v in origin],
        "search_spacing": [float(v) for v in spacing],
    }


@cite("tarantola1982")
def locate_arrays(
    station,
    phase,
    time,
    error,
    offsets,
    grids,
    search_grid,
    *,
    weight=None,
    instrument=None,
    random_stream=None,
    search: str | None = None,
    octree=None,
    n_samples: int | None = None,
    method: str | None = None,
    sigma_time: float | None = None,
    correlation_length: float | None = None,
    gau2=None,
    min_picks: int | None = None,
    max_picks: int | None = None,
    min_s_picks: int | None = None,
    vp_vs_ratio: float | None = None,
    max_station_grid_distance: float | None = None,
    min_station_grid_distance: float | None = None,
    duplicates: str | None = None,
    use_prior_weights: bool | None = None,
    angles: bool | None = None,
    phase_ids=None,
    projection=None,
    delays=None,
    exclude=None,
    seed: int | None = None,
    keep_scatter: bool | None = None,
    keep_pdf: bool | None = None,
    legacy_nonlinloc: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    Locate events from pick columns, as NLLoc does.

    Parameters
    ----------
    station : sequence of str
        Station label of each pick, matching a grid's ``station`` attr.
    phase : sequence of str
        Phase of each pick, mapped to a grid phase with ``phase_ids``; a
        leading ``*`` gives the pick zero weight and ``$`` phases are
        dropped.
    time : array_like of float
        Pick times, float seconds since 1970-01-01.
    error : array_like of float
        Pick errors (s, Gaussian standard deviation).
    offsets : array_like of int
        Length events + 1: picks ``offsets[i]:offsets[i + 1]`` are event
        ``i``.
    grids : seis.Spool or sequence of seis.Patch
        Travel-time grids (`seis.core.grid`), e.g. the result of
        `travel_time_grids()` or grids read with
        `seis.io.read_grid()`: ``TIME`` or ``TIME2D`` grids with ``station``,
        ``source`` and ``phase`` attrs, with or without their packed angle
        grids; float32 or float64 values of any strides (e.g. memory-mapped)
        are used without copying.
    search_grid : tuple
        ``(shape, origin, spacing)`` of the search grid (``LOCGRID``; m, z
        depth below sea level). Every grid of a pick must cover it, or the
        pick is dropped as ``grid_too_small``.
    weight : array_like of float, optional
        A priori pick weights (1 if not given).
    instrument : sequence of str, optional
        Instrument of each pick; a leading ``*`` marks a pick without
        absolute timing.
    random_stream : array_like of int, optional
        Random stream of each event (by default its position); see
        `seis.core.tables.stream_ids()`.
    search : str, default "octree"
        ``"octree"`` or ``"grid"`` (``LOCSEARCH``).
    octree : tuple, default (10, 10, 5, 10.0, 20000, True)
        ``(nx, ny, nz, min_node_size, max_nodes, stop_on_min_node_size)``,
        ``min_node_size`` in m; the last is a bool (the scatter count is
        ``n_samples``).
    n_samples : int, default 1000
        Number of scatter samples requested (``LOCSEARCH``; see Notes).
    method : str, default "EDT_OT_WT"
        ``"EDT"``, ``"EDT_OT_WT"``, ``"EDT_OT_WT_ML"`` or ``"GAU_ANALYTIC"``
        (``LOCMETH``).
    sigma_time : float, default 0.2
        Travel-time (model) error (s; ``LOCGAU``), read only with
        ``gau2=False`` or ``method="GAU_ANALYTIC"``: otherwise ``gau2``
        replaces it, and giving it raises ``ValueError``.
    correlation_length : float, default 0.0
        Correlation length (m) of travel-time errors (``LOCGAU``).
    gau2 : tuple or bool, default (0.02, 0.05, 2.0)
        The travel-time (model) error of the EDT methods, ``LOCGAU2``
        ``(fraction, min, max)``: ``fraction`` of the travel time, at least
        ``min`` and at most ``max`` (s); or False for ``sigma_time``.
    min_picks : int, default 4
        Fewest picks to locate an event (``LOCMETH``).
    max_picks : int, default 2000
        Most picks used (``LOCMETH``).
    min_s_picks : int, default 0
        Fewest S picks to locate an event (``LOCMETH``).
    vp_vs_ratio : float, optional
        S travel times from the P grids: the P time times this ratio, as
        NLLoc's positive `LOCMETH` `VpVsRatio` (see Notes). None (the
        default) gives S picks their S grids.
    max_station_grid_distance : float, default inf
        Ignore stations farther from the search grid centre (m;
        ``LOCMETH``).
    min_station_grid_distance : float, default 0.0
        Ignore stations nearer to the search grid centre (m;
        ``LOCMETH``).
    duplicates : str, default "reject"
        Repeated station-phase picks: ``"reject"``, ``"same_time"`` (reject
        when within the mean error in the same minute) or ``"keep"``.
    use_prior_weights : bool, default True
        Use ``weight``.
    angles : bool, default True
        Report take-off angles from the grids' angle grids.
    phase_ids : sequence of (str, list of str), optional
        ``LOCPHASEID`` ``(phase, [codes])`` pairs; by default P: ``P p Pn
        Pg``, S: ``S s Sn Sg``.
    projection : Projection or str, optional
        Map projection (`seis.core.proj.Projection` or its text)
        from the rectangular frame to latitudes and longitudes, normally
        that of the grids; see Notes.
    delays : sequence of (str, str, float), default ()
        ``LOCDELAY`` ``(station, phase, delay s)``, subtracted from the pick
        times; the station is a label of ``station`` (a grid's
        ``station`` attr). A label that no pick or grid has raises
        ``ValueError``.
    exclude : sequence of (str, str), default ()
        ``LOCEXCLUDE`` ``(station prefix, phase or "*")`` arrivals to ignore.
    seed : int, default 0
        Random seed of the scatter samples and the oct-tree statistics
        computed from them (each event's stream is ``random_stream``).
    keep_scatter : bool, default False
        Return the scatter samples.
    keep_pdf : bool, default False
        Return the pdf: oct-tree leaf cells, or every grid-search node in C
        order of the search grid (see `pdf_grid()`).
    legacy_nonlinloc : bool, default False
        Reproduce the original's defects: minimum-misfit grid-search node,
        station counts and distances, non-orthogonal QuakeML ellipsoid
        rotation, Vp/Vs estimate and NLLoc's ``prob_max`` (see the crate's
        ``PORTING.md``).

    Returns
    -------
    dict
        Numpy columns, text as pyarrow string arrays (see Notes). Per
        event: ``status`` (`STATUS`), ``reason``
        (`REASONS`), ``failure_index`` (offending pick or -1),
        ``hypocenter`` (n, 3: x, y, depth (m below sea level)),
        ``origin_time`` (s, on the time scale of ``time``), ``latitude``,
        ``longitude`` (degrees; NaN without ``projection``), ``prob_max``
        (see Notes), ``misfit``, ``misfit_max``, ``rms`` (s),
        ``used_phase_count``, ``associated_phase_count``,
        ``used_station_count``, ``azimuthal_gap``,
        ``secondary_azimuthal_gap`` (degrees),
        ``minimum_distance``, ``maximum_distance``, ``median_distance``
        (m), ``vp_vs``, ``vp_vs_pairs``, ``expectation`` (n, 3; m),
        ``expectation_latlon`` (n, 2; degrees), ``covariance`` (n, 3, 3;
        m²), ``ellipsoid`` (n, 9: azimuth and dip (degrees; the azimuth
        clockwise from the frame's y axis, see Notes) and semi-axis (m) of
        the three axes, shortest first; 68%), ``ellipse`` (n, 3: azimuth of
        the short axis (degrees, from the y axis), short and long semi-axes
        (m)), ``confidence_ellipsoid`` (n, 6: QuakeML
        semi-major, semi-minor, semi-intermediate (m), plunge, azimuth,
        rotation (deg)) and ``search_info`` (text: NLLoc's ``SEARCH`` line
        with the smallest node side in m and the integral and the scatter
        volume in m³). Per arrival:
        ``arrival_event``, ``arrival_pick`` (input row),
        ``arrival_ignored`` (`IGNORE_REASONS`),
        ``arrival_travel_time`` (s), ``arrival_residual`` (s, observed minus
        predicted), ``arrival_weight``, ``arrival_station_xyz`` (m),
        ``arrival_distance`` (m), ``arrival_azimuth`` and
        ``arrival_ray_azimuth`` (degrees clockwise from north),
        ``arrival_takeoff_angle`` (deg from the downward vertical),
        ``arrival_ray_quality``, ``arrival_travel_time_error`` and
        ``arrival_delay`` (s). Per dropped pick: ``dropped_event``,
        ``dropped_pick`` and ``dropped_reason`` (`DROP_REASONS`).
        Samples: ``scatter_event``, ``scatter`` (k, 3: x, y, z; m),
        ``scatter_ln_pdf`` (ln pdf, not normalized: only differences within
        an event mean something); ``pdf_event`` and ``pdf`` (k, 7: x, y, z,
        dx, dy, dz in m, ln pdf normalized to unit integral over m³). Missing values are
        NaN (events not located, arrivals without travel time or take-off
        angles, ``vp_vs`` without S-P pairs).

    Warns
    -----
    PickSkippedWarning
        One warning per call counting the picks the location left out, by
        reason (`DROP_REASONS`) and phase, e.g. `"60 pick(s) left out of the
        location: no_grid (S 55, P 5)"`; the rows are in `dropped_pick`.
    DuplicatePickWarning
        The same for picks dropped as duplicates.

    Notes
    -----
    ``n_samples``: as in NLLoc, each oct-tree leaf or grid node gets its
    expected share of the samples rounded at random, so the count varies:
    the oct-tree returns at most ``n_samples`` (typically a few fewer),
    the grid search a few more or fewer.

    ``search_grid`` coverage: a 2D grid must reach the search grid's far
    corners from its station, and its top and bottom.

    `vp_vs_ratio`: as in NLLoc, an S pick (an S phase of `phase_ids`) takes
    the travel times of the grid of its station's first earlier P pick,
    times the ratio, when that pick is used; otherwise those of its own S
    grid, and without one those of the station's `"P"` grid times the
    ratio. With S grids for every station, the ratio thus applies only to
    S picks with a used P pick. Take-off angles come from the grid used,
    so an S pick on a P grid gets the P ray's angles.

    ``projection``: without one (None or ``"NONE"``, the identity) the
    location is in the rectangular frame only: ``latitude``, ``longitude``
    and ``expectation_latlon`` are NaN (NLLoc's ``TRANS NONE`` writes y and
    x there) and azimuths are clockwise from the y axis. Ellipse and
    ellipsoid azimuths are always in the rectangular frame (clockwise from
    its y axis), whereas ``arrival_azimuth`` and ``arrival_ray_azimuth``
    are geographic.

    ``prob_max`` is the maximum of the pdf normalized to unit integral
    (m^-3), that of ``keep_pdf``; with ``legacy_nonlinloc`` it is NLLoc's
    ``Pmax``, the pdf re-evaluated at the hypocenter: unnormalized by the
    oct-tree (a likelihood without a volume unit, so as NLLoc writes it),
    normalized by the grid search (m^-3).

    Statistics: ``expectation`` and ``covariance`` are the mean and
    covariance (normalized by $N$) of the $N$ scatter samples
    $\mathbf{x}_n$ of the oct-tree, or of the normalized grid-search pdf
    $\sigma$ on nodes of cell volume $\Delta V$:

    $$
    E(\mathbf{x}) = \frac{1}{N}\sum_n \mathbf{x}_n
    \quad\text{or}\quad \Delta V \sum_n \sigma(\mathbf{x}_n)\,\mathbf{x}_n ,
    \qquad
    \mathbf{C} = E\!\left[(\mathbf{x} - E(\mathbf{x}))
    (\mathbf{x} - E(\mathbf{x}))^T\right]
    $$

    (with ``n_samples=0`` the oct-tree integrates over its leaves). The
    ``ellipsoid`` semi-axes are $\sqrt{3.53\,\lambda_i}$ along the
    eigenvectors of $\mathbf{C}$ (eigenvalues $\lambda_i$, m²; 3.53 is the
    68% $\Delta\chi^2$ for 3 degrees of freedom), the ``ellipse`` those of
    its horizontal block with 2.30 (2 degrees of freedom).

    ``rms``: with ``GAU_ANALYTIC``, $\sqrt{\sum_k w_k r_k^2 / \sum_k w_k}$
    over ``arrival_weight`` $w_k$ and ``arrival_residual`` $r_k$; with the
    EDT methods, as NLLoc, the spread of the single-pick origin times
    about the maximum-likelihood one: the RMS of the residuals weighted by
    $Q_a/\sigma_a$, not by ``arrival_weight``. The likelihoods and $Q_a$
    are in [About NonLinLoc](../about/nonlinloc.qmd#method).

    Text columns are pyarrow string arrays, as in every seis result:
    ``pd.array(a, dtype="str")`` gives pandas strings, ``a.to_pylist()`` a
    list and ``a[i].as_py()`` one ``str``; a pyarrow scalar never equals a
    ``str``.
    """
    projection = as_projection(projection)
    _check_octree(octree)
    _check_sigma_time(sigma_time, method, gau2)
    out = _locate(
        station,
        phase,
        time,
        error,
        offsets,
        _grid_pairs(grids),
        search_grid,
        weight=weight,
        instrument=instrument,
        random_stream=random_stream,
        _debug_input_addresses=_debug_input_addresses,
        **DEFAULTS.collect(locals(), _ENGINE_KEYWORDS),
    )
    _warn_dropped(out, phase)
    return out


def _warn_dropped(out: dict, phase) -> None:
    """
    The warnings of `locate_arrays` about the picks the location left out:
    one `DuplicatePickWarning` and one `PickSkippedWarning` (the other
    reasons), each counting the picks by reason and phase.
    """
    picks, reasons = out["dropped_pick"], out["dropped_reason"]
    phase = list(phase) if len(picks) else []  # (a Series is read by position)
    duplicate = np.array(
        [DROP_REASONS[int(r)] == "duplicate" for r in reasons], dtype=bool
    )
    for category, keep in (
        (DuplicatePickWarning, duplicate),
        (PickSkippedWarning, ~duplicate),
    ):
        counts: dict[str, dict[str, int]] = {}
        for k, r in zip(picks[keep], reasons[keep], strict=True):
            by_phase = counts.setdefault(DROP_REASONS[int(r)], {})
            code = str(phase[k]) or "''"  # an empty phase, readable
            by_phase[code] = by_phase.get(code, 0) + 1
        items = [
            f"{reason} ({', '.join(f'{p} {n}' for p, n in by_phase.items())})"
            for reason, by_phase in counts.items()
        ]
        _warn.warn_events(
            category,
            "left out of the location",
            items,
            noun="pick(s)",
            count=int(keep.sum()),
        )


def _locate(
    station,
    phase,
    time,
    error,
    offsets,
    grids,
    search_grid,
    *,
    weight,
    instrument,
    random_stream,
    _debug_input_addresses: bool = False,
    **params,
) -> dict:
    """`locate_arrays` of `_grid_pairs()` without its warnings (`locate` gives
    its own)."""
    projection = params.get("projection")
    grid_inputs = _grid_inputs(grids)
    _check_delay_labels(params.get("delays"), station, grid_inputs["grid_station"])
    out = _nll.locate(
        station,
        phase,
        np.asarray(time, dtype=np.float64),
        np.asarray(error, dtype=np.float64),
        np.asarray(offsets, dtype=np.int64),
        **grid_inputs,
        **_search_inputs(search_grid),
        weight=None if weight is None else np.asarray(weight, dtype=np.float64),
        instrument=instrument,
        random_stream=None
        if random_stream is None
        else np.asarray(random_stream, dtype=np.int64),
        _debug_input_addresses=_debug_input_addresses,
        **params,
    )
    if projection is None or projection.kind == "identity":
        # no map projection: NLLoc's TRANS NONE puts y and x there
        for key in ("latitude", "longitude", "expectation_latlon"):
            out[key].fill(np.nan)
    samples = out.pop("scatter")
    out["scatter"] = samples[:, :3]
    out["scatter_ln_pdf"] = samples[:, 3]
    return out


def _check_delay_labels(delays, station, grid_station: list[str]) -> None:
    """
    ``ValueError`` for ``delays`` (as `locate_arrays()` takes them) whose
    station is neither a pick's label nor a grid's: NLLoc ignores them, a
    typo or a station code for a label would be lost without a word.
    """
    if not delays:
        return
    known = set(map(str, station)) | set(grid_station)
    unknown = [key for key, _ in _delays.check_delays(delays) if key not in known]
    if unknown:
        raise ValueError(
            f"delays: {len(unknown)} station(s) match no pick's station label or "
            f"grid: {', '.join(dict.fromkeys(unknown))} (labels such as "
            f"{next(iter(sorted(known)), 'NET_STA_LOC')})"
        )


def _nodes_inside(lo: float, hi: float, spacing: float) -> int:
    """Nodes ``lo + i * spacing`` from ``lo`` up to ``hi`` at most."""
    n = math.floor((hi - lo) / spacing) + 1
    if n > 1 and lo + (n - 1) * spacing > hi:  # rounded past hi
        n -= 1
    return n


def _nodes_to_end(lo: float, hi: float, spacing: float, end: float) -> int:
    """
    `_nodes_inside`, for a grid of travel times or of a model that ends at
    ``end``: a whole number of steps rounded below it keeps its last node
    while that node is not beyond ``end``.
    """
    count = (hi - lo) / spacing
    k = round(count)
    if abs(count - k) < 1e-9 and lo + k * spacing <= end:
        return k + 1
    return _nodes_inside(lo, hi, spacing)


def _common_area(boxes) -> list[tuple[float, float]]:
    """The first and last x and y that all ``boxes`` (``(origin, spacing,
    shape)`` of 3D travel-time grids) reach."""
    return [
        (
            max(o[a] for o, _, _ in boxes),
            min(o[a] + (n[a] - 1) * s[a] for o, s, n in boxes),
        )
        for a in (0, 1)
    ]


def _fitted(search_grid, boxes):
    """
    ``search_grid`` without a last node that ends at one of ``boxes``
    (``(origin, spacing, shape)`` of travel-time grids or of a model) but is
    beyond it by rounding in km, in which the locator compares the two.
    """
    shape, origin, spacing = search_grid
    shape = list(shape)
    for a, (lo, step) in enumerate(zip(origin, spacing, strict=True)):
        node = (shape[a] - 1) * step
        in_km = lo / 1000.0 + (shape[a] - 1) * (step / 1000.0)
        for first, sp, n in boxes:
            end = first[a] + (n[a] - 1) * sp[a]
            end_in_km = first[a] / 1000.0 + (n[a] - 1) * (sp[a] / 1000.0)
            if in_km > end_in_km and lo + node - end < 1e-6 * step:
                shape[a] -= 1
                break
    return shape, origin, spacing


def _cut_sides(xy_points, margin, area) -> np.ndarray:
    """Whether ``area`` ends before the stations' box plus ``margin``: (x and
    y, low and high side)."""
    return np.array(
        [
            (min(v) - margin < first, max(v) + margin > last)
            for v, (first, last) in zip(xy_points, area, strict=True)
        ]
    )


def _search_grid(xy_points, z_top, max_depth, margin, spacing, area=None):
    """
    The automatic search grid: horizontally, nodes from the stations' box
    minus ``margin`` (as the reference wrapper's LOCGRID) and inside the
    box plus ``margin``, so any grid covering that box (as those of
    ``travel_time_grids`` with the same ``margin``) covers it whatever the
    spacing; vertically, from ``z_top`` down to ``max_depth``.

    With an ``area``, the first and last x and y that all 3D travel-time grids
    reach, it ends where they end.
    """
    origin, shape = [], []
    for a, v in enumerate(xy_points):
        lo, hi = min(v) - margin, max(v) + margin
        nodes = _nodes_inside
        if area is not None:
            first, last = area[a]
            if max(lo, first) > min(hi, last):
                raise ValueError(
                    "grids: must share an area with each other and with the stations "
                    f"and margin around them, got none in {'xy'[a]}; leave out grids "
                    "of other areas, or give a search_grid"
                )
            lo = max(lo, first)
            if hi > last:
                hi, nodes = last, partial(_nodes_to_end, end=last)
        origin.append(lo)
        shape.append(nodes(lo, hi, spacing))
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
                f"(depth {origin[2]} to {hi[2]} m)"
            )
        hi[2] = float(max_depth)
    if search_grid is None:
        n = [
            _nodes_to_end(lo, h, spacing, end)
            for lo, h, end in zip(origin, hi, model_hi, strict=True)
        ]
        return _fitted((n, list(origin), [spacing] * 3), [bounds])
    g_shape, g_origin, g_sp = search_grid
    for a, name in enumerate(("x", "y", "depth")):
        lo = float(g_origin[a])
        top = lo + (int(g_shape[a]) - 1) * float(g_sp[a])
        if lo < origin[a] or top > hi[a]:
            raise ValueError(
                f"search_grid {name} {lo} to {top} m is outside the 3D velocity "
                f"model ({origin[a]} to {hi[a]} m)"
            )
    return search_grid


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
    for g, _ in grids:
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
    known = {g.attrs["phase"] for g, _ in grids}
    return known | {c for p, codes in ids for c in (p, *codes)}


def _check_sources(velocity_model, grids, **grid_options) -> None:
    """
    Refuse a call of `locate()` that gives both or neither of a velocity
    model (whose grids `locate()` computes) and precomputed ``grids``, or
    the options of computed grids with ``grids``.
    """
    if grids is None:
        if velocity_model is None:
            raise ValueError("give a velocity_model or grids")
        return
    if velocity_model is not None:
        raise ValueError(
            "give a velocity_model (locate computes its grids) or precomputed "
            "grids, not both"
        )
    given = [k for k, v in grid_options.items() if v is not None]
    if given:
        raise ValueError(
            f"{' and '.join(given)} set how locate computes grids from a "
            "velocity_model; with precomputed grids, leave them out (or pass "
            "them to seis.locate.nonlinloc.travel_time_angle_grids)"
        )


@cite("tarantola1982", *EIKONAL)
def locate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike | None = None,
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
    n_samples: int | None = None,
    method: str | None = None,
    sigma_time: float | None = None,
    correlation_length: float | None = None,
    gau2=None,
    min_picks: int | None = None,
    max_picks: int | None = None,
    min_s_picks: int | None = None,
    vp_vs_ratio: float | None = None,
    max_station_grid_distance: float | None = None,
    min_station_grid_distance: float | None = None,
    angles: bool | None = None,
    phase_ids=None,
    delays=None,
    exclude=None,
    seed: int | None = None,
    legacy_nonlinloc: bool | None = None,
    **extra,
):
    """
    Locate the events of a catalog, as NLLoc does.

    Travel times are computed from ``velocity_model`` for the picked
    stations (2D grids of a 1D model, 3D grids of a 3D model, with
    ``grid_spacing`` and ``solver``; see `travel_time_grids()` for how
    their times compare with NonLinLoc's) or come from precomputed
    ``grids`` (e.g. `travel_time_angle_grids()`, whose take-off angles
    are those of grids computed here, or `travel_time_grids()` without
    angles, or `seis.io.read_grid()` of Grid2Time files, labelled
    ``NET_STA_LOC``): one or the other, never both. Each event's P and S
    picks are located by oct-tree search on a grid covering all
    ``stations`` plus ``margin`` m (its nodes within
    ``margin`` of the stations' box), down to ``max_depth`` m, or with a 3D
    model on the model's own volume (see Notes). The search grid,
    projection and depths depend only on the stations and parameters, so
    an event gets the same location alone or with others (events outside
    the grid end on its boundary and are rejected). Parameters that are None
    take their value from `DEFAULTS`.

    Parameters
    ----------
    catalog : Catalog, Event or EventTables
        Events with P and S picks (phase hints P, Pg, Pn, S...): an ObsPy or
        pydantic catalog or event, or event tables (anything
        `seis.core.tables.to_tables()` reads). The first P and the first S
        pick of each event at a station are used
        (`seis.core.select.first_picks()`), rejected picks
        (``evaluation_status``) are not.
    stations : Inventory or DataFrame
        Coordinates of the picked channels.
    velocity_model : pandas.DataFrame, seis.Spool, str or PathLike, optional
        1D model (`seis.core.velocity.layered_model()`, depths m below
        sea level), or a 3D model grid
        (`seis.core.velocity.velocity_grid()`), whose travel-time grids
        are computed; or the path of a model file, read with
        `seis.io.as_velocity_model()` (a control file's ``LAYER``
        statements, NonLinLoc model grids, a CSV table, NetCDF, ...). Not
        with ``grids``.
    grids : seis.Spool or sequence of seis.Patch, optional
        Precomputed travel-time grids, as in `locate_arrays()`; their
        projection is used. Not with ``velocity_model``, ``grid_spacing``
        or ``solver``.
    projection : Projection or str, optional
        Map projection (`seis.core.proj.Projection` or its text); by
        default that of the grids or of a 3D model, or azimuthal
        equidistant around ``stations``.
    search_grid : tuple, optional
        ``(shape, origin, spacing)`` of the search grid (m, depth below
        sea level), instead of the automatic one.
    grid_spacing : float, default 500.0
        Node spacing (m) of travel-time grids computed from a 1D model; not
        with ``grids``.
    search_spacing : float, default 1000.0
        Node spacing (m) of the automatic search grid.
    margin : float, default 30000.0
        Horizontal margin (m) of the automatic search grid around the
        stations; not with a 3D model. The search grid ends where 3D
        ``grids`` end, also within a ``margin`` that is given; 2D ``grids``
        must reach it.
    max_depth : float, default 40000.0
        Bottom (m below sea level) of the automatic search grid; with
        ``grids``, by default the bottom of the shallowest grid, with a 3D
        model that of the model (see Notes).
    pick_uncertainty : float, default 0.05
        Error (s) of picks without a time uncertainty. A pick's own is
        taken as a standard deviation: one at a confidence level is
        divided by its normal quantile (1.96 at 95 %), one without a
        level is used as it is.
    solver : str, default "plfd"
        Solver of travel-time grids computed from ``velocity_model``,
        ``"plfd"`` or ``"fmm"`` (see `travel_time_grids()`); not with
        ``grids``.
    search : str, default "octree"
        ``"octree"`` or ``"grid"``, as in `locate_arrays()`.
    octree : tuple, default (10, 10, 5, 10.0, 20000, True)
        Oct-tree parameters, as in `locate_arrays()`.
    n_samples : int, default 1000
        Number of pdf samples, as in `locate_arrays()`.
    method : str, default "EDT_OT_WT"
        Likelihood, as in `locate_arrays()`.
    sigma_time : float, default 0.2
        Travel-time (model) error (s), read only with ``gau2=False`` or
        ``method="GAU_ANALYTIC"``, as in `locate_arrays()`.
    correlation_length : float, default 0.0
        Correlation length (m), as in `locate_arrays()`.
    gau2 : tuple or bool, default (0.02, 0.05, 2.0)
        Model error ``(fraction, min, max)``: a fraction of the travel time,
        at least ``min`` and at most ``max`` (s), added to the pick errors;
        or False for ``sigma_time``. Raise it for a poor velocity model.
    min_picks : int, default 4
        Fewest picks to locate an event.
    max_picks : int, default 2000
        Most picks used.
    min_s_picks : int, default 0
        Fewest S picks to locate an event.
    vp_vs_ratio : float, optional
        S travel times from the P grids times this ratio (NLLoc's `LOCMETH`
        `VpVsRatio`), as in `locate_arrays()`; computed grids are then P
        grids only.
    max_station_grid_distance : float, default inf
        Ignore stations farther from the search grid centre (m).
    min_station_grid_distance : float, default 0.0
        Ignore stations nearer to the search grid centre (m).
    angles : bool, default True
        Report take-off angles from the grids' angle grids.
    phase_ids : sequence of (str, list of str), optional
        ``LOCPHASEID`` pairs, as in `locate_arrays()`.
    delays : sequence of (str, str, float) or pandas.DataFrame, default ()
        Station delays ``(station, phase, delay s)`` (``LOCDELAY``), or the
        table that `seis.locate.invert_velocity_model()` returns,
        subtracted from the pick times of every channel of the station: the
        same form as `seis.locate.hypoinverse.locate()`'s ``delays``. The
        station is a station code, or ``NET.STA`` where several networks
        of ``stations`` use the code (a bare code is then refused); the
        phase is ``P``, ``S`` or a pick's own phase code (``Pn``), as in
        `locate_arrays()`. A station not in ``stations`` raises
        ``ValueError``. Each arrival's ``time_correction`` is its delay
        (none where 0).
    exclude : sequence of (str, str), default ()
        ``LOCEXCLUDE`` arrivals to ignore, as in `locate_arrays()`.
    seed : int, default 0
        Random seed of the pdf samples (see Notes).
    legacy_nonlinloc : bool, default False
        Reproduce the original's defects, as in `locate_arrays()`.
    **extra
        No other keywords: an unknown one raises ``TypeError``, as Python
        does, and a keyword of the original program or of the former API
        raises ``TypeError`` naming its replacement.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind of ``catalog``, in which each located event has a new
        preferred origin: time, latitude, longitude and depth (m) of the
        maximum-likelihood point; errors from the covariance; the 68%
        confidence ellipsoid (m); quality (phase and station counts, RMS,
        gaps, distances in degrees); arrivals linked to the picks
        (residual, posterior weight, distance in degrees, azimuth, take-off
        angle from down, station correction); and comments with the search
        summary and the rectangular coordinates. Events not located keep
        their origins. `locate_arrays()` gives the raw arrays (the pdf
        samples of ``keep_scatter`` and the pdf of ``keep_pdf`` included).
        ``catalog`` is not changed. An ObsPy result is immutable
        (`seis.core.to_catalog()`) and shares unchanged objects (picks,
        unchanged origins, ...) with ``catalog``; `seis.core.to_obspy()`
        gives an editable copy. A pydantic result shares them too: deepcopy
        it to edit them.

    Warns
    -----
    LocationFailedWarning
        One warning listing the events rejected because their best point is at a
        side or the bottom of the search grid, naming the side and what to
        raise, and one the others that were not located, with the reason.
    PickSkippedWarning
        Rejected picks, picks without a station code or of a phase seis does
        not know, without a time or with an infinite or negative time
        uncertainty, and picks dropped by the location.
    MissingStationWarning
        Picks on channels without coordinates.
    MissingElevationWarning
        Stations without an elevation, taken at sea level.
    DuplicatePickWarning
        Second P or S picks of an event at a station.
    EventSkippedWarning
        Events without usable picks.
    SearchEdgeWarning
        Located events whose maximum likelihood is within half a node
        spacing of an edge of the search grid: one warning for the top
        (which the oct-tree search, as NonLinLoc, does not reject), one for
        the other edges, and one for events of which much of the probability
        is at a side or the bottom: the expectation is within one standard
        deviation of it, so the uncertainties are too small.
    PoorFitWarning
        Located events whose RMS residual is more than 3 times the root mean
        square of their pick and model errors: often events outside the search
        grid, which can get a place inside it with small uncertainties, a wrong
        velocity model or its units, or wrong picks, which the EDT methods may
        have left out of a good location.

    Notes
    -----
    The uncertainties hold for errors of the picks, not for a wrong velocity
    model: with a made-up 3D earth located in its mean model by depth, 10 % of the
    epicentres were inside their 68 % ellipses.

    With ``grids``, the automatic search grid starts no higher than the
    grids and ends at their bottom, or at the last node above a ``max_depth``
    that is given, which they must reach. Horizontally it ends where 3D grids
    end, at the area that all of them cover, as an event beyond it has no
    travel times for some of the picks: ``margin`` does not reach farther,
    and the warnings of events at a side name the sides where the grids end
    the search. If they share no area, give a ``search_grid`` (without one it
    is a ``ValueError``). 2D grids do not shorten it horizontally, so they
    must reach it (as those of `travel_time_grids()` with the same ``margin``
    do, for any ``search_spacing``). A ``search_grid`` that is given stays as
    it is. Picks whose grids do not cover the search grid are dropped as
    ``grid_too_small`` with a `PickSkippedWarning`, which names its extent.

    With a 3D model, the travel-time grids are on the model's nodes and in
    its frame (`travel_time_grids()`), and the automatic search grid
    spans the model, from its first node to its last (to ``max_depth``)
    with ``search_spacing``. ``grid_spacing`` and ``margin`` are refused, a
    ``projection`` other than the model's, a ``max_depth`` or a
    ``search_grid`` outside the model raise ``ValueError``, and picks of
    stations outside the model are dropped (with a
    `GridFailedWarning` and a `PickSkippedWarning`), as are
    S picks when the model has no ``vs``.

    The random stream of each event is `seis.core.tables.stream_ids()`:
    from its picks (times, codes and phase hints), never from resource
    ids, so the same picks and ``seed`` give the same result on every run.

    Events that the event tables leave out are unchanged too, with the
    warnings of `seis.core.tables`.

    Examples
    --------
    ```python
    import seis.locate.nonlinloc as nll
    from seis import examples

    ex = examples.load()
    located = nll.locate(ex.catalog, ex.inventory, ex.model)
    depth = located.origins.query("preferred")["depth"].iloc[0]
    print(f"depth {depth:.0f} m (true {ex.truth.depth[0]:.0f} m)")  # 8409 (8387)
    ```

    More in the [NonLinLoc guide](../user-guide/nonlinloc.qmd).
    """
    reject_unknown("locate", extra, _REPLACED)
    # parameters first, so errors come before any work on the catalog
    params = DEFAULTS.collect(locals(), _CATALOG_KEYWORDS)
    delays = DEFAULTS.value("delays", params.pop("delays", None))
    station_delays = _delays.check_delays(delays)
    _check_octree(octree)
    _check_sigma_time(sigma_time, method, gau2)
    T.check_input(catalog)
    _check_sources(velocity_model, grids, solver=solver, grid_spacing=grid_spacing)
    velocity_model = sio.as_velocity_model(velocity_model, program="NonLinLoc")
    grids = None if grids is None else _grid_pairs(grids)
    model = None
    if grids is None and _is_3d(velocity_model):
        if grid_spacing is not None or margin is not None:
            raise ValueError(
                "grid_spacing and margin: a 3D velocity model fixes the grids and "
                "the search volume (its nodes and bounds); leave them out"
            )
        model, *bounds, projection = _velocity_model(velocity_model, projection)
    elif grids is None:
        velocity_model = check_velocity_model(velocity_model)
    uncertainty = positive(
        "pick_uncertainty", DEFAULTS.value("pick_uncertainty", pick_uncertainty)
    )
    spacing = positive(
        "search_spacing", DEFAULTS.value("search_spacing", search_spacing)
    )
    grid_spacing = positive(
        "grid_spacing", DEFAULTS.value("grid_spacing", grid_spacing)
    )
    margin = not_negative("margin", DEFAULTS.value("margin", margin))
    solver = _solver(solver)
    if max_depth is not None and not math.isfinite(float(max_depth)):
        raise ValueError(f"max_depth: must be finite, got {max_depth!r}")
    projection = _projection(grids, as_projection(projection))
    # what to change where the search grid is too small
    given = (grids is not None, model is not None, max_depth is not None)
    widen = _widening(search_grid is not None, *given)
    if model is not None:
        search_grid = _model_search_grid(bounds, search_grid, max_depth, spacing)
    _nll.check_params(
        **({} if search_grid is None else _search_inputs(search_grid)), **params
    )

    # NonLinLoc reads picks (and the phases of the reference origin's
    # arrivals), so an unreadable origin leaves out only that origin
    tables = T.to_tables(catalog, need_origin=False)
    ev = tables.events
    picks, receivers = collect(tables, stations, uncertainty)
    if station_delays:
        params["delays"] = label_delays(station_delays, receivers, picks["label"])
    # A channel without coordinates neither sizes nor centres the grids.
    located = np.isfinite(receivers[["latitude", "longitude"]]).all(axis=1)
    receivers = receivers[located]
    order = np.unique(picks["event"].to_numpy(dtype=np.int64))
    skipped = (
        ev["event_id"]
        .to_numpy(dtype=object)[np.setdiff1d(np.arange(len(ev)), order)]
        .tolist()
    )
    _warn.skip_events("without usable picks", skipped)
    if not len(order):
        return T.output_results(catalog, tables, {})

    # The projection, search grid and depths come from the stations and
    # the parameters only, so an event's location does not depend on the
    # other events of the call (convention 12).
    _, every = _station_rows(receivers, warn=False)
    lat, lon, az = every.T
    if projection is None:
        projection = _centre_projection(lat, lon)
    lab = list(dict.fromkeys(picks["label"]))
    ax, ay = projection.to_xy(lat, lon)
    if search_grid is None:
        if max_depth is None:
            max_depth = (
                DEFAULTS["max_depth"]
                if grids is None
                else min(
                    o[-1] + (n[-1] - 1) * s[-1]
                    for o, s, n in (geometry(g) for g, _ in grids)
                )
            )
        bottom = float(max_depth)
        z_top = math.floor(az.min() / spacing) * spacing - spacing
        if grids is not None:
            # inside the grids: NLLoc rejects grids the search grid leaves
            z_top = max([z_top, *(geometry(g)[0][-1] for g, _ in grids)])
            bottom = z_top + math.floor((bottom - z_top) / spacing) * spacing
        boxes = [geometry(g) for g, _ in grids or () if g.ndim == 3]
        area = _common_area(boxes) if boxes else None
        search_grid = _search_grid((ax, ay), z_top, bottom, margin, spacing, area)
        if area is not None:
            search_grid = _fitted(search_grid, boxes)
            if params.get("search") != "grid" and min(search_grid[0][:2]) < 2:
                raise ValueError(
                    "search_spacing: must fit in the area that the grids share with "
                    f"each other and with the stations and margin, got {spacing:g} m "
                    f"({_extent(search_grid)}); an oct-tree search takes at least 2 "
                    "nodes"
                )
            # the sides where the grids end it: also the bottom without max_depth
            cut = np.vstack([_cut_sides((ax, ay), margin, area), [False, not given[2]]])
            names = _side_names(cut, _side_labels(projection, search_grid))
            widen = _widening(False, *given, ends=names, all_sides=bool(cut[:2].all()))
    shape, origin, sp = search_grid
    # S times from the P grids with vp_vs_ratio, as NLLoc's GTFILES P
    wanted = ("P",) if vp_vs_ratio is not None else ("P", "S")
    if model is not None:
        # the phases the model has velocities of; picks of the others have
        # no grid
        phases = [p for p in wanted if _MODEL_VARIABLE[p] in grids_of(model)]
        computed = _travel_time_grids(
            receivers,
            model,
            True,
            projection=None,
            phases=phases,
            grid_spacing=None,
            margin=None,
            max_distance=None,
            max_depth=None,
            top=None,
            mode=None,
            labels=lab,
            directory=None,
            max_memory=None,
            solver=solver,
            warn=False,
        )
        grids = _grid_pairs(computed)
    elif grids is None:
        assert is_layered(velocity_model)  # (checked above)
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
        computed = _travel_time_grids(
            receivers,
            velocity_model,
            True,
            projection=projection,
            phases=wanted,
            grid_spacing=grid_spacing,
            margin=None,
            max_distance=1.05 * reach + 2 * grid_spacing,
            max_depth=bottom + grid_spacing,
            top=top,
            mode="2D",
            labels=lab,
            directory=None,
            max_memory=None,
            solver=solver,
            warn=False,
        )
        grids = _grid_pairs(computed)

    known = _known_phases(grids, phase_ids)
    # the pick's own phase code (Pn, Pg...) selects grids, phase ids,
    # delays and exclusions, unless only its P/S is known
    hint = picks["phase_hint"].astype(str).str.strip().to_numpy(dtype=object)
    phase = np.where(
        np.isin(hint, list(known)), hint, picks["phase"].to_numpy(dtype=object)
    )
    event = picks["event"].to_numpy(dtype=np.int64)
    offsets = np.append(np.searchsorted(event, order), len(picks))
    random_stream = T.stream_ids(tables)[order]
    result = _locate(
        picks["label"].tolist(),
        phase.tolist(),
        epoch_seconds(picks["time"].to_numpy()),
        picks["error"].to_numpy(dtype=np.float64),
        offsets.astype(np.int64),
        grids,
        search_grid,
        weight=None,
        instrument=None,
        random_stream=random_stream,
        projection=projection,
        **params,
    )
    dropped = [
        (int(k), DROP_REASONS[int(r)])
        for k, r in zip(result["dropped_pick"], result["dropped_reason"], strict=True)
    ]
    ids = picks["resource_id"].to_numpy(dtype=object)
    for small, reason in (
        (False, "not used"),
        (
            True,
            "not used, as the search grid reaches beyond their travel-time grids "
            f"({_extent(search_grid)}): give a smaller search_grid, or a smaller "
            "margin or max_depth where it is automatic, or larger travel-time grids",
        ),
    ):
        unused = [f"{ids[k]} ({r})" for k, r in dropped if (r == _TOO_SMALL) is small]
        _warn.warn_events(
            PickSkippedWarning, reason, unused, noun="pick(s)", count=len(unused)
        )
    event_ids = ev["event_id"].to_numpy(dtype=object)[order]
    sides = _side_labels(projection, search_grid)
    located = _warn_failed(event_ids, result, search_grid, widen, sides)
    _warn_edges(event_ids, result, search_grid, widen, sides)
    _warn_misfit(event_ids, result, picks["error"].to_numpy(dtype=np.float64))
    results = result_rows(tables, picks, order, result, projection, located)
    return T.output_results(catalog, tables, results)


#: Why a pick is dropped whose travel-time grid does not cover the search grid.
_TOO_SMALL = "grid_too_small"


def _extent(search_grid) -> str:
    """The first and last x, y and depth of ``search_grid``, for a message."""
    return ", ".join(
        f"{name} {o:.0f} to {o + (n - 1) * s:.0f} m"
        for name, n, o, s in zip(("x", "y", "depth"), *search_grid, strict=True)
    )


def _widening(
    own_grid: bool,
    own_times: bool,
    model_3d: bool,
    cut: bool,
    ends: str = "",
    all_sides: bool = False,
) -> str:
    """What to change where the search grid is too small; ``cut``: a
    ``max_depth`` was given; ``ends``: where 3D travel-time grids end it, and
    whether that is at ``all_sides`` (but the top and bottom)."""
    if own_grid:
        return "a larger search_grid"
    if model_3d:
        deeper = "a larger max_depth (bottom), or " if cut else ""
        return f"{deeper}a larger velocity model, which bounds the search"
    if ends:
        rest = ["margin (sides)"] * (not all_sides) + ["max_depth (bottom)"] * cut
        elsewhere = f"; elsewhere a larger {' or '.join(rest)}, which they must reach"
        return (
            f"larger travel-time grids, which end the search grid ({ends})"
            f"{elsewhere if rest else ''}"
        )
    too = ", with travel-time grids computed with the same" if own_times else ""
    return f"a larger margin (sides) or max_depth (bottom){too}"


#: The sides of the search grid: names of the low and the high end of an axis.
_SIDES = (("west", "east"), ("south", "north"), ("top", "bottom"))


def _side_labels(projection, search_grid) -> tuple:
    """`_SIDES`, or in a frame that is turned against north the ends of x and y."""
    shape, origin, spacing = (np.asarray(v, dtype=np.float64) for v in search_grid)
    x, y, _ = origin + (shape - 1) * spacing / 2
    lat, lon = projection.to_latlon(np.array([x, x + 100.0]), np.array([y, y]))
    east = ((lon[1] - lon[0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(lat[0]))
    if abs(lat[1] - lat[0]) < 0.2 * east:
        return _SIDES
    return (("low x", "high x"), ("low y", "high y"), _SIDES[2])


def _to_sides(points, search_grid) -> tuple[np.ndarray, np.ndarray]:
    """
    Distances (m) of ``points`` (n, 3) from the sides of ``search_grid``, (n,
    axes, low and high end), negative outside, and its spacing (axes, 1).
    """
    shape, origin, spacing = (np.asarray(v, dtype=np.float64) for v in search_grid)
    points = np.asarray(points, dtype=np.float64)
    high = origin + (shape - 1) * spacing
    return np.stack([points - origin, high - points], axis=-1), spacing[:, None]


def _side_names(near: np.ndarray, sides) -> str:
    """The names (of ``sides``) where ``near`` (axes, low and high end)."""
    return ", ".join(sides[axis][end] for axis, end in np.argwhere(near))


def _warn_failed(
    ids: np.ndarray, result: dict, search_grid, widen: str, sides
) -> np.ndarray:
    """
    Whether each event of ``result`` (event ids ``ids``) was located. One
    `LocationFailedWarning` lists the events rejected because their best point
    is at a side of ``search_grid``, naming the side and what to give
    (``widen``), and one the others, with the reason.
    """
    status = np.array([STATUS[int(v)] for v in result["status"]], dtype=object)
    located = status == "located"
    distance, spacing = _to_sides(result["hypocenter"], search_grid)
    nodes = distance / spacing
    nodes[:, 2, 0] = np.inf  # the top rejects no event
    failed, outside = [], []
    for k in np.flatnonzero(~located):
        if status[k] == "rejected":
            # the sides within a node, else the nearest (a large last cell)
            near = nodes[k] <= max(1.0, nodes[k].min())
            outside.append(f"{ids[k]} ({_side_names(near, sides)})")
            continue
        reason = REASONS[int(result["reason"][k])]
        why = status[k] if reason == "none" else f"{status[k]}, {reason}"
        failed.append(f"{ids[k]} ({why})")
    _warn.warn_events(
        LocationFailedWarning,
        "rejected, as their best point is at a side of the search grid, so they may "
        f"lie outside it: give {widen}",
        outside,
        count=len(outside),
    )
    _warn.warn_events(LocationFailedWarning, "not located", failed, count=len(failed))
    return located


def _warn_edges(
    ids: np.ndarray, result: dict, search_grid, widen: str, sides=_SIDES
) -> None:
    """
    `SearchEdgeWarning` for the located events that the edges of
    ``search_grid`` bound: one for a maximum-likelihood hypocentre within half
    a node spacing of the top, where the grid bounds the depth from above; one
    for those as near to another edge; and one for the others of which much of
    the probability lies at a side or the bottom, as their expectation is
    within one standard deviation of it.
    """
    distance, spacing = _to_sides(result["hypocenter"], search_grid)
    located = np.asarray(result["status"]) == 0
    edge = (distance <= spacing / 2) & located[:, None, None]
    top = edge[:, 2, 0].copy()
    edge[:, 2, 0] = False  # the top has a warning of its own
    _warn.warn_events(
        SearchEdgeWarning,
        f"with the maximum likelihood at the top of the search grid "
        f"({search_grid[1][2]:g} m below sea level), where the grid bounds the depth: "
        "often a sign of missing station terms (delays) or a near-surface "
        "model that does not fit the data, not of a shallow source",
        ids[top].tolist(),
    )
    at_edge = edge.any(axis=(1, 2))
    _warn.warn_events(
        SearchEdgeWarning,
        "with the maximum likelihood on an edge of the search grid, which "
        f"bounds it: give {widen}",
        [f"{ids[k]} ({_side_names(edge[k], sides)})" for k in np.flatnonzero(at_edge)],
    )
    distance, _ = _to_sides(result["expectation"], search_grid)
    variance = np.diagonal(result["covariance"], axis1=1, axis2=2)
    deviation = np.sqrt(np.maximum(variance, 0.0))[:, :, None]
    cut = (distance < deviation) & (located & ~at_edge)[:, None, None]
    cut[:, 2, 0] = False  # the ground, not the grid, ends the depths there
    _warn.warn_events(
        SearchEdgeWarning,
        "with much of the probability at a side of the search grid, which cuts it "
        f"off, so that their uncertainties are too small: give {widen}",
        [
            f"{ids[k]} ({_side_names(cut[k], sides)})"
            for k in np.flatnonzero(cut.any(axis=(1, 2)))
        ],
    )


#: RMS residual over the expected error of the arrivals from which a location
#: is suspect.
_MISFIT = 3.0


def _warn_misfit(ids: np.ndarray, result: dict, error: np.ndarray) -> None:
    """
    One `PoorFitWarning` for the located events whose RMS residual is more
    than `_MISFIT` times what the pick errors ``error`` (s, per pick) and the
    model errors make likely: the root mean square of the used arrivals' errors.
    """
    used = result["arrival_ignored"] == 0
    event = result["arrival_event"][used].astype(np.int64)
    pick = result["arrival_pick"][used].astype(np.int64)
    variance = error[pick] ** 2 + result["arrival_travel_time_error"][used] ** 2
    total = np.bincount(event, variance, minlength=len(ids))
    expected = np.sqrt(total / np.maximum(np.bincount(event, minlength=len(ids)), 1))
    rms = result["rms"]
    poor = (result["status"] == 0) & (rms > _MISFIT * expected)
    _warn.warn_events(
        PoorFitWarning,
        f"with an RMS residual over {_MISFIT:g} times the pick and model errors, so "
        "that their places and uncertainties may be wrong: they may lie outside the "
        "search grid (margin, max_depth), or the velocity model, the stations' "
        "coordinates or some picks are wrong",
        [
            f"{ids[k]} ({rms[k]:.2g} s for {expected[k]:.2g} s)"
            for k in np.flatnonzero(poor)
        ],
    )


def pdf_grid(result: dict, event: int, search_grid, *, projection=None) -> Patch:
    r"""
    Return the grid-search pdf of one event as a ``PROB_DENSITY`` grid.

    Parameters
    ----------
    result : dict
        Result of `locate_arrays()` with ``search="grid"`` and
        ``keep_pdf=True``.
    event : int
        Event index in ``result``.
    search_grid : tuple
        The ``(shape, origin, spacing)`` search grid of that call.
    projection : Projection or str, optional
        The frame of the search grid, stored in the grid's attrs.

    Returns
    -------
    seis.Patch
        A ``PROB_DENSITY`` grid (`seis.core.grid`): ln pdf (normalized
        over m³) at each search node (NaN where a pick has no travel time).

    Raises
    ------
    ValueError
        If ``result`` has no grid-search pdf for ``event``.

    Notes
    -----
    The values are $\ln \sigma(\mathbf{x}_n)$, the posterior density at the
    nodes $\mathbf{x}_n$ (m⁻³) scaled so that
    $\Delta V \sum_n \sigma(\mathbf{x}_n) = 1$, with $\Delta V$ the
    volume (m³) of a search-grid cell. The likelihood that defines it is in
    [About NonLinLoc](../about/nonlinloc.qmd#method).
    """
    shape, origin, spacing = search_grid
    rows = result["pdf"][result["pdf_event"] == event]
    if len(rows) != int(np.prod(shape)):
        raise ValueError(
            "the result has no grid-search pdf for this event (keep_pdf, search='grid')"
        )
    return make_grid(
        np.ascontiguousarray(rows[:, 6]).reshape(tuple(shape)),
        origin=origin,
        spacing=spacing,
        grid_type="PROB_DENSITY",
        projection=projection,
    )
