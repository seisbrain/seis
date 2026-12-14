"""
Earthquake location with the Rust rewrite of NonLinLoc: travel-time grids
(Vel2Grid and Grid2Time, with fast-marching or Podvin-Lecomte solvers) and the
probabilistic, non-linear location of NLLoc (oct-tree or grid search).

Catalog functions follow ObsPy/QuakeML conventions: depths in metres
below sea level, times as ``UTCDateTime``, distances in degrees in
arrivals. Array functions use NonLinLoc's rectangular km (x east, y north,
z depth below sea level) and float seconds since 1970-01-01.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from aseis._aseis import nonlinloc as _nll
from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.params import Defaults
from aseis.core.stations import StationsLike, channel_table
from aseis.core.velocity import VelocityModel
from aseis.nonlinloc._grid import Grid, Projection, as_projection, read_grid

PROGRAM = "nonlinloc"

DEFAULTS = Defaults(
    {
        **_nll.DEFAULTS,
        # node spacing (km) of the velocity and travel-time grids
        "grid_spacing": 0.5,
        # node spacing (km) of the search grid
        "search_spacing": 1.0,
        # horizontal margin (km) around the stations
        "margin": 30.0,
        # bottom of the grids and search grid (km below sea level)
        "max_depth": 40.0,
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

STATUS = dict(_nll.STATUS)
"""Names of the location status codes (``status`` column)."""
REASONS = dict(_nll.REASONS)
"""Names of the reasons an event was not located (``reason`` column)."""
DROP_REASONS = dict(_nll.DROP_REASONS)
"""Names of the reasons a pick was dropped (``dropped_reason`` column)."""
IGNORE_REASONS = dict(_nll.IGNORE_REASONS)
"""Names of the reasons an arrival was not used (``arrival_ignored`` column)."""


class NonLinLocWarning(aw.AseisWarning):
    """Base class of the warnings of :mod:`aseis.nonlinloc`."""


class LocationFailedWarning(NonLinLocWarning, aw.LocationFailedWarning):
    """Events not located (rejected on the grid boundary, too few phases...)."""


class EventSkippedWarning(NonLinLocWarning, aw.EventSkippedWarning):
    """Events left out: no usable picks."""


class PickSkippedWarning(NonLinLocWarning, aw.PickSkippedWarning):
    """
    Picks not used, with the reason.

    The reasons are no time, an invalid uncertainty, or a drop by the
    location (``DROP_REASONS``: no grid, grid too small for the search
    grid...). Picks on channels without coordinates
    (:class:`MissingStationWarning`) and duplicates
    (:class:`DuplicatePickWarning`) are skipped picks too.
    """


class MissingStationWarning(PickSkippedWarning, aw.MissingStationWarning):
    """Picks on channels without coordinates (left out)."""


class DuplicatePickWarning(PickSkippedWarning, aw.DuplicatePickWarning):
    """
    Picks dropped by the location as duplicates.

    A duplicate is another pick of the same station and phase
    (``duplicates``).
    """


class GridFailedWarning(NonLinLocWarning):
    """Stations whose travel-time grid could not be computed."""


def _warn(category: type[NonLinLocWarning], what: str, items: Sequence[str]) -> None:
    """
    One warning of ``category``: ``"<n> <what>: a, b and <m> more"``,
    counting every item (:func:`aseis.core.warnings.warn_events`).
    """
    noun, _, rest = what.partition(" ")
    aw.warn_events(category, rest, items, noun=noun, count=len(items))


def stream_id(resource_id) -> int:
    """
    Return the random stream of an event, from its resource id alone.

    :func:`locate` draws an event's pdf samples from this stream (with
    ``seed``), so they do not depend on the other events of a call. Give
    it as ``stream`` to :func:`locate_arrays` to sample the same way.

    Parameters
    ----------
    resource_id : str or ResourceIdentifier
        The event's resource id (a str, or an ObsPy or pydantic
        ``ResourceIdentifier``).

    Returns
    -------
    int
        The stream id (:func:`aseis.core.tables.stream_id`).
    """
    return T.stream_id(resource_id)


def station_label(network: str, station: str, location: str = "") -> str:
    """
    Return the station label of a travel-time grid, ``NET_STA_LOC``.

    Parameters
    ----------
    network : str
        Network code.
    station : str
        Station code.
    location : str, default ""
        Location code; empty becomes ``--``.

    Returns
    -------
    str
        The label, e.g. ``"XX_STA_--"``.
    """
    return f"{network}_{station}_{location or '--'}"


def _centre_projection(lat: np.ndarray, lon: np.ndarray) -> Projection:
    """
    Azimuthal equidistant projection around the mean position; the mean
    longitude is circular, so networks across the antimeridian work.
    """
    rad = np.radians(lon)
    centre = math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean()))
    return Projection.azimuthal_equidistant(float(lat.mean()), centre)


def _default(name: str, value):
    return DEFAULTS.value(name, value)


def _solver(solver: str | None) -> str:
    """The travel-time solver, checked before any work."""
    solver = _default("solver", solver)
    if solver not in ("fmm", "plfd"):
        raise ValueError(f"solver must be 'fmm' or 'plfd', got {solver!r}")
    return solver


# ------------------------------------------------------------- grids


def _layers(model: VelocityModel, z_top: float) -> np.ndarray:
    """``(n, 7)`` layer table; the first layer is extended up to ``z_top``."""
    depth = model.depth.copy()
    depth[0] = min(depth[0], z_top)
    n = len(depth)
    return np.column_stack(
        [
            depth,
            model.vp,
            np.zeros(n),
            model.vs,
            np.zeros(n),
            np.full(n, 2.7),
            np.zeros(n),
        ]
    )


def _station_rows(stations: StationsLike):
    """(label, latitude, longitude, z km) per station (first channel)."""
    table = channel_table(stations)
    rows = {}
    # itertuples gives namedtuples (the stubs say plain tuples)
    for r in cast(Iterable[Any], table.itertuples(index=False)):
        label = station_label(r.network, r.station, r.location)
        if label in rows:
            continue
        z = -(float(r.elevation) - float(r.depth or 0.0)) / 1000.0
        rows[label] = (float(r.latitude), float(r.longitude), z)
    return rows


def travel_time_grids(
    stations: StationsLike,
    velocity_model: VelocityModel,
    *,
    projection=None,
    phases: Sequence[str] = ("P", "S"),
    grid_spacing: float | None = None,
    margin: float | None = None,
    max_distance: float | None = None,
    max_depth: float | None = None,
    top: float | None = None,
    mode: str | None = None,
    angles: bool | None = None,
    labels: Sequence[str] | None = None,
    directory=None,
    max_memory: int | None = None,
    solver: str | None = None,
) -> list[Grid]:
    """
    Compute travel-time grids of a 1D velocity model for each station and phase.

    This is NonLinLoc's Vel2Grid and Grid2Time in one call. Two solvers
    compute the times (``solver``), neither reproducing Grid2Time's numbers
    exactly (see Notes). To reproduce NLLoc numbers, compute the grids with
    NonLinLoc's Grid2Time and read them with :func:`read_grid`.

    Parameters
    ----------
    stations : Inventory or DataFrame
        Station coordinates (see :func:`aseis.core.channel_table`); one
        grid per network, station and location, labelled ``NET_STA_LOC``
        (:func:`station_label`), at the first channel's coordinates
        (elevation and burial depth honoured).
    velocity_model : VelocityModel
        Layered model, depths in km below sea level; the top layer is
        extended up to the highest station.
    projection : Projection or str, optional
        Map projection (or TRANS string) of the rectangular frame; by
        default azimuthal equidistant around the mean station position.
    phases : sequence of str, default ("P", "S")
        Phases to compute: ``"P"`` and/or ``"S"``.
    grid_spacing : float, default 0.5
        Node spacing (km).
    margin : float, default 30.0
        Horizontal margin (km) around the stations; the grids cover the
        stations plus ``margin``, which holds the default search grid of
        :func:`locate` (2D grids reach from each station to the far
        corners of that box).
    max_distance : float, optional
        Reach (km) of 2D grids from each station, instead of ``margin``.
    max_depth : float, default 40.0
        Bottom of the grids (km below sea level).
    top : float, optional
        Top of the grids (km below sea level, negative above); the grids
        always reach one node above the highest station, so a deeper
        ``top`` has no effect.
    mode : str, default "2D"
        ``"2D"`` (distance-depth grids, enough for a 1D model) or ``"3D"``.
    angles : bool, default True
        Also compute take-off angles (attached as ``grid.angles``).
    labels : sequence of str, optional
        Compute the grids of these station labels only; they are still
        sized, and the default projection centred, from all ``stations``.
        A label not among ``stations`` raises ``ValueError``.
    directory : str or Path, optional
        Write each grid there as it is computed, as Grid2Time does
        (``<directory>/aseis.<phase>.<label>.time`` and ``.angle``), and
        return the grids memory-mapped from those files.
    max_memory : int, default 2147483648
        Bytes of working memory of the stations computed at the same time
        (see Notes); at least one station runs.
    solver : str, default "plfd"
        ``"plfd"`` (Podvin-Lecomte) or ``"fmm"`` (fast marching).

    Returns
    -------
    list of Grid
        One ``TIME2D`` or ``TIME`` grid per station and phase, with
        ``source``, ``phase``, ``projection`` and ``angles``. Stations
        whose grid fails (e.g. below the grid) are left out with a
        :class:`GridFailedWarning`. Results share unchanged objects with
        the input; deepcopy to edit them (a given :class:`Projection` is
        the grids' own ``projection``).

    Notes
    -----
    The solvers:

    * ``"plfd"`` (default): Podvin-Lecomte finite differences, Grid2Time's
      method, 6-8 times as fast as ``"fmm"`` in 3D and 2.5-3 times in 2D.
      It differs from Grid2Time by at most 1.0% of the travel time (mean
      0.1%) and is never less accurate than Grid2Time on the test models,
      but late by up to 0.049 s on gradient models and 0.042 s with the
      source 0.25 km above a 1:5 contrast, where fast marching errs by up
      to 0.027 and 0.025 s.
    * ``"fmm"``: an independent fast-marching eikonal solver. 2D grids are
      solved on the station's plane alone (Grid2Time solves a slab of two
      planes), and second-order differences are not taken across velocity
      interfaces, where the time has a kink. Against exact solutions on
      0.5 km grids it is the more accurate solver on most gradient and
      layered models; it is early where a head wave overtakes the direct
      wave (up to 0.048 s at a 1:5 contrast, Grid2Time 0.047 s late) and
      in steep gradients (velocity rising by 0.3 and 1 km/s per km from 1
      and 1.5 km/s, over 5% per cell). On layered test models it differs
      from Grid2Time by at most 0.7% (2D) and 1.2% (3D) of the travel
      time, 1.4% with a low-velocity zone.

    ``max_memory`` counts each station running as 20 bytes per travel-time
    grid node plus 3.6 MB for the refined grid around the station in 3D
    with ``"fmm"``, and 8 bytes per node, 12 per node of a 2D grid, plus a
    few MB with ``"plfd"``. Finished grids are not counted; with
    ``directory`` they are not held in memory either.
    """
    spacing = float(_default("grid_spacing", grid_spacing))
    margin = float(_default("margin", margin))
    max_depth = float(_default("max_depth", max_depth))
    mode = _default("mode", mode)
    angles = _default("angles", angles)
    max_memory = int(_default("max_memory", max_memory))
    solver = _solver(solver)
    if max_memory < 0:
        raise ValueError(f"max_memory must be >= 0, got {max_memory}")
    if mode not in ("2D", "3D"):
        raise ValueError(f"mode must be '2D' or '3D', got {mode!r}")
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
    # the grids' size and projection come from all stations, so grids
    # computed for some of them are those of all (and cover locate's
    # default search volume)
    rows = _station_rows(stations)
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
    lat = np.array([v[0] for v in rows.values()])
    lon = np.array([v[1] for v in rows.values()])
    z = np.array([v[2] for v in rows.values()])
    if projection is None:
        projection = _centre_projection(lat, lon)
    projection = as_projection(projection)
    assert projection is not None  # (not None in, not None out)
    x, y = projection.to_xy(lat, lon)
    z_top = math.floor(z.min() / spacing) * spacing - spacing
    if top is not None:
        z_top = min(z_top, math.floor(float(top) / spacing) * spacing)
    nz = math.ceil((max_depth - z_top) / spacing) + 1
    if mode == "2D":
        if max_distance is None:
            # from each station to the corners of the stations' box plus
            # margin, which holds locate's automatic search grid for any
            # search spacing
            cx = np.array([x.min() - margin, x.max() + margin])
            cy = np.array([y.min() - margin, y.max() + margin])
            max_distance = float(
                np.hypot(
                    x[:, None, None] - cx[None, :, None],
                    y[:, None, None] - cy[None, None, :],
                ).max()
            )
        ny = math.ceil(float(max_distance) / spacing) + 2
        shape = [2, ny, nz]
        origin = [0.0, 0.0, z_top]
    else:
        x0 = math.floor((x.min() - margin) / spacing) * spacing
        y0 = math.floor((y.min() - margin) / spacing) * spacing
        nx = math.ceil((x.max() + margin - x0) / spacing) + 1
        ny = math.ceil((y.max() + margin - y0) / spacing) + 1
        shape = [nx, ny, nz]
        origin = [x0, y0, z_top]
    layers = _layers(velocity_model, z_top)
    xyz = np.column_stack([x, y, z])[np.isin(list(rows), lab)]
    phases = list(phases)
    if not phases:
        raise ValueError("no phases")
    # all phases in one call: their stations share the threads
    models = [
        _nll.vel2grid(layers, shape, origin, [spacing] * 3, wave=phase)
        for phase in phases
    ]
    res = _nll.grid2time(
        models,
        origin,
        [spacing] * 3,
        lab,
        xyz,
        phase=phases,
        mode=mode,
        angles=angles,
        max_memory=max_memory,
        directory=None if directory is None else str(directory),
        transform=projection.transform,
        solver=solver,
    )
    jobs = [
        (phase, label, sxyz)
        for phase in phases
        for label, sxyz in zip(lab, xyz, strict=True)
    ]
    out, failed = [], []
    two = "2D" if mode == "2D" else ""
    for (phase, label, sxyz), r in zip(jobs, res, strict=True):
        if "error" in r:
            failed.append(f"{label} {phase}: {r['error']}")
            continue
        if "root" in r:
            out.append(read_grid(r["root"] + ".time", phase=phase))
            continue
        src = (label, *map(float, sxyz))
        ang = None
        if angles:
            ang = Grid(
                r["angles"],
                origin,
                [spacing] * 3,
                f"ANGLE{two}",
                projection=projection,
                source=src,
                phase=phase,
            )
        out.append(
            Grid(
                r["times"],
                origin,
                [spacing] * 3,
                f"TIME{two}",
                projection=projection,
                source=src,
                phase=phase,
                angles=ang,
            )
        )
    _warn(GridFailedWarning, "travel-time grid(s) failed", failed)
    return out


# ------------------------------------------------------------- locate


def _grid_inputs(grids: Sequence[Grid]) -> dict:
    """The parallel ``grid_*`` lists of the binding."""
    sources = []
    for g in grids:
        if not g.grid_type.startswith("TIME") or g.source is None or g.phase is None:
            raise ValueError(
                f"{g!r}: locate needs TIME/TIME2D grids with a source and a phase"
            )
        sources.append(g.source)
    return {
        "grid_times": [g.data for g in grids],
        "grid_station": [s.label for s in sources],
        "grid_phase": [g.phase for g in grids],
        "grid_mode": ["2D" if g.is_2d else "3D" for g in grids],
        "grid_origin": np.array([g.origin for g in grids], dtype=float).reshape(-1, 3),
        "grid_spacing": np.array([g.spacing for g in grids], dtype=float).reshape(
            -1, 3
        ),
        "grid_source": np.array([s[1:] for s in sources], dtype=float).reshape(-1, 3),
        "grid_angles": [None if g.angles is None else g.angles.data for g in grids],
    }


def locate_arrays(
    station,
    phase,
    time,
    error,
    offsets,
    grids: Sequence[Grid],
    search_grid,
    *,
    weight=None,
    instrument=None,
    stream=None,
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
    """
    Locate events from pick columns, as NLLoc does.

    Parameters
    ----------
    station : sequence of str
        Station label of each pick, matching a grid's ``source.label``.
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
    grids : sequence of Grid
        Travel-time grids (``TIME``/``TIME2D`` with source and phase;
        float32 or float64 data, e.g. memory-mapped, used without copying),
        with optional angle grids.
    search_grid : tuple
        ``(shape, origin, spacing)`` of the search grid (``LOCGRID``; km, z
        depth below sea level). Every grid of a pick must cover it, or the
        pick is dropped as ``grid_too_small``.
    weight : array_like of float, optional
        A priori pick weights (1 if not given).
    instrument : sequence of str, optional
        Instrument of each pick; a leading ``*`` marks a pick without
        absolute timing.
    stream : array_like of int, optional
        Random stream of each event (by default its position); see
        :func:`stream_id`.
    search : str, default "octree"
        ``"octree"`` or ``"grid"`` (``LOCSEARCH``).
    octree : tuple, default (10, 10, 5, 0.01, 20000, True)
        ``(nx, ny, nz, min_node_size, max_nodes, stop_on_min_node_size)``;
        the last is a bool (the scatter count is ``num_scatter``).
    num_scatter : int, default 1000
        Number of scatter samples requested (``LOCSEARCH``; see Notes).
    method : str, default "EDT_OT_WT"
        ``"EDT"``, ``"EDT_OT_WT"``, ``"EDT_OT_WT_ML"`` or ``"GAU_ANALYTIC"``
        (``LOCMETH``).
    sigma_time : float, default 0.2
        Travel-time error (s; ``LOCGAU``).
    correlation_length : float, default 0.0
        Correlation length (km) of travel-time errors (``LOCGAU``).
    gau2 : tuple or bool, default (0.02, 0.05, 2.0)
        ``LOCGAU2`` ``(fraction, min, max)``, or False for none.
    min_phases : int, default 4
        Fewest phases to locate an event (``LOCMETH``).
    max_phases : int, default 2000
        Most phases used (``LOCMETH``).
    min_s_phases : int, default 0
        Fewest S phases to locate an event (``LOCMETH``).
    max_station_distance : float, default 9999.0
        Ignore stations farther from the search grid centre (km;
        ``LOCMETH``).
    min_station_distance : float, default -1.0
        Ignore stations nearer to the search grid centre (km; ≤ 0 turns it
        off; ``LOCMETH``).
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
        Map projection (or TRANS string) from the rectangular frame to
        latitudes and longitudes, normally that of the grids; see Notes.
    delays : sequence of (str, str, float), default ()
        ``LOCDELAY`` ``(station, phase, delay s)``, subtracted from the pick
        times.
    exclude : sequence of (str, str), default ()
        ``LOCEXCLUDE`` ``(station prefix, phase or "*")`` arrivals to ignore.
    seed : int, default 0
        Random seed of the scatter samples and the oct-tree statistics
        computed from them (each event's stream is ``stream``).
    keep_scatter : bool, default False
        Return the scatter samples.
    keep_pdf : bool, default False
        Return the pdf: oct-tree leaf cells, or every grid-search node in C
        order of the search grid (see :func:`pdf_grid`).
    legacy_nonlinloc : bool, default False
        Reproduce the original's defects: minimum-misfit grid-search node,
        station counts and distances, non-orthogonal QuakeML ellipsoid
        rotation, Vp/Vs estimate and NLLoc's ``prob_max`` (see the crate's
        ``PORTING.md``).

    Returns
    -------
    dict
        Numpy columns. Per event: ``status`` (:data:`STATUS`), ``reason``
        (:data:`REASONS`), ``failure_index`` (offending pick or -1),
        ``hypocenter`` (n, 3: x, y, z km), ``origin_time``, ``latitude``,
        ``longitude`` (NaN without ``projection``), ``prob_max`` (see
        Notes), ``misfit``, ``misfit_max``, ``rms``, ``used_phase_count``,
        ``associated_phase_count``, ``used_station_count``,
        ``azimuthal_gap``, ``secondary_azimuthal_gap``,
        ``minimum_distance``, ``maximum_distance``, ``median_distance``
        (km), ``vp_vs``, ``vp_vs_pairs``, ``expectation`` (n, 3),
        ``expectation_latlon`` (n, 2), ``covariance`` (n, 3, 3; km^2),
        ``ellipsoid`` (n, 9: azimuth, dip, semi-axis of the three axes,
        shortest first; 68%), ``ellipse`` (n, 3: azimuth of the short axis,
        short and long semi-axes), ``confidence_ellipsoid`` (n, 6: QuakeML
        semi-major, semi-minor, semi-intermediate (km), plunge, azimuth,
        rotation (deg)) and ``search_info``. Per arrival:
        ``arrival_event``, ``arrival_pick`` (input row),
        ``arrival_ignored`` (:data:`IGNORE_REASONS`),
        ``arrival_travel_time``, ``arrival_residual``, ``arrival_weight``,
        ``arrival_station_xyz``, ``arrival_distance`` (km),
        ``arrival_azimuth``, ``arrival_ray_azimuth``,
        ``arrival_takeoff_angle`` (deg from the downward vertical),
        ``arrival_ray_quality``, ``arrival_travel_time_error`` and
        ``arrival_delay``. Per dropped pick: ``dropped_event``,
        ``dropped_pick`` and ``dropped_reason`` (:data:`DROP_REASONS`).
        Samples: ``scatter_event``, ``scatter`` (k, 3: x, y, z),
        ``scatter_ln_pdf`` (ln pdf, not normalized: only differences within
        an event mean something); ``pdf_event`` and ``pdf`` (k, 7: x, y, z,
        dx, dy, dz, ln pdf normalized to unit integral). Missing values are
        NaN (events not located, arrivals without travel time or take-off
        angles, ``vp_vs`` without S-P pairs).

    Notes
    -----
    ``num_scatter``: as in NLLoc, each oct-tree leaf or grid node gets its
    expected share of the samples rounded at random, so the count varies:
    the oct-tree returns at most ``num_scatter`` (typically a few fewer),
    the grid search a few more or fewer.

    ``search_grid`` coverage: a 2D grid must reach the search grid's far
    corners from its station, and its top and bottom.

    ``projection``: without one (None or ``"NONE"``) the location is in the
    rectangular frame only: ``latitude``, ``longitude`` and
    ``expectation_latlon`` are NaN (NLLoc's ``TRANS NONE`` writes y and x
    there) and azimuths are clockwise from the y axis. Ellipse and
    ellipsoid azimuths are always in the rectangular frame (clockwise from
    its y axis), whereas ``arrival_azimuth`` and ``arrival_ray_azimuth``
    are geographic.

    ``prob_max`` is the maximum of the pdf normalized to unit integral
    (km^-3), that of ``keep_pdf``; with ``legacy_nonlinloc`` it is NLLoc's
    ``Pmax``, the pdf re-evaluated at the hypocenter, unnormalized by the
    oct-tree.

    Text columns are pyarrow string arrays, as in every aseis result:
    ``pd.array(a, dtype="str")`` gives pandas strings, ``a.to_pylist()`` a
    list and ``a[i].as_py()`` one ``str``; a pyarrow scalar never equals a
    ``str``.
    """
    shape, origin, spacing = search_grid
    projection = as_projection(projection)
    if octree is not None and not (
        len(octree) == 6 and isinstance(octree[5], bool | np.bool_)
    ):
        raise TypeError(
            "octree is (nx, ny, nz, min_node_size, max_nodes, "
            "stop_on_min_node_size) with a bool last; the scatter count is "
            f"num_scatter, got {octree!r}"
        )
    kwargs = {
        "weight": None if weight is None else np.asarray(weight, dtype=np.float64),
        "instrument": None if instrument is None else [str(s) for s in instrument],
        "stream": None if stream is None else np.asarray(stream, dtype=np.int64),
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
        "use_prior_weights": use_prior_weights,
        "angles": angles,
        "phase_ids": phase_ids,
        "projection": None if projection is None else projection.trans,
        "delays": delays,
        "exclude": exclude,
        "seed": seed,
        "keep_scatter": keep_scatter,
        "keep_pdf": keep_pdf,
        "legacy_nonlinloc": legacy_nonlinloc,
        "_debug_input_addresses": _debug_input_addresses,
    }
    out = _nll.locate(
        [str(s) for s in station],
        [str(s) for s in phase],
        np.asarray(time, dtype=np.float64),
        np.asarray(error, dtype=np.float64),
        np.asarray(offsets, dtype=np.int64),
        **_grid_inputs(grids),
        search_shape=[int(v) for v in shape],
        search_origin=[float(v) for v in origin],
        search_spacing=[float(v) for v in spacing],
        **kwargs,
    )
    if projection is None or projection.name == "NONE":
        # no map projection: NLLoc's TRANS NONE puts y and x there
        for key in ("latitude", "longitude", "expectation_latlon"):
            out[key].fill(np.nan)
    samples = out.pop("scatter")
    out["scatter"] = samples[:, :3]
    out["scatter_ln_pdf"] = samples[:, 3]
    return out


def pdf_grid(result: dict, event: int, search_grid) -> Grid:
    """
    Return the grid-search pdf of one event as a ``PROB_DENSITY`` grid.

    Parameters
    ----------
    result : dict
        Result of :func:`locate_arrays` with ``search="grid"`` and
        ``keep_pdf=True``.
    event : int
        Event index in ``result``.
    search_grid : tuple
        The ``(shape, origin, spacing)`` search grid of that call.

    Returns
    -------
    Grid
        ln pdf at each search node (NaN where a pick has no travel time).

    Raises
    ------
    ValueError
        If ``result`` has no grid-search pdf for ``event``.
    """
    shape, origin, spacing = search_grid
    rows = result["pdf"][result["pdf_event"] == event]
    if len(rows) != int(np.prod(shape)):
        raise ValueError(
            "the result has no grid-search pdf for this event (keep_pdf, search='grid')"
        )
    return Grid(
        np.ascontiguousarray(rows[:, 6]).reshape(tuple(shape)),
        origin,
        spacing,
        "PROB_DENSITY",
    )
