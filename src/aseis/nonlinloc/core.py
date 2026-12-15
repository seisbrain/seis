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
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import xarray as xr

from aseis._aseis import nonlinloc as _nll
from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.grid import (
    check_grid,
    geometry,
    make_grid,
    nll_arrays,
    projection_of,
    read_grid,
    station_label,
    time_dataset,
)
from aseis.core.params import Defaults
from aseis.core.proj import Projection, as_projection
from aseis.core.stations import StationsLike, channel_table
from aseis.core.velocity import VelocityModel, check_velocity_grid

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


def _centre_projection(lat: np.ndarray, lon: np.ndarray) -> Projection:
    """
    Azimuthal equidistant projection around the mean position; the mean
    longitude is circular, so networks across the antimeridian work.
    """
    rad = np.radians(lon)
    centre = math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean()))
    return Projection.from_trans(
        f"AZIMUTHAL_EQUIDIST WGS-84 {float(lat.mean())!r} {centre!r} 0.0"
    )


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


#: Keywords that size the grids of a 1D model; a 3D model's grids are on
#: its own nodes.
_SIZING = ("grid_spacing", "margin", "max_distance", "max_depth", "top")

#: Velocity variable of each phase of a 3D model.
_MODEL_VARIABLE = {"P": "vp", "S": "vs"}


def _time_grid(r: dict, mode, origin, spacing, projection, attrs):
    """The ``TIME``/``TIME2D`` grid (a Dataset with angles) of one result."""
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
    t = make_grid(times, grid_type=f"TIME{two}", **kw)
    if angles is None:
        return t
    return time_dataset(t, make_grid(angles, grid_type=f"ANGLE{two}", **kw))


def _velocity_model(model, projection):
    """
    ``(model, origin, spacing, shape, frame)`` of a 3D velocity model: checked
    (:func:`aseis.core.velocity.check_velocity_grid`) within the node
    limit, every variable in the model's frame (which ``projection``, if
    given, must be), and cubic cells to rounding of the node coordinates,
    whose common spacing is returned for all three axes.
    """
    limit = DEFAULTS["limits"]["max_grid_nodes"]
    if isinstance(model, xr.Dataset) and any(
        v.size > limit for v in model.data_vars.values()
    ):
        raise ValueError(f"the 3D velocity model has more than {limit} nodes")
    model = check_velocity_grid(model)
    # variables without a grid_type are velocity grids (check_velocity_grid)
    model = model.assign(
        {
            name: v.assign_attrs(grid_type="VELOCITY")
            for name, v in model.data_vars.items()
            if "grid_type" not in v.attrs
        }
    )
    frame = projection_of(model)
    assert frame is not None  # (check_velocity_grid)
    for name, v in model.data_vars.items():
        own = projection_of(v)
        if own is not None and own != frame:
            raise ValueError(
                f"{name} is in projection {own.to_string()!r}, not the model's "
                f"{frame.to_string()!r}"
            )
    if projection is not None and as_projection(projection) != frame:
        raise ValueError(
            f"projection {projection!r} is not the frame of the 3D velocity model "
            f"({model.attrs['projection']!r}); leave it out"
        )
    origin, spacing, shape = geometry(model["vp"])
    # spacings inferred from node coordinates differ in the last bits
    if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0.0):
        raise ValueError(f"the model needs equal spacings on all axes, not {spacing}")
    return model, list(origin), [spacing[0]] * 3, list(shape), frame


def _model_inputs(model: xr.Dataset, phases: list[str], projection, mode):
    """``(models, origin, spacing, projection)`` of a 3D velocity model."""
    model, origin, spacing, _, frame = _velocity_model(model, projection)
    if mode != "3D":
        raise ValueError(
            "a 3D velocity model needs mode='3D' (2D grids assume a 1D model)"
        )
    models = []
    for phase in phases:
        name = _MODEL_VARIABLE.get(phase)
        if name is None:
            raise ValueError(f"phase must be 'P' or 'S', got {phase!r}")
        if name not in model.data_vars:
            raise ValueError(f"phase {phase} needs {name} in the 3D velocity model")
        # SLOW_LEN = spacing / velocity of each cell, as Vel2Grid makes it
        models.append(_nll.model_grid(model[name].data, spacing[0]))
    return models, origin, spacing, frame


def travel_time_grids(
    stations: StationsLike,
    velocity_model: VelocityModel | xr.Dataset,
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
) -> dict[tuple[str, str], xr.DataArray | xr.Dataset]:
    """
    Compute travel-time grids for each station and phase.

    This is NonLinLoc's Vel2Grid and Grid2Time in one call, for a 1D model
    or a 3D model grid. Two solvers compute the times (``solver``), neither
    reproducing Grid2Time's numbers exactly (see Notes). To reproduce NLLoc
    numbers, compute the grids with NonLinLoc's Grid2Time and read them
    with :func:`aseis.core.grid.read_grid`.

    Parameters
    ----------
    stations : Inventory or DataFrame
        Station coordinates (see :func:`aseis.core.channel_table`); one
        grid per network, station and location, labelled ``NET_STA_LOC``
        (:func:`aseis.core.grid.station_label`), at the first channel's
        coordinates (elevation and burial depth honoured).
    velocity_model : VelocityModel or xarray.Dataset
        Layered model, depths in km below sea level; the top layer is
        extended up to the highest station. Or a 3D model grid
        (:func:`aseis.core.velocity.velocity_grid`, equal spacings on all
        axes): the grids are on its nodes and in its frame (see Notes).
    projection : Projection or str, optional
        Map projection (:class:`aseis.core.proj.Projection` or its text) of
        the rectangular frame; by default azimuthal equidistant around the
        mean station position, or the frame of a 3D model (any other is a
        ``ValueError``).
    phases : sequence of str, default ("P", "S")
        Phases to compute: ``"P"`` and/or ``"S"``.
    grid_spacing : float, default 0.5
        Node spacing (km); 1D models only.
    margin : float, default 30.0
        Horizontal margin (km) around the stations; the grids cover the
        stations plus ``margin``, which holds the default search grid of
        :func:`locate` (2D grids reach from each station to the far
        corners of that box); 1D models only.
    max_distance : float, optional
        Reach (km) of 2D grids from each station, instead of ``margin``.
    max_depth : float, default 40.0
        Bottom of the grids (km below sea level); 1D models only.
    top : float, optional
        Top of the grids (km below sea level, negative above); the grids
        always reach one node above the highest station, so a deeper
        ``top`` has no effect; 1D models only.
    mode : str, default "2D" ("3D" with a 3D model)
        ``"2D"`` (distance-depth grids, enough for a 1D model) or ``"3D"``.
    angles : bool, default True
        Also compute take-off angles (packed, see
        :func:`aseis.core.grid.unpack_angles`).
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
    dict
        ``{(label, phase): grid}``: a ``TIME2D`` or ``TIME`` grid
        (:mod:`aseis.core.grid`) per station and phase with ``station``,
        ``source``, ``phase`` and ``projection`` attrs, or with ``angles`` a
        Dataset of ``time`` and packed ``angles``. Stations whose grid
        fails (e.g. below the grid, or outside a 3D model) are left out
        with a :class:`GridFailedWarning`.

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

    A 3D model holds cell values, as NonLinLoc's model grids do: the value
    at a node is the velocity of the cell that extends from it in +x, +y
    and +depth. Each is converted to Grid2Time's slowness times length
    (``spacing / velocity``) and the times are computed on the model's
    nodes, so a 1D model sampled with
    :meth:`aseis.core.velocity.VelocityModel.to_grid` on the nodes of a 1D
    call's 3D grids gives those grids exactly. ``grid_spacing``,
    ``margin``, ``max_distance``, ``max_depth`` and ``top`` are refused
    with a 3D model, and so is ``mode="2D"``. A station outside the model
    fails with a :class:`GridFailedWarning`.

    ``max_memory`` counts each station running as 20 bytes per travel-time
    grid node plus 3.6 MB for the refined grid around the station in 3D
    with ``"fmm"``, and 8 bytes per node, 12 per node of a 2D grid, plus a
    few MB with ``"plfd"``. Finished grids are not counted; with
    ``directory`` they are not held in memory either.
    """
    three_d = isinstance(velocity_model, xr.Dataset)
    if three_d:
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
    elif not isinstance(velocity_model, VelocityModel):
        raise ValueError(
            "velocity_model is a VelocityModel or a 3D model grid "
            f"(xarray.Dataset), not {type(velocity_model).__name__}"
        )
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
    phases = list(phases)
    if not phases:
        raise ValueError("no phases")
    if three_d:
        models, origin, spacings, projection = _model_inputs(
            velocity_model, phases, projection, mode
        )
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
    outside = [k for k, a, b in zip(rows, x, y, strict=True) if not np.isfinite(a + b)]
    if outside:
        raise ValueError(
            f"stations outside the domain of projection {projection.to_string()!r}: "
            f"{outside}"
        )
    xyz = np.column_stack([x, y, z])[np.isin(list(rows), lab)]
    if not three_d:
        model = cast(VelocityModel, velocity_model)
        models, origin, spacings = _layer_inputs(
            model, x, y, z, phases, spacing, margin, max_distance, max_depth, top, mode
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
    out, failed = {}, []
    for (phase, label, sxyz), r in zip(jobs, res, strict=True):
        if "error" in r:
            failed.append(f"{label} {phase}: {r['error']}")
            continue
        if "root" in r:
            out[label, phase] = read_grid(r["root"] + ".time", phase=phase)
            continue
        attrs = dict(station=label, source=tuple(map(float, sxyz)), phase=phase)
        out[label, phase] = _time_grid(r, mode, origin, spacings, projection, attrs)
    _warn(GridFailedWarning, "travel-time grid(s) failed", failed)
    return out


def _layer_inputs(
    model: VelocityModel,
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
    layers = _layers(model, z_top)
    # all phases in one call: their stations share the threads
    models = [
        _nll.vel2grid(layers, shape, origin, [spacing] * 3, wave=phase)
        for phase in phases
    ]
    return models, origin, [spacing] * 3


# ------------------------------------------------------------- locate


def _grid_list(grids) -> list:
    """The grids of a ``{key: grid}`` mapping or an iterable of grids."""
    if isinstance(grids, xr.DataArray | xr.Dataset):
        raise ValueError(
            "grids is a mapping or a sequence of travel-time grids, not one grid"
        )
    items = list(grids.values() if isinstance(grids, Mapping) else grids)
    for g in items:
        if not isinstance(g, xr.DataArray | xr.Dataset):
            raise ValueError(
                f"a travel-time grid is an xarray DataArray or Dataset, not "
                f"{type(g).__name__}"
            )
        check_grid(g)
    return items


def _time_and_angles(g) -> tuple[xr.DataArray, xr.DataArray | None]:
    """The time grid and the packed angle grid (or None) of a travel-time grid."""
    if isinstance(g, xr.DataArray):
        return g, None
    if "time" not in g.data_vars:
        raise ValueError("a travel-time Dataset needs a 'time' grid")
    return g["time"], g.get("angles")


def _grid_phase(g):
    """The phase of a travel-time grid: of its time grid, else its own."""
    return _time_and_angles(g)[0].attrs.get("phase", g.attrs.get("phase"))


def _grid_inputs(grids) -> dict:
    """The parallel ``grid_*`` lists of the binding."""
    times, angles, labels, phases, modes, origins, spacings, sources = (
        [] for _ in range(8)
    )
    for g in _grid_list(grids):
        t, a = _time_and_angles(g)
        kind = t.attrs["grid_type"]
        phase = _grid_phase(g)
        if kind not in ("TIME", "TIME2D") or not isinstance(phase, str):
            raise ValueError(
                f"locate needs TIME/TIME2D grids with a station, a source and a "
                f"phase; got a {kind} grid with phase {phase!r}"
            )
        if a is not None and a.attrs["grid_type"] != kind.replace("TIME", "ANGLE"):
            raise ValueError(f"the angles of a {kind} grid must be its ANGLE grid")
        values, origin, spacing = nll_arrays(t)
        times.append(values)
        angles.append(None if a is None else nll_arrays(a)[0])
        labels.append(t.attrs["station"])
        phases.append(phase)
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
    grids : mapping or iterable of grids
        Travel-time grids (:mod:`aseis.core.grid`), e.g. the result of
        :func:`travel_time_grids` or grids read with
        :func:`aseis.core.grid.read_grid`: ``TIME``/``TIME2D`` DataArrays
        with ``station``, ``source`` and ``phase`` attrs, or Datasets of
        ``time`` and packed ``angles``; float32 or float64 values of any
        strides (e.g. memory-mapped) are used without copying.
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
        Map projection (:class:`aseis.core.proj.Projection` or its text)
        from the rectangular frame to latitudes and longitudes, normally
        that of the grids; see Notes.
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

    ``projection``: without one (None or ``"NONE"``, the identity) the
    location is in the rectangular frame only: ``latitude``, ``longitude``
    and ``expectation_latlon`` are NaN (NLLoc's ``TRANS NONE`` writes y and
    x there) and azimuths are clockwise from the y axis. Ellipse and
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
        "projection": projection,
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
    if projection is None or projection.kind == "identity":
        # no map projection: NLLoc's TRANS NONE puts y and x there
        for key in ("latitude", "longitude", "expectation_latlon"):
            out[key].fill(np.nan)
    samples = out.pop("scatter")
    out["scatter"] = samples[:, :3]
    out["scatter_ln_pdf"] = samples[:, 3]
    return out


def pdf_grid(result: dict, event: int, search_grid, *, projection=None) -> xr.DataArray:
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
    projection : Projection or str, optional
        The frame of the search grid, stored in the grid's attrs.

    Returns
    -------
    xarray.DataArray
        A ``PROB_DENSITY`` grid (:mod:`aseis.core.grid`): ln pdf at each
        search node (NaN where a pick has no travel time).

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
    return make_grid(
        np.ascontiguousarray(rows[:, 6]).reshape(tuple(shape)),
        origin=origin,
        spacing=spacing,
        grid_type="PROB_DENSITY",
        projection=projection,
    )
