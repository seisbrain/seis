"""
Earthquake location with the Rust rewrite of NonLinLoc: travel-time grids
(Vel2Grid and Grid2Time, with the Podvin-Lecomte method) and the
probabilistic, non-linear location of NLLoc (oct-tree search).

The location is computed in NonLinLoc's rectangular frame, here in metres (x
east, y north, z depth below sea level), m/s and float seconds since
1970-01-01; NonLinLoc's files keep the program's km.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import seis.io as sio
from seis._patch import Patch, Spool
from seis._seis import nonlinloc as _nll
from seis.citations import cite
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import not_negative, positive
from seis.core._keys import is_path
from seis.core._params import (
    Defaults,
    check_given,
    check_settings,
    refuse_unused,
    takes_settings,
)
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
    StationLookup,
    StationsLike,
    at_sea_level,
    receiver_elevation,
    warn_split_positions,
)
from seis.core.times import epoch_seconds
from seis.core.velocity import (
    _checked_layers,
    _is_3d,
    _with_vs,
    check_velocity_grid,
    check_velocity_model,
    grids_of,
    is_layered,
)
from seis.io._source import open_source
from seis.io._table import read_layers
from seis.locate import _delays
from seis.locate._failed import output_results, warn_not_located
from seis.locate._spacing import WIDEST, default_spacing
from seis.locate.nonlinloc import _catalog
from seis.warnings import (
    FitFailedWarning,
    PickSkippedWarning,
    PoorFitWarning,
    SearchEdgeWarning,
)

#: The defaults that are options of `locate()`.
_OPTIONS = ("min_picks", "model_uncertainty", "vp_vs_ratio")

SETTINGS = Defaults(
    {k: v for k, v in _nll.DEFAULTS.items() if k not in _OPTIONS} | _nll.GRID_DEFAULTS
)
"""
NonLinLoc's other parameters and their defaults, for the ``settings`` of
`locate()` and `travel_time_grids()`. Their docstrings say what each one does.
"""

#: The settings of `locate()` and of `travel_time_grids()`.
_LOCATE_SETTINGS = SETTINGS.part(k for k in _nll.DEFAULTS if k not in _OPTIONS)
_GRID_SETTINGS = SETTINGS.part(_nll.GRID_DEFAULTS)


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
    table = at_sea_level(StationLookup(stations).channels)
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


#: Velocity variable of each phase of a 3D model.
_MODEL_VARIABLE = {"P": "vp", "S": "vs"}


def _grids(r: dict, mode, origin, spacing, projection, attrs) -> list[Patch]:
    """The ``TIME``/``TIME2D`` grid of one result, and its angles if any."""
    kw = dict(origin=origin, grid_spacing=spacing, projection=projection, **attrs)
    two = ""
    times, angles = r["times"], r.get("angles")
    if mode == "2D":
        # a 2D grid keeps its header x axis (one node) in x0 and dx
        two = "2D"
        kw.update(origin=origin[1:], grid_spacing=spacing[1:])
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
    (`seis.core.velocity.check_velocity_grid()`), in its own frame (which
    ``projection``, if given, must be), and with cubic cells to rounding of the
    node coordinates, whose common spacing is returned for all three axes.
    """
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


def _model_inputs(model, phases: list[str], projection):
    """``(models, origin, spacing, projection)`` of a 3D velocity model."""
    model, origin, spacing, _, frame = _velocity_model(model, projection)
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


@cite("podvin1991")
@takes_settings(_GRID_SETTINGS)
def travel_time_grids(
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike,
    *,
    phases: Sequence[str] = ("P", "S"),
    grid_spacing: float | None = None,
    distance_max: float | None = None,
    depth_max: float = 40000.0,
    depth_min: float | None = None,
    margin: float = 30000.0,
    angles: bool = False,
    labels: Sequence[str] | None = None,
    directory: str | os.PathLike | None = None,
    settings: Mapping | None = None,
) -> Spool:
    """
    Compute the travel-time grids of each station for P and S.

    `locate()` and `seis.locate.growclust.relocate()` take them as ``grids``.

    Parameters
    ----------
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` (degrees), ``elevation`` (m) and maybe
        ``location``. Each of these codes has a grid, at its first channel.
    velocity_model : pandas.DataFrame, seis.Spool, str or PathLike
        A layered model (`seis.core.velocity.layered_model()`), a 3D model
        (`seis.core.velocity.velocity_grid()`) or a file of one.
    phases : sequence of str, default ("P", "S")
        ``"P"``, ``"S"`` or both, the first arrivals.
    grid_spacing : float, optional
        Spacing (m) of the distances and depths. Without it, a fiftieth of the
        network's width (the longer side of the box around the stations), at
        most 500 and at least 20, as finer grids of this ``margin`` and
        ``depth_max`` would be too large; 500 with the ``grid_mode`` 3D and for
        stations at one place.
    distance_max : float, optional
        Largest distance (m) from a station. Without it, the grids reach
        ``margin`` beyond the stations on every side.
    depth_max : float, default 40000.0
        Largest depth (m below sea level).
    depth_min : float, optional
        Smallest depth (m below sea level, negative above). The grids always
        begin above the highest station.
    margin : float, default 30000.0
        How far the grids reach beyond the stations (m).
    angles : bool, default False
        Add a grid of take-off angles after each grid of times; `locate()`
        reports them.
    labels : sequence of str, optional
        Only the grids of these stations, ``"NET_STA_LOC"`` as in the result:
        the same as in a call for all.
    directory : str or PathLike, optional
        Write the grids there as NonLinLoc's files,
        ``seis.<phase>.<station>.time``, and map them from the disk.
    settings : dict, optional
        NonLinLoc's other parameters, only those you change:

        - ``projection``, default None: Map projection of the search, such as
          ``"LAMBERT WGS-84 35.0 -117.0 34.0 36.0 0.0"``. Without it, that of the
          grids or 3D model, or a transverse Mercator map about the middle of the
          stations: within 300 km of there its distances are good to 0.15 %, but
          1000 km east or west of it they are 1.4 % too long.
        - ``grid_mode``, default "2D": ``"3D"`` computes the grids of a layered
          model by x, y and depth, as those of a 3D model, instead of by distance
          and depth.
        - ``max_memory``, default 2 GiB: Memory (bytes) for working on stations at
          the same time; at least one is always worked on, and the finished grids
          come on top.

    Returns
    -------
    seis.Spool
        A grid of travel times (s) by distance and depth for each phase and
        station: ``grids.select(station="XX_S01_--", phase="P")[0]``. A
        3D model gives grids by x, y and depth, on the model's own nodes and
        without the spacing, distances and depths above. A station outside the
        model has no grid; a warning names it.

    Examples
    --------
    ```python
    import seis.locate.nonlinloc as nll
    from seis import examples

    ex = examples.load()
    grids = nll.travel_time_grids(ex.inventory, ex.model, depth_max=30000.0)
    ```

    More in the [NonLinLoc guide](../user-guide/nonlinloc.qmd#grids).
    """
    given = locals()
    settings = check_settings(settings, _GRID_SETTINGS)
    _nll.check_params(grid_mode=settings.get("grid_mode"))
    velocity_model = sio.as_velocity_model(velocity_model, program="NonLinLoc")
    if is_layered(velocity_model):
        velocity_model = _checked_layers(velocity_model)
    if _is_3d(velocity_model):
        beside = "a 3D model, which has its own nodes"
        settings = check_settings(settings, _GRID_SETTINGS, ("grid_mode",), beside)
        names = ("grid_spacing", "margin", "distance_max", "depth_max", "depth_min")
        refuse_unused(travel_time_grids, given, names, beside)
    elif settings.get("grid_mode") == "3D":
        beside = "grid_mode 3D: give margin"
        refuse_unused(travel_time_grids, given, ("distance_max",), beside)
    elif distance_max is not None:
        refuse_unused(travel_time_grids, given, ("margin",), "distance_max")
    return _travel_time_grids(
        stations,
        velocity_model,
        phases=phases,
        grid_spacing=_optional_spacing(grid_spacing),
        distance_max=distance_max,
        depth_max=float(depth_max),
        depth_min=depth_min,
        margin=not_negative("margin", margin),
        angles=angles,
        labels=labels,
        directory=directory,
        **settings,
    )


def _travel_time_grids(
    stations,
    velocity_model,
    *,
    phases,
    grid_spacing,
    distance_max,
    depth_max,
    depth_min,
    margin,
    angles,
    labels,
    directory,
    projection=None,
    max_memory=None,
    grid_mode=None,
    warn=True,
):
    """`travel_time_grids()` of a model that is read (``warn``: warn about labels
    with channels at several positions)."""
    three_d = _is_3d(velocity_model)
    if not three_d:
        velocity_model = check_velocity_model(velocity_model)
    mode = "3D" if three_d else grid_mode or _nll.GRID_DEFAULTS["grid_mode"]
    phases = list(phases)
    if not phases:
        raise ValueError("phases: must have at least one, got none")
    if three_d:
        models, origin, spacings, projection = _model_inputs(
            velocity_model, phases, projection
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
    if not three_d:
        if grid_spacing is None:
            grid_spacing = default_spacing(x, y) if mode == "2D" else WIDEST
        models, origin, spacings = _layer_inputs(
            velocity_model,
            x,
            y,
            z,
            phases,
            grid_spacing,
            margin,
            distance_max,
            depth_max,
            depth_min,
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
        FitFailedWarning,
        "failed",
        failed,
        noun="travel-time grid(s)",
        count=len(failed),
    )
    return Spool(out)


def _optional_spacing(grid_spacing: float | None) -> float | None:
    """The ``grid_spacing``, checked, or None for the default."""
    return None if grid_spacing is None else positive("grid_spacing", grid_spacing)


def _layer_inputs(
    model,
    x,
    y,
    z,
    phases,
    spacing,
    margin,
    distance_max,
    depth_max,
    depth_min,
    mode,
):
    """``(models, origin, spacing)`` of the grids of a 1D model around the stations."""
    z_top = math.floor(z.min() / spacing) * spacing - spacing
    if depth_min is not None:
        z_top = min(z_top, math.floor(float(depth_min) / spacing) * spacing)
    nz = math.ceil((depth_max - z_top) / spacing) + 1
    if mode == "2D":
        if distance_max is None:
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
            reach = positive("distance_max", distance_max)
            # nodes up to the first at or beyond distance_max (rounded so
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
    of = [(times.attrs["station"], times.attrs["phase"]) for times, _ in pairs]
    if not of:
        raise ValueError("grids: there are no travel-time grids")
    if twice := next((key for key, n in Counter(of).items() if n > 1), None):
        raise ValueError("grids: there are two of station {} for {}".format(*twice))
    return pairs


def _check_sources(pairs, receivers: pd.DataFrame, projection, labels) -> None:
    """``ValueError`` for a grid of one of ``labels`` that is not (within a metre)
    of a place that the station has in ``receivers``, those with picks."""
    x, y = projection.to_xy(
        receivers["latitude"].to_numpy(dtype=np.float64),
        receivers["longitude"].to_numpy(dtype=np.float64),
    )
    places = np.column_stack([x, y, -receiver_elevation(receivers)])
    rows: dict[str, list] = {}
    for row, code in enumerate(
        zip(
            receivers["network"],
            receivers["station"],
            receivers["location"],
            strict=True,
        )
    ):
        rows.setdefault(station_label(*code), []).append(row)
    for times, _ in pairs:
        label = times.attrs["station"]
        if label not in labels:
            continue
        off = np.linalg.norm(places[rows[label]] - times.attrs["source"], axis=1).min()
        if off > 1.0:
            raise ValueError(
                f"grids: those of station {label} are of a place {off:.0f} m from "
                "that of its picks: compute them again, for this place of the station"
            )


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


def _search_inputs(search_grid) -> dict:
    """The ``search_*`` arguments of the binding of a ``(shape, origin,
    spacing)`` search grid."""
    shape, origin, spacing = search_grid
    return {
        "search_shape": [int(v) for v in shape],
        "search_origin": [float(v) for v in origin],
        "search_spacing": [float(v) for v in spacing],
    }


def _box(lo, hi, spacing: float) -> tuple[list[int], list[float], list[float]]:
    """The search grid from ``lo`` to ``hi`` (x, y and depth), with nodes at both
    and at most ``spacing`` apart."""
    width = np.subtract(hi, lo)
    cells = np.maximum(np.ceil(width / spacing - 1e-9), 1.0)
    shape = [int(n) + 1 for n in cells]
    return shape, [float(v) for v in lo], (width / cells).tolist()


def _shared_volume(boxes) -> tuple[list[float], list[float]]:
    """The first and last x, y and depth that all ``boxes`` (``(origin, spacing,
    shape)`` of a model or of travel-time grids) reach; 2D grids have no x and y."""
    lo, hi = [], []
    for origin, spacing, shape in boxes:
        free = [math.inf] * (3 - len(origin))
        end = [o + (n - 1) * s for o, s, n in zip(origin, spacing, shape, strict=True)]
        if free:  # (distance and depth)
            origin, end, free = origin[-1:], end[-1:], [math.inf] * 2
        lo.append([-v for v in free] + list(origin))
        hi.append(free + end)
    return np.max(lo, axis=0).tolist(), np.min(hi, axis=0).tolist()


def _in_volume(volume, depth_max):
    """The first and last x, y and depth of the search in a 3D ``volume``
    (`_shared_volume()`): all of it, or to ``depth_max``, which it must hold."""
    lo, hi = volume
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise ValueError(
            "grids: the 3D grids share no volume; leave out those of other areas"
        )
    if depth_max is None:
        return lo, hi
    if not lo[2] < depth_max <= hi[2]:
        raise ValueError(
            f"depth_max: {depth_max} is outside the 3D velocity model or grids "
            f"(depth {lo[2]} to {hi[2]} m)"
        )
    return lo, [*hi[:2], depth_max]


def _check_inside(search_grid, volume) -> None:
    """``ValueError`` for a ``search_grid`` that leaves the 3D model (``volume``)."""
    for a, name in enumerate(("x", "y", "depth")):
        n, first, step = (float(v[a]) for v in search_grid)
        last = first + (n - 1) * step
        if first < volume[0][a] or last > volume[1][a]:
            raise ValueError(
                f"search_grid: {name} {first} to {last} m is outside the 3D velocity "
                f"model ({volume[0][a]} to {volume[1][a]} m)"
            )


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
                "grids: they have no map projection (TRANSFORM NONE); give it in "
                'settings={"projection": ...}'
            )
        return projection
    if projection is not None and projection.to_string() != text:
        raise ValueError(
            f"projection {projection.to_string()!r} is not that of the grids ({text!r})"
        )
    return Projection.from_string(text)


def _known_phases(grids, phase_ids) -> set[str]:
    """Phase codes NLLoc resolves: those of the grids and phase ids."""
    ids = SETTINGS["phase_ids"] if phase_ids is None else phase_ids
    known = {g.attrs["phase"] for g, _ in grids}
    return known | {c for p, codes in ids for c in (p, *codes)}


@cite("tarantola1982", "podvin1991")
@takes_settings(_LOCATE_SETTINGS)
def locate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike | None = None,
    *,
    grids: Spool | Sequence[Patch] | None = None,
    vp_vs_ratio: float | None = None,
    delays: Sequence[tuple[str, str, float]] | pd.DataFrame | None = None,
    grid_spacing: float | None = None,
    margin: float = 30000.0,
    depth_max: float | None = None,
    pick_uncertainty: float = 0.05,
    model_uncertainty: Sequence[float] = (0.02, 0.05, 2.0),
    min_picks: int = 4,
    settings: Mapping | None = None,
):
    """
    Locate the events of a catalog with their probability in space.

    NonLinLoc (Lomax et al., 2000) looks through the volume around the
    stations with an oct-tree and gives each event its most probable place and
    the uncertainties of all others.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Events with picks: anything `seis.core.to_tables()` reads. Of each event the
        first P and the first S pick at a station count.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` (degrees), ``elevation`` (m) and maybe
        ``location`` and ``channel``.
    velocity_model : pandas.DataFrame, seis.Spool, str or PathLike, optional
        A layered model (`seis.core.velocity.layered_model()`), a 3D model
        (`seis.core.velocity.velocity_grid()`) or a file of one. Not with
        ``grids``.
    grids : seis.Spool, optional
        Travel-time grids of the stations, such as those of
        `travel_time_grids()`, in place of a model.
    vp_vs_ratio : float, optional
        S travel times are this ratio times those of P, also where the model
        has S velocities. Without it, S has travel times of its own. With S
        ``grids`` too, it counts for the S picks of stations with a P pick; give
        the P grids alone for one rule.
    delays : pandas.DataFrame or sequence of (str, str, float), optional
        How much later than in the model the picks of a station come (s): a
        table with ``network``, ``station``, ``p_delay`` and ``s_delay``, such
        as that of `seis.locate.invert_velocity_model()`, or a list of
        ``(station, phase, delay)`` with the phase P or S.
    grid_spacing : float, optional
        Spacing (m) of the travel-time grids of a layered model. Without it, a
        fiftieth of the network's width, from 20 to 500, as in
        `travel_time_grids()`.
    margin : float, default 30000.0
        How far the search reaches beyond the stations on every side (m).
        A 3D model, or 3D ``grids``, are searched whole.
    depth_max : float, optional
        Bottom of the search (m below sea level). Without it 40000, or that of
        the ``grids`` or the 3D model.
    pick_uncertainty : float, default 0.05
        For picks without one (or of 0), P and S: their standard deviation (s).
    model_uncertainty : sequence of float, default (0.02, 0.05, 2.0)
        Error of the travel times, beside that of the picks: the fraction of a
        travel time, and the least and the largest error (s). The method
        ``"GAU_ANALYTIC"`` has ``sigma_time`` of ``settings`` instead.
    min_picks : int, default 4
        Fewest picks that locate an event.
    settings : dict, optional
        NonLinLoc's other parameters by its own names, only those you change, such
        as ``{"method": "GAU_ANALYTIC"}``:

        - ``method``, default "EDT_OT_WT": ``"EDT"``, ``"EDT_OT_WT"``,
          ``"EDT_OT_WT_ML"`` or ``"GAU_ANALYTIC"``. The EDT methods hardly notice a
          few wrong picks; ``"GAU_ANALYTIC"`` does: with one pick of 28 wrong by 2
          s, its 68 % ellipse held 13 % of 60 epicentres.
        - ``sigma_time``, default 0.2: With ``"GAU_ANALYTIC"``: one error (s) for
          all travel times, in place of ``model_uncertainty``.
        - ``corr_len``, default 0: Stations closer together than about this distance
          (m) count less, as their errors are alike. 0: every station counts by
          itself.
        - ``init_num_cells``, default (10, 10, 5): Cells of the search volume in x,
          y and depth with which the search begins.
        - ``min_node_size``, default 10: Cells with a side shorter than this (m) are
          not divided further.
        - ``max_num_nodes``, default 20000: The search ends after this many cells.
        - ``stop_on_min_node_size``, default True: The search ends as soon as the
          most probable cell has reached ``min_node_size``. ``False``: it goes on
          with the others, to ``max_num_nodes``.
        - ``num_scatter``, default 1000: Samples of the probability, from which the
          uncertainties come. With fewer than 4 they come from the cells of the
          search, and there is no ``time_uncertainty``.
        - ``max_num_phases``, default 2000: Most picks of an event that are used.
        - ``min_num_s_phases``, default 0: Fewest S picks that locate an event.
        - ``max_dist_sta_grid``, default inf: Stations farther than this (m) from
          the middle of the search volume do not count.
        - ``min_dist_sta_grid``, default 0: Stations nearer than this (m) to the
          middle of the search volume do not count.
        - ``seed``, default 0: Seed of the samples.
        - ``phase_ids``, default (('P', ('P', 'p', 'Pn', 'Pg')), ('S', ('S', 's',
          'Sn', 'Sg'))): The phase codes that count as P and as S.
        - ``search_grid``, default None: ``(shape, origin, spacing)`` of the search
          volume, x, y and depth in the projection (origin and spacing in m), in
          place of ``margin``, ``depth_max`` and ``search_spacing``.
        - ``search_spacing``, default 1000: The top of the search is one to two of
          these (m) above the highest station.
        - ``projection``, default None: Map projection of the search, such as
          ``"LAMBERT WGS-84 35.0 -117.0 34.0 36.0 0.0"``. Without it, that of the
          grids or 3D model, or a transverse Mercator map about the middle of the
          stations: within 300 km of there its distances are good to 0.15 %, but
          1000 km east or west of it they are 1.4 % too long.

    Returns
    -------
    Catalog, Event or EventTables
        The catalog, of the kind given. Each located event has a new preferred
        origin (depth in m below sea level) at its most probable place, with
        its uncertainties and confidence ellipsoid, and arrivals with the
        residual and weight of each pick. Its ``time_uncertainty`` (s, one
        standard deviation) holds the spread of the origin time over the
        possible places and the errors of the picks and travel times. The
        others keep their origins; a warning names them and a comment of the
        event says why.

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
    return _locate_catalog(False, **locals())


@cite("tarantola1982", "podvin1991")
@takes_settings(_LOCATE_SETTINGS)
def location_samples(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike | None = None,
    *,
    grids: Spool | Sequence[Patch] | None = None,
    vp_vs_ratio: float | None = None,
    delays: Sequence[tuple[str, str, float]] | pd.DataFrame | None = None,
    grid_spacing: float | None = None,
    margin: float = 30000.0,
    depth_max: float | None = None,
    pick_uncertainty: float = 0.05,
    model_uncertainty: Sequence[float] = (0.02, 0.05, 2.0),
    min_picks: int = 4,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    Locate events and return samples of the probability of their places.

    It locates the events as `locate()` does, whose parameters these are, and
    whose uncertainties are those of the samples: give it the few events that
    you want to draw.

    Parameters
    ----------
    catalog
        The events, as `locate()` takes them; so are the others.
    stations : path, Inventory or pandas.DataFrame
        The stations.
    velocity_model : pandas.DataFrame, seis.Spool or file, optional
        The velocity model; not with ``grids``.
    grids : seis.Spool, optional
        Travel-time grids in place of a model.
    vp_vs_ratio, depth_max : float, optional
        Vp/Vs of the S times, and the bottom of the search (m).
    delays : pandas.DataFrame or sequence of (str, str, float), optional
        Delays of the stations (s).
    grid_spacing, margin, pick_uncertainty : float
        Spacing of the grids and reach of the search beyond the stations (m),
        and the error of picks that have none (s).
    model_uncertainty : sequence of float
        Error of the travel times.
    min_picks : int
        Fewest picks that locate an event.
    settings : dict, optional
        NonLinLoc's other parameters by its own names, only those you change:

        - ``method``, default "EDT_OT_WT": ``"EDT"``, ``"EDT_OT_WT"``,
          ``"EDT_OT_WT_ML"`` or ``"GAU_ANALYTIC"``. The EDT methods hardly notice a
          few wrong picks; ``"GAU_ANALYTIC"`` does: with one pick of 28 wrong by 2
          s, its 68 % ellipse held 13 % of 60 epicentres.
        - ``sigma_time``, default 0.2: With ``"GAU_ANALYTIC"``: one error (s) for
          all travel times, in place of ``model_uncertainty``.
        - ``corr_len``, default 0: Stations closer together than about this distance
          (m) count less, as their errors are alike. 0: every station counts by
          itself.
        - ``init_num_cells``, default (10, 10, 5): Cells of the search volume in x,
          y and depth with which the search begins.
        - ``min_node_size``, default 10: Cells with a side shorter than this (m) are
          not divided further.
        - ``max_num_nodes``, default 20000: The search ends after this many cells.
        - ``stop_on_min_node_size``, default True: The search ends as soon as the
          most probable cell has reached ``min_node_size``. ``False``: it goes on
          with the others, to ``max_num_nodes``.
        - ``num_scatter``, default 1000: Samples of the probability, from which the
          uncertainties come. With fewer than 4 they come from the cells of the
          search, and there is no ``time_uncertainty``.
        - ``max_num_phases``, default 2000: Most picks of an event that are used.
        - ``min_num_s_phases``, default 0: Fewest S picks that locate an event.
        - ``max_dist_sta_grid``, default inf: Stations farther than this (m) from
          the middle of the search volume do not count.
        - ``min_dist_sta_grid``, default 0: Stations nearer than this (m) to the
          middle of the search volume do not count.
        - ``seed``, default 0: Seed of the samples.
        - ``phase_ids``, default (('P', ('P', 'p', 'Pn', 'Pg')), ('S', ('S', 's',
          'Sn', 'Sg'))): The phase codes that count as P and as S.
        - ``search_grid``, default None: ``(shape, origin, spacing)`` of the search
          volume, x, y and depth in the projection (origin and spacing in m), in
          place of ``margin``, ``depth_max`` and ``search_spacing``.
        - ``search_spacing``, default 1000: The top of the search is one to two of
          these (m) above the highest station.
        - ``projection``, default None: Map projection of the search, such as
          ``"LAMBERT WGS-84 35.0 -117.0 34.0 36.0 0.0"``. Without it, that of the
          grids or 3D model, or a transverse Mercator map about the middle of the
          stations: within 300 km of there its distances are good to 0.15 %, but
          1000 km east or west of it they are 1.4 % too long.

    Returns
    -------
    pandas.DataFrame
        A row for each sample of each located event: ``event_id``,
        ``latitude``, ``longitude`` (degrees) and ``depth`` (m below sea
        level). The more probable a place, the more samples it has, some
        ``num_scatter`` of ``settings`` for an event. An event that is not
        located has none, and a warning names it.

    Examples
    --------
    ```python
    import seis.locate.nonlinloc as nll
    from seis import examples

    ex = examples.load()
    one = ex.catalog.select(ex.catalog.events.event_id[:1])
    samples = nll.location_samples(one, ex.inventory, ex.model)
    print(f"{samples.depth.mean():.0f} m, give or take {samples.depth.std():.0f} m")
    ```

    More in the [NonLinLoc guide](../user-guide/nonlinloc.qmd#samples).
    """
    if (settings or {}).get("num_scatter") == 0:
        raise ValueError("settings: num_scatter must be above 0 to give samples")
    _, _, r = _locate(False, keep_scatter=True, **locals())
    if r is None:
        event, xyz = np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        lat = lon = np.zeros(0)
        ids = np.zeros(0, dtype=object)
    else:
        keep = r.located[r.res["scatter_event"]]
        event, xyz = r.res["scatter_event"][keep], r.res["scatter"][keep]
        lat, lon = r.projection.to_latlon(xyz[:, 0], xyz[:, 1])
        ids = r.event_ids
    return pd.DataFrame(
        {
            "event_id": pd.array(ids[event], dtype="str"),
            "latitude": lat,
            "longitude": lon,
            "depth": xyz[:, 2],
        }
    )


@dataclass
class _Located:
    """
    What a call located: the binding's results ``res`` of the events
    ``event_ids`` from ``picks``
    (`seis.locate.nonlinloc._catalog.collect()`) in ``projection``, which of
    them are ``located``, and which of these have a depth that cannot be told
    from the top of the search (``at_top``).
    """

    event_ids: np.ndarray
    picks: pd.DataFrame
    res: dict
    projection: Projection
    located: np.ndarray
    at_top: np.ndarray


def _locate_catalog(legacy: bool, catalog, stations: StationsLike, *args, **options):
    """`locate()`, or with ``legacy`` that of `seis.locate.nonlinloc.legacy`."""
    tables, failed, r = _locate(legacy, catalog, stations, *args, **options)
    rows = {} if r is None else _catalog.result_rows(**vars(r))
    return output_results(catalog, tables, rows, _catalog.PROGRAM, "NonLinLoc", failed)


def _model(velocity_model, vp_vs_ratio) -> pd.DataFrame | Spool:
    """The velocity model of `locate()`, checked. With ``vp_vs_ratio`` S needs no
    velocities; a layered model without them gets them by it."""
    model, given = velocity_model, {}
    if vp_vs_ratio is not None and is_path(model):
        kind = sio.detect_format(model, "velocity_model")
        if kind in ("csv", "parquet"):
            model = read_layers(open_source(model), kind)
        elif kind == "hypoinverse.crh":  # (P velocities alone)
            given = {"vp_vs_ratio": vp_vs_ratio}
    model = sio.as_velocity_model(model, program="NonLinLoc", **given)
    if is_layered(model) and "vs" not in model:
        model = _with_vs(model, vp_vs_ratio)
    return _checked_layers(model) if is_layered(model) else check_velocity_model(model)


def _locate(
    legacy: bool,
    catalog,
    stations: StationsLike,
    velocity_model,
    *,
    grids,
    vp_vs_ratio,
    delays,
    grid_spacing,
    margin,
    depth_max,
    pick_uncertainty,
    model_uncertainty,
    min_picks,
    settings: Mapping | None,
    keep_scatter: bool = False,
) -> tuple[T.EventTables, dict[str, str], _Located | None]:
    """
    The event tables of the ``catalog``, why each event that `locate()` does not
    locate isn't (id: reason), with its warnings, and what it finds, None
    without a usable pick; ``legacy``: with the errors of NLLoc.
    """
    # parameters first, so errors come before any work on the catalog
    given = locals()
    names = (
        "margin",
        "pick_uncertainty",
        "model_uncertainty",
        "min_picks",
    )
    check_given({name: given[name] for name in names})
    if (velocity_model is None) == (grids is None):
        raise ValueError("velocity_model: give one, or grids, and not both")
    settings = check_settings(settings, _LOCATE_SETTINGS)

    def refuse(options, beside, names=()):
        """What has no effect beside something else is an error; the settings."""
        refuse_unused(locate, given, options, beside)
        return check_settings(settings, _LOCATE_SETTINGS, names, beside)

    if settings.get("method") == "GAU_ANALYTIC":
        beside = "the method GAU_ANALYTIC: give sigma_time in settings"
        refuse(["model_uncertainty"], beside)
    else:
        beside = "the EDT methods: give model_uncertainty"
        settings = refuse([], beside, ["sigma_time"])
    if grids is not None:
        refuse(["grid_spacing"], "grids")
    if "search_grid" in settings:
        beside = "search_grid, which takes its place"
        settings = refuse(["margin", "depth_max"], beside, ["search_spacing"])
    search_grid = settings.pop("search_grid", None)
    projection = as_projection(settings.pop("projection", None))
    spacing = settings.pop("search_spacing", SETTINGS["search_spacing"])
    spacing = positive("search_spacing", spacing)
    params = {
        "min_picks": min_picks,
        "vp_vs_ratio": vp_vs_ratio,
        "model_uncertainty": model_uncertainty,
        **settings,
    }
    station_delays = _delays.check_delays(() if delays is None else delays, vp_vs_ratio)
    pick_uncertainty = positive("pick_uncertainty", pick_uncertainty)
    grid_spacing = _optional_spacing(grid_spacing)
    margin = not_negative("margin", margin)
    if depth_max is not None:
        depth_max = float(depth_max)
        if not math.isfinite(depth_max):
            raise ValueError(f"depth_max: must be finite, got {depth_max!r}")
    volume = None
    if grids is None:
        model = _model(velocity_model, vp_vs_ratio)
        three_d = _is_3d(model)
        if three_d:
            model, *bounds, projection = _velocity_model(model, projection)
            volume = _shared_volume([bounds])
    else:
        grids = _grid_pairs(grids)
        three_d = any(g.ndim == 3 for g, _ in grids)
        volume = _shared_volume(geometry(g) for g, _ in grids)
    projection = _projection(grids, projection)
    if three_d:
        names = ["margin"] if grids is not None else ["margin", "grid_spacing"]
        refuse(names, "a 3D model or 3D grids, which are searched whole")
        if search_grid is None:
            search_grid = _box(*_in_volume(volume, depth_max), spacing)
        elif grids is None:
            _check_inside(search_grid, volume)
    _nll.check_params(
        **({} if search_grid is None else _search_inputs(search_grid)),
        **params,
    )
    tables = T.given_tables(catalog)
    picks, receivers = _catalog.collect(tables, stations, pick_uncertainty)
    label_delays = _catalog.label_delays(station_delays, receivers)
    # A channel without coordinates neither sizes nor centres the grids.
    located = np.isfinite(receivers[["latitude", "longitude"]]).all(axis=1)
    receivers = receivers[located]
    order = np.unique(picks["event"].to_numpy(dtype=np.int64))
    ids = tables.events["event_id"].to_numpy(dtype=object)
    skipped = ids[np.setdiff1d(np.arange(len(ids)), order)].tolist()
    _warn.skip_events("without usable picks", skipped)
    failed = dict.fromkeys(skipped, _WHY["no_picks"])
    if not len(order):
        return tables, failed, None

    # The projection, search grid and depths come from the stations and
    # the parameters only, so an event's location does not depend on the
    # other events of the call (convention 12).
    _, every = _station_rows(receivers, warn=False)
    lat, lon, az = every.T
    if projection is None:
        projection = _centre_projection(lat, lon)
    lab = list(dict.fromkeys(picks["label"]))
    ax, ay = projection.to_xy(lat, lon)
    whole = search_grid
    if search_grid is None:
        bottom = 40000.0 if volume is None else volume[1][2]
        if depth_max is not None:
            bottom = depth_max
        z_top = math.floor(az.min() / spacing) * spacing - spacing
        if volume is not None:
            # inside the grids: NLLoc rejects grids the search grid leaves
            z_top = max(z_top, volume[0][2])
        search_grid = _box(
            [ax.min() - margin, ay.min() - margin, z_top],
            [ax.max() + margin, ay.max() + margin, bottom],
            spacing,
        )
    shape, origin, sp = search_grid
    if grids is None:
        if grid_spacing is None:
            # (the original's grids have the spacing that they are given)
            grid_spacing = WIDEST if legacy else default_spacing(ax, ay)
        # S times from the P grids with vp_vs_ratio, as NLLoc's GTFILES P
        phases = ["P"] if vp_vs_ratio is not None else ["P", "S"]
        if _is_3d(model):
            # picks of a phase that the model has no velocities of have no grid
            phases = [p for p in phases if _MODEL_VARIABLE[p] in grids_of(model)]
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
        top = math.floor(az.min() / grid_spacing) * grid_spacing - grid_spacing
        computed = _travel_time_grids(
            receivers,
            model,
            projection=projection,
            phases=phases,
            grid_spacing=grid_spacing,
            distance_max=1.05 * reach + 2 * grid_spacing,
            depth_max=origin[2] + (shape[2] - 1) * sp[2] + grid_spacing,
            depth_min=min(origin[2], top),
            margin=margin,
            angles=True,
            labels=lab,
            directory=None,
            warn=False,
        )
        # (none where every station is outside a 3D model)
        grids = _grid_pairs(computed) if len(computed) else []
    else:
        # (the receivers with picks come first)
        used = receivers.iloc[: picks["receiver"].nunique()]
        _check_sources(grids, used, projection, set(lab))

    known = _known_phases(grids, settings.get("phase_ids"))
    # the pick's own phase code (Pn, Pg...) selects grids and phase ids,
    # unless only its P/S is known
    hint = picks["phase_hint"].astype(str).str.strip().to_numpy(dtype=object)
    phase = np.where(
        np.isin(hint, list(known)), hint, picks["phase"].to_numpy(dtype=object)
    )
    # NLLoc finds a delay by the pick's code: that of P is given for every code of P
    codes = dict.fromkeys(zip(picks["label"], phase, picks["phase"], strict=True))
    found = {(label, code): label_delays.get((label, of)) for label, code, of in codes}
    event = picks["event"].to_numpy(dtype=np.int64)
    offsets = np.append(np.searchsorted(event, order), len(picks))
    out = _nll.locate(
        picks["label"].tolist(),
        phase.tolist(),
        epoch_seconds(picks["time"].to_numpy()),
        picks["error"].to_numpy(dtype=np.float64),
        offsets.astype(np.int64),
        **_grid_inputs(grids),
        **_search_inputs(search_grid),
        random_stream=T.stream_ids(tables)[order],
        projection=projection,
        delays=[(*to, value) for to, value in found.items() if value is not None],
        keep_scatter=keep_scatter,
        legacy=legacy,
        **params,
    )
    reasons = [_nll.DROP_REASONS[int(r)] for r in out["dropped_reason"]]
    if len(reasons) == len(picks) and "grid_too_small" in reasons:
        raise ValueError(
            "grids: none reaches all of the search volume, which is x {} to {} m, "
            "y {} to {} m and depth {} to {} m: give larger ones, or a smaller "
            "{}".format(
                *(
                    round(o + k * d)
                    for n, o, d in zip(*search_grid, strict=True)
                    for k in (0, n - 1)
                ),
                "margin or depth_max" if whole is None else "search_grid",
            )
        )
    left = picks["resource_id"].to_numpy(dtype=object)[out["dropped_pick"]]
    _warn.warn_events(
        PickSkippedWarning,
        "not used",
        [f"{i} ({r})" for i, r in zip(left, reasons, strict=True)],
        noun="pick(s)",
        count=len(left),
    )
    sides = _side_labels(projection, search_grid)
    why = _failed(out, search_grid, sides, settings.get("max_dist_sta_grid", math.inf))
    located = np.ones(len(order), dtype=bool)
    located[list(why)] = False
    why = {ids[order[k]]: reason for k, reason in why.items()}
    warn_not_located(why)
    _warn_edges(ids[order], out, search_grid, sides)
    _warn_misfit(ids[order], out, picks["error"].to_numpy(dtype=np.float64))
    # a depth that is within its own uncertainty, or a smallest cell, of the top
    distance, _ = _to_sides(out["hypocenter"], search_grid)
    deviation = np.sqrt(np.maximum(out["covariance"][:, 2, 2], 0.0))
    cell = settings.get("min_node_size", SETTINGS["min_node_size"])
    at_top = distance[:, 2, 0] <= np.maximum(deviation, cell)
    found = _Located(ids[order], picks, out, projection, located, at_top)
    return tables, failed | why, found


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


#: Why an event was not located, by the binding's names (``REASONS``).
_WHY = {
    "no_picks": "no usable picks",
    "no_grid": "its stations have no travel-time grids",
    "too_few_phases": "fewer than min_picks picks",
    "too_few_s_phases": "fewer than min_num_s_phases S picks",
    "no_travel_times": "no place has a travel time to each of its stations",
    "singular_covariance": "the errors of its picks are the same (corr_len)",
    "grid_too_small": "its travel-time grids do not reach all of the search volume",
    "origin_time": "its origin time is out of range",
    "invalid_pick": "a pick has a time or an error that is not finite",
}


def _failed(out: dict, search_grid, sides, limit: float) -> dict[int, str]:
    """
    Why each event of ``out`` that was not located wasn't (row: reason). An
    event is rejected where its best point is at a side of the search volume.
    ``limit`` is the ``max_dist_sta_grid``.
    """
    distance, spacing = _to_sides(out["hypocenter"], search_grid)
    nodes = distance / spacing
    nodes[:, 2, 0] = np.inf  # the top rejects no event
    failed = {}
    for k in np.flatnonzero(out["status"] != 0).tolist():
        if _nll.STATUS[int(out["status"][k])] == "rejected":
            # the sides within a node, else the nearest (a large last cell)
            near = nodes[k] <= max(1.0, nodes[k].min())
            failed[k] = (
                f"its best point is at a side of the search volume "
                f"({_side_names(near, sides)}): enlarge the volume at that side"
            )
        else:
            reason = _nll.REASONS[int(out["reason"][k])]
            failed[k] = _WHY[reason]
            if reason == "too_few_phases" and limit < math.inf:
                failed[k] += f" within max_dist_sta_grid={limit:g} m"
    return failed


def _warn_edges(ids: np.ndarray, out: dict, search_grid, sides) -> None:
    """
    `SearchEdgeWarning` for the located events within half a node spacing of a
    side or the bottom of the search volume, or with their expectation within
    one standard deviation of it.
    """
    located = np.asarray(out["status"]) == 0
    distance, spacing = _to_sides(out["hypocenter"], search_grid)
    near = distance <= spacing / 2
    distance, _ = _to_sides(out["expectation"], search_grid)
    variance = np.diagonal(out["covariance"], axis1=1, axis2=2)
    near |= distance < np.sqrt(np.maximum(variance, 0.0))[:, :, None]
    near &= located[:, None, None]
    near[:, 2, 0] = False  # the top gives the origin a comment
    _warn.warn_events(
        SearchEdgeWarning,
        "at a side of the search volume, or within one standard deviation of it, so "
        "that their uncertainties are too small: enlarge the volume at that side",
        [
            f"{ids[k]} ({_side_names(near[k], sides)})"
            for k in np.flatnonzero(near.any(axis=(1, 2)))
        ],
    )


#: RMS residual over the expected error of the arrivals from which a location
#: is suspect.
_MISFIT = 3.0


def _warn_misfit(ids: np.ndarray, out: dict, error: np.ndarray) -> None:
    """
    One `PoorFitWarning` for the located events whose RMS residual is more
    than `_MISFIT` times what the pick errors ``error`` (s, per pick) and the
    model errors make likely: the root mean square of the used arrivals' errors.
    """
    used = out["arrival_ignored"] == 0
    event = out["arrival_event"][used].astype(np.int64)
    pick = out["arrival_pick"][used].astype(np.int64)
    variance = error[pick] ** 2 + out["arrival_travel_time_error"][used] ** 2
    total = np.bincount(event, variance, minlength=len(ids))
    expected = np.sqrt(total / np.maximum(np.bincount(event, minlength=len(ids)), 1))
    rms = out["rms"]
    poor = (out["status"] == 0) & (rms > _MISFIT * expected)
    _warn.warn_events(
        PoorFitWarning,
        f"with an RMS residual over {_MISFIT:g} times the pick and model errors, so "
        "that their places and uncertainties may be wrong: they may lie outside the "
        "search volume (margin, depth_max), or the velocity model, the stations' "
        "coordinates or some picks are wrong",
        [
            f"{ids[k]} ({rms[k]:.2g} s for {expected[k]:.2g} s)"
            for k in np.flatnonzero(poor)
        ],
    )


__all__ = ["SETTINGS", "locate", "location_samples", "travel_time_grids"]
