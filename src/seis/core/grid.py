"""
Evenly sampled grids, which are patches (`seis.Patch`).

Every grid of seis (velocity models, travel-time and take-off angle grids,
location PDFs) is a patch that follows one convention, checked by
`check_grid()`:

- **3D grids** have dims ``("x", "y", "depth")``: x east and y north in the
  frame of the grid's projection, depth in m below sea level (positive
  down, NonLinLoc's z). C order with depth fastest is NonLinLoc's ``.buf``
  layout, so a grid read from a file is memory-mapped as it is. Model grids
  are always 3D (NonLinLoc's 2D-mode model is a 3D grid with two x nodes).
- **2D grids** (``TIME2D`` and ``ANGLE2D``, also ``INCLINATION2D``) have
  dims ``("distance", "depth")``: horizontal distance from the source and
  depth.
- **Coordinates** are evenly spaced metres that increase: node ``i`` of an
  axis is at ``origin + i * spacing``. A coordinate knows its spacing
  (``p.get_coord("depth").step``), also of one node, so what
  `seis.Patch.select()` cuts from a grid is a grid. `geometry()` gives the
  origin, spacing and shape.
- **Values** are float32 or float64, used without a copy; any strides are
  accepted. They are SI, named by the attr ``data_units``
  (``TIME`` s; ``VELOCITY`` and ``VELOCITY_METERS`` m/s, the 3D velocity
  models of `seis.core.velocity`; ``SLOWNESS`` s/m; ``DEPTH`` and
  ``LENGTH`` m), whatever the file holds: the grid types whose NonLinLoc
  files are in km (``VELOCITY``, ``SLOWNESS``, ``VEL2``, ``SLOW2``,
  ``DEPTH``, ``LENGTH``) are converted as they are read, a copy in the
  file's float type, and back as they are written, and must not name
  another unit. Every other type is memory-mapped as the file holds it:
  angle grids hold NonLinLoc's packed float32 angle words, and the
  ``PROB_DENSITY`` files of NLLoc's grid search a density per km³ (not
  SI), where `seis.locate.nonlinloc.pdf_grid()` gives its logarithm, per
  m³.
- **attrs**: ``grid_type`` (one of `GRID_TYPES`), ``projection`` (the
  lossless text of `~~seis.core.proj.Projection`, see `projection_of()`),
  ``nll_transform`` (NonLinLoc's ``TRANSFORM`` line, when NonLinLoc can
  express the projection), and for time and angle grids ``station`` (label
  ``NET_STA_LOC``, see `station_label()`), ``source`` (x, y, depth m) and
  ``phase``; ``data_units``; for 2D grids ``x0`` and ``dx``, the x origin
  and spacing of the NonLinLoc header (which 2D grids do not use; kept so
  that headers round-trip exactly).

The grids of several stations and phases are one spool (`seis.Spool`):

```python
[times] = grids.select(station="XX_S01_--", phase="P", grid_type="TIME")
```

The take-off angles of a travel-time grid are a grid of their own with the
same station and phase. They stay packed (memory-mapped from
``.angle.buf`` files); `travel_time_and_angles()` reads them by NonLinLoc's
rules (unwrapping at the 0/360 degree seam, the low-quality fallback), and
`unpack_angles()` unpacks them.
"""

from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path

import numpy as np

from seis._patch import Patch, Spool, get_coord
from seis._seis import common as _common
from seis._seis.patch import same_units
from seis.core.proj import Projection, as_projection

__all__ = [
    "GRID_TYPES",
    "check_grid",
    "geometry",
    "grid_header",
    "interpolate",
    "interpolate_latlon",
    "make_grid",
    "pack_angles",
    "projection_of",
    "station_label",
    "travel_time",
    "travel_time_and_angles",
    "unpack_angles",
]

#: Grid types of NonLinLoc grid files.
GRID_TYPES = tuple(_common.GRID_TYPES)

#: Largest number of points of one interpolation call that are broadcast
#: (copied) from smaller inputs.
MAX_POINTS = _common.MAX_GRID_NODES

#: Dims of 3D grids and of 2D (distance-depth) grids.
DIMS_3D = ("x", "y", "depth")
DIMS_2D = ("distance", "depth")

_TWO_D = ("TIME2D", "ANGLE2D", "INCLINATION2D")
_SOURCE_TYPES = ("TIME", "TIME2D", "ANGLE", "ANGLE2D", "INCLINATION", "INCLINATION2D")
_UNITS = {
    "VELOCITY": "m/s",
    "VELOCITY_METERS": "m/s",
    "SLOWNESS": "s/m",
    "SLOW_LEN": "s",
    "VEL2": "m²/s²",
    "SLOW2": "s²/m²",
    "SLOW2_METERS": "s²/m²",
    "TIME": "s",
    "TIME2D": "s",
    "MISFIT": "s",
    "SSST_TIMECORR": "s",
    "DEPTH": "m",
    "LENGTH": "m",
}
#: The grid types whose NonLinLoc files are not SI: the power of 1000 that
#: turns a file value into the grid's SI value (km/s to m/s is 1, s/km to
#: s/m is -1, ...).
_FILE_POWERS = {
    "VELOCITY": 1,
    "SLOWNESS": -1,
    "VEL2": 2,
    "SLOW2": -2,
    "DEPTH": 1,
    "LENGTH": 1,
}
_DTYPES = {"FLOAT": np.dtype("<f4"), "DOUBLE": np.dtype("<f8")}
_REBUILD = "rebuild the grid with seis.core.grid.make_grid"


def station_label(network: str, station: str, location: str = "") -> str:
    """
    Station label of a travel-time grid: ``NET_STA_LOC``.

    Parameters
    ----------
    network : str
        Network code.
    station : str
        Station code.
    location : str, default ""
        Location code; ``--`` in the label for no location.

    Returns
    -------
    str
        The label ``NET_STA_LOC``.
    """
    return f"{network}_{station}_{location or '--'}"


def _floats(name: str, values, n: int) -> tuple[float, ...]:
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: must be {n} numbers, got {values!r}") from None
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name}: must be {n} finite numbers, got {values!r}")
    return out


def make_grid(
    data,
    *,
    origin,
    spacing,
    grid_type: str,
    projection=None,
    dims=None,
    **attrs,
) -> Patch:
    """
    A grid of values with node ``i`` of each axis at ``origin + i * spacing``.

    The result passes `check_grid()`.

    Parameters
    ----------
    data : array_like
        The values, a float32 or float64 array (float32 for angle grids), used
        without a copy: the grid holds a read-only view of them.
    origin : sequence of float
        Coordinate of the first node of each axis in m, one value per dim.
    spacing : sequence of float
        Node spacing of each axis in m, one value per dim.
    grid_type : str
        One of `GRID_TYPES`.
    projection : seis.core.proj.Projection or str, optional
        The frame of x and y: a `~~seis.core.proj.Projection` or its text.
    dims : sequence of str, optional
        The dims, which must be the default: ``("x", "y", "depth")``, or
        ``("distance", "depth")`` for the 2D types (``TIME2D``, ``ANGLE2D``,
        ``INCLINATION2D``).
    **attrs
        Other attrs: ``station``, ``source`` (x, y, depth m) and ``phase`` for
        time and angle grids, ``data_units``, ``x0`` and ``dx`` for 2D grids.

    Returns
    -------
    seis.Patch
        The grid.

    Raises
    ------
    ValueError
        If the grid type, dims, origin, spacing or attrs are not valid.
    """
    data = np.asarray(data)
    if grid_type not in GRID_TYPES:
        raise ValueError(
            f"unknown grid type {grid_type!r}; expected one of {GRID_TYPES}"
        )
    want = DIMS_2D if grid_type in _TWO_D else DIMS_3D
    dims = want if dims is None else tuple(dims)
    if dims != want:
        raise ValueError(f"{grid_type} grids have dims {want}, not {dims}")
    if data.ndim != len(dims):
        raise ValueError(
            f"{grid_type} grids have {len(dims)} dimensions {dims}; data has shape "
            f"{data.shape}"
        )
    origin = _floats("origin", origin, data.ndim)
    spacing = _floats("spacing", spacing, data.ndim)
    coords = {
        d: get_coord(start=o, step=s, shape=n, units="m")
        for d, o, s, n in zip(dims, origin, spacing, data.shape, strict=True)
    }
    a: dict = {"grid_type": grid_type}
    projection = as_projection(projection)
    if projection is not None:
        a["projection"] = projection.to_string()
        if projection.transform is not None:
            a["nll_transform"] = projection.transform
    if grid_type in _UNITS:
        a["data_units"] = _UNITS[grid_type]
    a.update(attrs)
    if "source" in a and a["source"] is not None:
        a["source"] = _floats("source", a["source"], 3)
    return check_grid(Patch(data, coords, dims, a))


def evenly_spaced(c: np.ndarray, spacing: float) -> bool:
    """
    Whether the coordinates ``c`` are ``c[0] + i * spacing``: within 1e-9 of
    the spacing, plus a few units in the last place of the positions for
    the rounding of ``origin + i * spacing``.
    """
    expected = c[0] + np.arange(len(c)) * spacing
    ulps = 4 * float(np.spacing(max(abs(c[0]), abs(c[-1]), abs(expected[-1]))))
    return bool(np.max(np.abs(c - expected)) <= 1e-9 * spacing + ulps)


def _check_axis(grid: Patch, dim: str) -> None:
    coord = grid.get_coord(dim)
    if not len(coord):
        raise ValueError(f"the grid has no nodes along {dim!r}")
    if getattr(coord.dtype, "kind", None) not in ("f", "i", "u"):
        raise ValueError(f"the {dim!r} coordinate must be numbers")
    if coord.step is None or not coord.step > 0:
        raise ValueError(
            f"the {dim!r} coordinates must increase in even steps (the coordinate "
            f"of one node states its step): {_REBUILD}"
        )


def check_grid(grid) -> Patch:
    """
    Check that a grid follows the grid convention and return it.

    The convention is described in the module documentation
    (`seis.core.grid`).

    Parameters
    ----------
    grid : seis.Patch
        The grid to check.

    Returns
    -------
    seis.Patch
        ``grid`` itself.

    Raises
    ------
    ValueError
        Saying what is wrong, if ``grid`` does not follow the convention.
    """
    if not isinstance(grid, Patch):
        hint = " (take one of the spool: grids[0])" if isinstance(grid, Spool) else ""
        raise ValueError(f"a grid is a seis.Patch, not {type(grid).__name__}{hint}")
    attrs = grid.attrs
    grid_type = attrs.get("grid_type")
    if grid_type not in GRID_TYPES:
        raise ValueError(
            f"the attr grid_type must be one of {GRID_TYPES}, not {grid_type!r}"
        )
    if grid_type in _FILE_POWERS:
        # (another unit would be scaled as SI when the grid is written; grids
        # saved by earlier versions name the files' km/s, s/km, ...)
        unit, stated = _UNITS[grid_type], attrs.get("data_units")
        if stated and not same_units(str(stated), unit):
            raise ValueError(
                f"{grid_type} grids are in {unit}, not in {stated} (the attr "
                "data_units): convert the values and set the attr"
            )
    want = DIMS_2D if grid_type in _TWO_D else DIMS_3D
    if grid.dims != want:
        raise ValueError(f"{grid_type} grids have dims {want}, not {grid.dims}")
    angles = grid_type.startswith("ANGLE")
    if grid.dtype not in ((np.float32,) if angles else (np.float32, np.float64)):
        names = "float32" if angles else "float32 or float64"
        raise ValueError(f"{grid_type} grid values must be {names}, not {grid.dtype}")
    for dim in want:
        _check_axis(grid, dim)
    projection = attrs.get("projection")
    if projection is not None:
        if not isinstance(projection, str):
            raise ValueError("the attr projection must be the text of a Projection")
        Projection.from_string(projection)
    if grid_type in _SOURCE_TYPES:
        station = attrs.get("station")
        if not isinstance(station, str) or not station or len(station.split()) != 1:
            raise ValueError(
                f"{grid_type} grids need the attr station, a label without spaces"
            )
        _floats("the attr source", attrs.get("source") or (), 3)
    if attrs.get("x0") is not None:
        _floats("the attr x0", (attrs["x0"],), 1)
    if attrs.get("dx") is not None:
        (dx,) = _floats("the attr dx", (attrs["dx"],), 1)
        if dx <= 0:
            raise ValueError(f"the attr dx must be positive, not {dx}")
    return grid


def time_grids(grids) -> list[tuple[Patch, Patch | None]]:
    """
    The travel-time grids among ``grids`` (a grid, a spool or a sequence of
    grids), each with the angle grid of its station and phase, None without
    one. Grids of other types, and angles without times, are refused.
    """
    if isinstance(grids, Patch):
        grids = [grids]
    times, angles = [], {}
    for grid in grids:
        attrs = check_grid(grid).attrs
        grid_type = attrs["grid_type"]
        if grid_type in ("TIME", "TIME2D"):
            times.append(grid)
        elif grid_type.startswith("ANGLE"):
            key = attrs["station"], attrs.get("phase"), grid.ndim
            if key in angles:
                raise ValueError(f"two angle grids of {key[0]} {key[1]}")
            angles[key] = grid
        else:
            raise ValueError(
                "TIME or TIME2D grids are needed, with or without their ANGLE or "
                f"ANGLE2D grids, not a {grid_type} grid"
            )
    pairs = []
    for grid in times:
        key = grid.attrs["station"], grid.attrs.get("phase"), grid.ndim
        pairs.append((grid, angles.get(key)))
        if key in angles:
            _check_companion(grid, angles[key], f"the angles of {key[0]} {key[1]}")
    alone = angles.keys() - {
        (g.attrs["station"], g.attrs.get("phase"), g.ndim) for g in times
    }
    if alone:
        names = sorted(f"{station} {phase}" for station, phase, _ in alone)
        raise ValueError(f"angle grids without their time grids: {names}")
    return pairs


def geometry(
    grid: Patch,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    """
    The ``(origin, spacing, shape)`` of a grid.

    Parameters
    ----------
    grid : seis.Patch
        A grid.

    Returns
    -------
    origin : tuple of float
        Coordinate of the first node of each dim in m.
    spacing : tuple of float
        Node spacing of each dim in m.
    shape : tuple of int
        Number of nodes of each dim.

    Raises
    ------
    ValueError
        If the grid fails `check_grid()`.
    """
    coords = [check_grid(grid).get_coord(dim) for dim in grid.dims]
    origin = tuple(float(c.min()) for c in coords)
    return origin, tuple(float(c.step) for c in coords), grid.shape


def projection_of(grid: Patch) -> Projection | None:
    """
    The `~~seis.core.proj.Projection` of a grid, or None.

    Parameters
    ----------
    grid : seis.Patch
        A grid; one of a 3D velocity model, whose grids have one projection.

    Returns
    -------
    seis.core.proj.Projection or None
        The projection of the attr ``projection``, or None without one.
    """
    return as_projection(grid.attrs.get("projection"))


def _nll_arrays(grid: Patch):
    """
    The ``(values, origin, spacing)`` of a grid in NonLinLoc's 3D layout:
    the values themselves (a 2D grid with a leading axis of one node added,
    as a view) and lists of the origin and spacing (m) of x, y and depth (of
    a 2D grid: its header x axis, the attrs ``x0`` (default 0) and ``dx``
    (default the distance spacing), then its distance and depth).
    """
    origin, spacing, _ = geometry(grid)
    if grid.ndim == 2:
        x0 = float(grid.attrs.get("x0", 0.0))
        dx = float(grid.attrs.get("dx", spacing[0]))
        return np.expand_dims(grid.data, 0), [x0, *origin], [dx, *spacing]
    return grid.data, list(origin), list(spacing)


def _points(*values) -> tuple[list[np.ndarray], tuple[int, ...]]:
    """
    Coordinates as 1-D float64 arrays of one length (arrays of the common
    shape reshaped, single values read in place with a zero stride), and
    that shape.
    """
    arrays = [np.asarray(v, dtype=np.float64) for v in values]
    try:
        shape = np.broadcast_shapes(*(a.shape for a in arrays))
    except ValueError:
        raise ValueError("the coordinates have different shapes") from None
    n = math.prod(shape)
    out = []
    for a in arrays:
        if a.shape == shape:
            out.append(a.reshape(-1))
        elif a.size == 1:
            out.append(np.broadcast_to(a.reshape(-1), (n,)))
        else:
            if n > MAX_POINTS:
                raise ValueError(
                    f"{n} points is more than {MAX_POINTS}; split the call"
                )
            out.append(np.broadcast_to(a, shape).reshape(-1))
    return out, shape


def interpolate(grid: Patch, *coords) -> np.ndarray:
    """
    Trilinear interpolation of a grid at points.

    Call ``interpolate(grid, x, y, depth)`` for 3D grids and
    ``interpolate(grid, distance, depth)`` for 2D ones. Runs in Rust on the
    grid's values without a copy, with the GIL released. For travel times at
    points in space (2D grids by distance from the source) use
    `travel_time()`.

    Parameters
    ----------
    grid : seis.Patch
        A grid other than an angle grid (angle grids hold packed words; use
        `travel_time_and_angles()` or `unpack_angles()`).
    *coords : float or array_like
        One coordinate per dim of the grid, in m: ``x, y, depth`` or
        ``distance, depth``; arrays or scalars, broadcast.

    Returns
    -------
    numpy.ndarray
        A float64 array of the points' shape; NaN outside the grid or next to
        NaN nodes (NonLinLoc's rules).

    Raises
    ------
    ValueError
        For an angle grid, a wrong number of coordinates, coordinates that do
        not broadcast, more than ``MAX_POINTS`` points broadcast from smaller
        inputs, or a grid that fails `check_grid()`.
    """
    return _interpolate(grid, coords, False)


def _interpolate_addresses(grid: Patch, *coords):
    """`interpolate()` and the addresses of the arrays Rust read (for
    the zero-copy tests)."""
    return _interpolate(grid, coords, True)


def _interpolate(grid: Patch, coords, debug: bool):
    grid_type = check_grid(grid).attrs["grid_type"]
    if grid_type.startswith("ANGLE"):
        raise ValueError(
            "angle grids hold packed words; use travel_time_and_angles or unpack_angles"
        )
    if len(coords) != grid.ndim:
        raise ValueError(f"{grid_type} grids take {grid.ndim} coordinates {grid.dims}")
    pts, shape = _points(*coords)
    values, origin, spacing = _nll_arrays(grid)
    if grid.ndim == 2:
        pts = [np.broadcast_to(origin[0], pts[0].shape), *pts]
    out = _common.grid_interpolate(
        values, origin, spacing, *pts, _debug_input_addresses=debug
    )
    if debug:
        return out[0].reshape(shape), out[1]
    return out.reshape(shape)


def interpolate_latlon(grid: Patch, latitude, longitude, depth) -> np.ndarray:
    """
    `interpolate()` of a 3D grid at geographic points.

    The points are mapped to x and y through the grid's projection.

    Parameters
    ----------
    grid : seis.Patch
        A 3D grid with a projection.
    latitude : float or array_like
        Latitude in degrees.
    longitude : float or array_like
        Longitude in degrees.
    depth : float or array_like
        Depth in m below sea level.

    Returns
    -------
    numpy.ndarray
        A float64 array of the points' shape, as from `interpolate()`.

    Raises
    ------
    ValueError
        If the grid is not 3D or has no projection, or as `interpolate()`.
    """
    if check_grid(grid).ndim != 3:
        raise ValueError("interpolate_latlon needs a 3D grid")
    projection = projection_of(grid)
    if projection is None:
        raise ValueError("the grid has no projection (the attr projection)")
    x, y = projection.to_xy(latitude, longitude)
    return interpolate(grid, x, y, depth)


def travel_time(grid, x, y, depth) -> np.ndarray:
    """
    Travel times (s) from the source of a time grid to points.

    The times are read as NLLoc reads them: 2D grids by horizontal distance
    from the attr ``source``.

    Parameters
    ----------
    grid : seis.Patch or seis.Spool
        A ``TIME`` or ``TIME2D`` grid, or a spool of one (and its angles,
        which are not read; see `travel_time_and_angles()`).
    x : float or array_like
        x of the points in m; arrays or scalars, broadcast.
    y : float or array_like
        y of the points in m.
    depth : float or array_like
        Depth of the points in m.

    Returns
    -------
    numpy.ndarray
        A float64 array of the points' shape; NaN outside the grid or where a
        neighbouring node has no time.

    Raises
    ------
    ValueError
        If ``grid`` is not one time grid, or the points are not valid (see
        `interpolate()`).
    """
    return _travel_times(grid, x, y, depth, False)["time"]


def travel_time_and_angles(grids, x, y, depth) -> dict[str, np.ndarray]:
    """
    `travel_time()` and the take-off angles of a time grid with angles.

    The angles are interpolated with NonLinLoc's rules at the 0.1 degree
    resolution of the packed angles.

    Parameters
    ----------
    grids : seis.Spool
        A ``TIME`` or ``TIME2D`` grid and its angle grid, such as
        ``grids.select(station="XX_S01_--", phase="P")``.
    x : float or array_like
        x of the points in m; arrays or scalars, broadcast.
    y : float or array_like
        y of the points in m.
    depth : float or array_like
        Depth of the points in m.

    Returns
    -------
    dict of str to numpy.ndarray
        Arrays of the points' shape: ``time`` (s, as from `travel_time()`),
        ``ray_azimuth`` (degrees clockwise from the grid's north),
        ``takeoff_angle`` (degrees from the downward vertical) and
        ``ray_quality`` (0-10). Missing angles (outside the grid, or at its
        edge nodes) are NaN with quality 0.

    Raises
    ------
    ValueError
        If ``grids`` is not one time grid and its angle grid, or the points
        are not valid (see `interpolate()`).
    """
    return _travel_times(grids, x, y, depth, True)


def _travel_times(grids, x, y, depth, with_angles: bool) -> dict[str, np.ndarray]:
    pairs = time_grids(grids)
    if len(pairs) != 1:
        raise ValueError(
            f"one travel-time grid is needed, not {len(pairs)}: select it, e.g. "
            "grids.select(station='XX_S01_--', phase='P')"
        )
    [(times, angles)] = pairs
    if with_angles and angles is None:
        raise ValueError("the travel-time grid has no angle grid beside it")
    pts, shape = _points(x, y, depth)
    values, origin, spacing = _nll_arrays(times)
    words = _nll_arrays(angles)[0] if with_angles and angles is not None else None
    out = _common.grid_travel_times(
        values,
        origin,
        spacing,
        list(times.attrs["source"]),
        *pts,
        mode="2D" if times.ndim == 2 else "3D",
        angles=words,
    )
    return {k: v.reshape(shape) for k, v in out.items()}


def _projection_arg(grid: Patch) -> Projection | None:
    projection = projection_of(grid)
    if projection is not None and projection.transform is None:
        raise ValueError(
            f"projection {projection.to_string()!r} cannot be written in a NonLinLoc "
            "header (PROJ or custom ellipsoid, aeqd or merc)"
        )
    return projection


def _header_args(grid: Patch):
    values, origin, spacing = _nll_arrays(grid)
    source = None
    if grid.attrs["grid_type"] in _SOURCE_TYPES:
        source = (grid.attrs["station"], *_floats("source", grid.attrs["source"], 3))
    return values, origin, spacing, source


def grid_header(grid: Patch) -> str:
    """
    The NonLinLoc ``.hdr`` text of a grid.

    Parameters
    ----------
    grid : seis.Patch
        The grid; float64 values give a ``DOUBLE`` header, float32 a
        ``FLOAT`` one.

    Returns
    -------
    str
        The header text.

    Raises
    ------
    ValueError
        If the grid fails `check_grid()` or its projection has no NonLinLoc
        ``TRANSFORM`` form (PROJ or custom ellipsoid, aeqd or merc).
    """
    values, origin, spacing, source = _header_args(grid)
    return _common.format_grid_header(
        list(values.shape),
        origin,
        spacing,
        grid.attrs["grid_type"],
        float_type="DOUBLE" if values.dtype == np.float64 else "FLOAT",
        source=source,
        projection=_projection_arg(grid),
    )


def _scaled(values: np.ndarray, power: int) -> np.ndarray:
    """``values`` times ``1000 ** power``, a copy in their float type,
    computed in float64 (by numpy in small blocks, with no float64 copy of
    the grid): a float32 times 1000 or 10^6 is exact there, so it is rounded
    once, to the float32 nearest the exact product; a quotient is within one
    unit in the last place."""
    scale = np.multiply if power > 0 else np.divide
    return scale(
        values,
        1000.0 ** abs(power),
        out=np.empty_like(values),
        dtype=np.float64,
        casting="same_kind",
    )


def _root(path) -> Path:
    path = Path(path)
    if path.suffix in (".hdr", ".buf"):
        path = path.with_suffix("")
    return path


def _write(root: Path, grid: Patch) -> None:
    values, origin, spacing, source = _header_args(grid)
    power = _FILE_POWERS.get(grid.attrs["grid_type"])
    if power is not None:
        values = _scaled(values, -power)
    _common.write_grid_files(
        str(root),
        values,
        origin,
        spacing,
        grid.attrs["grid_type"],
        source=source,
        projection=_projection_arg(grid),
    )


def _write_grid(grid, path) -> Path:
    """
    Write a grid to NonLinLoc's ``<root>.hdr`` and ``<root>.buf`` files
    (`seis.io.write_grid()`, format ``nonlinloc.grid``); the header is in
    the files' km.

    Values are written in their float type (float32 as ``FLOAT``, float64
    as ``DOUBLE``), streamed from any strides without a copy of the grid;
    the grid types whose files are in km (``VELOCITY`` km/s, ``SLOWNESS``,
    ``VEL2``, ``SLOW2``, ``DEPTH``, ``LENGTH``) are converted from SI first,
    a copy (see the module docstring). Each
    file is written to a temporary file and renamed over the old one, so a
    grid read from ``root`` (memory-mapped) can be written back to it, and
    grids that still map the old files keep their values (on Windows this
    needs POSIX rename semantics: NTFS, Windows 10 1607 or later).

    A spool of a time grid and its angles is written to ``<root>`` and to
    the angle root NonLinLoc reads with it (``.time`` replaced by
    ``.angle``), so ``root`` must end in ``.time``. A time grid written
    without angles to a ``.time`` root removes the angle files there, which
    belong to an earlier calculation. The projection must have a NonLinLoc
    ``TRANSFORM`` form.

    Parameters
    ----------
    grid : seis.Patch or seis.Spool
        The grid, or a spool of it, or of a time grid and its angles.
    path : str or os.PathLike
        The ``.hdr`` file, the ``.buf`` file or the root.

    Returns
    -------
    pathlib.Path
        The root.

    Raises
    ------
    ValueError
        If the grid fails `check_grid()`, a spool is not one grid, angles are
        written to a root that does not end in ``.time``, or the projection
        has no NonLinLoc ``TRANSFORM`` form.
    """
    root = _root(path)
    grids = [grid] if isinstance(grid, Patch) else list(grid)
    angles = None
    if len(grids) != 1:
        pairs = time_grids(grids)
        if len(pairs) != 1:
            raise ValueError(
                f"a file holds one grid, or a travel-time grid with its angles, not "
                f"{len(pairs)} travel-time grids: select one, by station and phase"
            )
        [(grid, angles)] = pairs
    else:
        [grid] = grids
    if angles is not None and root.suffix != ".time":
        raise ValueError(
            f"a time grid with angles is written to a root ending in .time, not {root}"
        )
    _write(root, grid)
    if angles is not None:
        _write(root.with_suffix(".angle"), angles)
    elif grid.attrs["grid_type"] in ("TIME", "TIME2D") and root.suffix == ".time":
        _remove_angles(root.with_suffix(".angle"))
    return root


def _remove_angles(aroot: Path) -> None:
    """
    Remove the angle files of an earlier calculation at a time root, so
    that `_read_grid()` does not pair them with new times. The header
    goes first: without it the angles are not read. On Windows a ``.buf``
    still mapped by a live grid cannot be removed and stays, unread.
    """
    aroot.with_name(aroot.name + ".hdr").unlink(missing_ok=True)
    with contextlib.suppress(PermissionError):
        aroot.with_name(aroot.name + ".buf").unlink(missing_ok=True)


def _read_one(
    root: Path, mmap: bool, phase: str | None, file_units: bool = False
) -> Patch:
    """The grid of one file pair. ``file_units`` keeps the values
    in the file's units (for a reader that converts them itself; the units
    attr is then not theirs)."""
    hdr = root.with_name(root.name + ".hdr")
    buf = root.with_name(root.name + ".buf")
    h = _common.parse_grid_header(hdr.read_text())
    dtype = _DTYPES[h["float_type"]]
    shape = tuple(h["shape"])
    count = math.prod(shape)
    size = os.path.getsize(buf)
    if size < count * dtype.itemsize:
        raise ValueError(
            f"{buf} has {size} bytes; the header needs {count * dtype.itemsize}"
        )
    if mmap:
        data = _common.map_grid(str(buf), list(shape), h["float_type"])
    else:
        data = np.fromfile(buf, dtype=dtype, count=count).reshape(shape)
    grid_type = h["grid_type"]
    if grid_type.startswith("ANGLE") and data.dtype != np.float32:
        # DOUBLE angle files hold the packed float words as doubles
        data = data.astype(np.float32)
    power = _FILE_POWERS.get(grid_type)
    if power is not None and not file_units:
        data = _scaled(data, power)
    origin, spacing = h["origin"], h["spacing"]
    attrs = {}
    if grid_type in _TWO_D:
        if shape[0] != 1:
            raise ValueError(f"a {grid_type} grid has one x node, not {shape[0]}")
        data = data[0]
        attrs["x0"], attrs["dx"] = origin[0], spacing[0]
        origin, spacing = origin[1:], spacing[1:]
    if h["source"] is not None:
        label, *xyz = h["source"]
        attrs["station"] = label
        attrs["source"] = tuple(xyz)
    if phase is None and grid_type in _SOURCE_TYPES:
        parts = root.name.split(".")
        phase = parts[-3] if len(parts) >= 4 else None
    if phase is not None:
        attrs["phase"] = phase
    return make_grid(
        data,
        origin=origin,
        spacing=spacing,
        grid_type=grid_type,
        projection=h["projection"],
        **attrs,
    )


def _check_companion(time: Patch, angles: Patch, what: str) -> None:
    """The angle grid of a time grid (``what``) must be on the same nodes."""
    same = geometry(angles) == geometry(time) and all(
        angles.attrs.get(k) == time.attrs.get(k)
        for k in ("projection", "x0", "dx", "station", "source")
    )
    if not same:
        raise ValueError(
            f"{what} are not on the nodes of the travel-time grid (origin, spacing, "
            "shape, projection and source must match)"
        )


def _read_grid(path, *, mmap: bool = True, phase: str | None = None) -> Spool:
    """
    Read a NonLinLoc grid (``<root>.hdr`` and ``<root>.buf``) as a spool of it
    (`seis.io.read_grid()`, format ``nonlinloc.grid``); the header's km
    become metres, and the values of the grid types whose files are in km
    become SI, a copy (see the module docstring).

    A travel-time grid ``<root>.time`` with an angle grid ``<root>.angle``
    next to it is returned with that grid (packed angles) as second patch.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.hdr`` file, the ``.buf`` file or the root.
    mmap : bool, default True
        Memory-map the values: a read-only array mapped from the ``.buf``
        file (nothing is read until used; on Linux and macOS no file stays
        open, on Windows each map holds a file handle, so any number of grids
        can be mapped). Otherwise they are read into memory, as are the
        values converted to SI. A mapped file can still be replaced by
        `_write_grid()`, but not truncated or overwritten in place.
    phase : str, optional
        Labels time and angle grids; by default it is taken from file names
        of the form ``<model>.<phase>.<station>.time``.

    Returns
    -------
    seis.Spool
        The grid, or a travel-time grid and its packed angles.

    Raises
    ------
    ValueError
        If the ``.buf`` file is shorter than the header says, a 2D grid has
        more than one x node, or an angle grid is not on the nodes of its time
        grid.
    """
    root = _root(path)
    grid = _read_one(root, mmap, phase)
    if grid.attrs["grid_type"] in ("TIME", "TIME2D") and root.suffix == ".time":
        aroot = root.with_suffix(".angle")
        if aroot.with_name(aroot.name + ".hdr").exists():
            angles = _read_one(aroot, mmap, phase)
            want = grid.attrs["grid_type"].replace("TIME", "ANGLE")
            if angles.attrs["grid_type"] != want:
                raise ValueError(f"{aroot} is not the {want} grid of {root}")
            _check_companion(grid, angles, f"the angles of {aroot}")
            return Spool([grid, angles])
    return Spool([grid])


def unpack_angles(grid: Patch) -> dict[str, np.ndarray]:
    """
    Unpacked take-off angles of an angle grid.

    This allocates 24 bytes a node (float64 azimuth and dip, int64 quality).

    Parameters
    ----------
    grid : seis.Patch
        An ``ANGLE`` or ``ANGLE2D`` grid.

    Returns
    -------
    dict of str to numpy.ndarray
        Arrays on the grid's nodes: ``azimuth`` (degrees clockwise from the
        grid's north; in 2D grids ``azimuth_flag``, +1 for rays leaving
        toward the station side and -1 away), ``dip`` (degrees from the
        downward vertical) and ``quality`` (0-10). Edge nodes have no
        angles: NaN, quality 0.

    Raises
    ------
    ValueError
        If the grid fails `check_grid()` or is not an angle grid.
    """
    if not check_grid(grid).attrs["grid_type"].startswith("ANGLE"):
        raise ValueError("unpack_angles needs an ANGLE or ANGLE2D grid")
    azimuth, dip, quality = _common.unpack_angles(_nll_arrays(grid)[0])
    if grid.ndim == 2:
        return {"azimuth_flag": azimuth[0], "dip": dip[0], "quality": quality[0]}
    return {"azimuth": azimuth, "dip": dip, "quality": quality}


def pack_angles(azimuth, dip, quality) -> np.ndarray:
    """
    NonLinLoc's packed angle words of take-off angles.

    The angles are packed at 0.1 degree resolution; NaN angles pack as
    NonLinLoc's null angles. Make an angle grid of the words with
    `make_grid()` (``grid_type="ANGLE"`` or ``"ANGLE2D"``).

    Parameters
    ----------
    azimuth : array_like
        Azimuths in degrees clockwise from the grid's north (y) for a 3D
        grid, or the direction flags of a 2D grid (+1 or -1, as
        `unpack_angles()` returns them); an array of 2D or 3D shape.
    dip : array_like
        Take-off angles in degrees from the downward vertical, of the same
        shape (as `unpack_angles()` returns them).
    quality : array_like
        Qualities (0-15, integers), of the same shape.

    Returns
    -------
    numpy.ndarray
        The packed words (float32), of the same shape.
    """
    a = np.asarray(azimuth, dtype=np.float64)
    d = np.asarray(dip, dtype=np.float64)
    q = np.asarray(quality, dtype=np.int64)
    if a.ndim == 2:
        return _common.pack_angles(a[None], d[None], q[None])[0]
    return _common.pack_angles(a, d, q)
