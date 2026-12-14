"""
NonLinLoc grids and map projections.

A :class:`Grid` is a numpy array on a regular grid in NonLinLoc's
rectangular coordinates: x east, y north and z down (depth below sea level),
all in km, with node ``(i, j, k)`` at ``origin + (i, j, k) * spacing``. The
array has shape ``(nx, ny, nz)`` in C order, the layout of NonLinLoc
``.buf`` files, so grids read with ``mmap=True`` are memory-mapped without
copying (and on Linux and macOS without holding a file open). Other modules
can use a grid without importing anything from :mod:`aseis.nonlinloc`:
``data``, ``origin``, ``spacing``, ``shape`` and ``projection`` (a
:class:`Projection`, whose ``trans`` string names it) are plain attributes.
"""

from __future__ import annotations

import itertools
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from aseis._aseis import nonlinloc as _nll

#: Largest number of points of one interpolation or projection call.
MAX_POINTS = _nll.DEFAULTS["limits"]["max_grid_nodes"]

GRID_TYPES = tuple(_nll.GRID_TYPES)
"""Grid types of NonLinLoc grid files."""

_DTYPES = {"FLOAT": np.dtype("<f4"), "DOUBLE": np.dtype("<f8")}


@dataclass(frozen=True)
class Projection:
    """
    A NonLinLoc map projection.

    It maps latitude and longitude (degrees) to rectangular x (east) and y
    (north) in km, and back.

    Parameters
    ----------
    trans : str
        The arguments of a ``TRANS`` control statement, e.g.
        ``"AZIMUTHAL_EQUIDIST WGS-84 35.0 -118.0 0.0"``, ``"SDC 35 -118 0"``,
        ``"SIMPLE 35 -118 0"`` or ``"NONE"``, or a ``TRANSFORM`` line of a
        grid header or hyp file. The last number is the clockwise rotation
        of the rectangular frame (degrees).
    """

    trans: str
    name: str = field(init=False)
    origin: tuple[float, float] = field(init=False)
    rotation: float = field(init=False)
    ellipsoid: str | None = field(init=False)

    def __post_init__(self):
        info = _nll.projection_info(self.trans)
        object.__setattr__(self, "trans", info["trans"])
        object.__setattr__(self, "name", info["name"])
        object.__setattr__(self, "origin", tuple(info["origin"]))
        object.__setattr__(self, "rotation", info["rotation"])
        object.__setattr__(self, "ellipsoid", info["ellipsoid"])

    @classmethod
    def azimuthal_equidistant(
        cls,
        latitude: float,
        longitude: float,
        rotation: float = 0.0,
        ellipsoid: str = "WGS-84",
    ) -> Projection:
        """Azimuthal equidistant projection centred on (latitude, longitude)."""
        return cls(
            f"AZIMUTHAL_EQUIDIST {ellipsoid} {latitude!r} {longitude!r} {rotation!r}"
        )

    @property
    def transform(self) -> str:
        """The ``TRANSFORM`` line of grid headers and hyp files."""
        return _nll.projection_info(self.trans)["transform"]

    def to_xy(self, latitude, longitude) -> tuple[np.ndarray, np.ndarray]:
        """Rectangular x, y (km) of latitudes and longitudes (degrees)."""
        lat, lon = _points(latitude, longitude)
        return _nll.project(self.trans, lat, lon)

    def to_latlon(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Latitude and longitude (degrees) of rectangular x, y (km)."""
        x, y = _points(x, y)
        return _nll.unproject(self.trans, x, y)


def as_projection(projection) -> Projection | None:
    """A :class:`Projection` from one, a TRANS string, or None."""
    if projection is None or isinstance(projection, Projection):
        return projection
    return Projection(str(projection))


class Source(NamedTuple):
    """The source (station) of a travel-time or angle grid, in km."""

    label: str
    x: float
    y: float
    z: float  # depth below sea level, negative above


def _root(path) -> Path:
    path = Path(path)
    if path.suffix in (".hdr", ".buf"):
        path = path.with_suffix("")
    return path


class Grid:
    """
    A NonLinLoc grid: values on a regular grid in km.

    Parameters
    ----------
    data
        Array of shape ``(nx, ny, nz)``: float32 or float64 values, or for
        ``ANGLE`` grids NonLinLoc's packed float32 angle words (see
        :meth:`angle_values`). The array is used as given (not copied).
    origin
        Coordinates (km) of node ``(0, 0, 0)``: x east, y north, z down.
    spacing
        Node spacing (km) along x, y and z.
    grid_type
        One of :data:`GRID_TYPES`: ``VELOCITY``, ``SLOW_LEN``, ``TIME``,
        ``TIME2D``, ``ANGLE``, ``ANGLE2D``, ``PROB_DENSITY``, ``MISFIT``...
        2D types (``TIME2D``, ``ANGLE2D``) have ``nx == 1``; their y axis is
        the epicentral distance from the source.
    projection
        :class:`Projection` (or TRANS string) of the rectangular
        coordinates, if known.
    source
        For time and angle grids, the source (station): label and x, y, z
        (km).
    phase
        Phase of a travel-time grid (``"P"`` or ``"S"``).
    angles
        Packed ``ANGLE``/``ANGLE2D`` grid on the same nodes as a time grid,
        used for take-off angles.
    """

    def __init__(
        self,
        data,
        origin,
        spacing,
        grid_type: str = "VELOCITY",
        *,
        projection=None,
        source=None,
        phase: str | None = None,
        angles: Grid | None = None,
    ):
        data = np.asanyarray(data)
        if data.ndim != 3:
            raise ValueError(f"grid data must be 3-dimensional, got shape {data.shape}")
        if data.dtype not in (np.float32, np.float64):
            raise ValueError(f"grid data must be float32 or float64, got {data.dtype}")
        if grid_type not in GRID_TYPES:
            raise ValueError(
                f"unknown grid type {grid_type!r}; expected one of {GRID_TYPES}"
            )
        if grid_type.startswith("ANGLE") and data.dtype != np.float32:
            raise ValueError("angle grids hold packed float32 words")
        self.data = data
        self.origin = tuple(float(v) for v in origin)
        self.spacing = tuple(float(v) for v in spacing)
        if len(self.origin) != 3 or len(self.spacing) != 3:
            raise ValueError("origin and spacing need 3 values")
        self.grid_type = grid_type
        self.projection = as_projection(projection)
        self.source = None if source is None else Source(*source)
        self.phase = phase
        if angles is not None and angles.shape != self.shape:
            raise ValueError("the angle grid must have the shape of the time grid")
        self.angles = angles

    def __repr__(self) -> str:
        src = f", source={self.source.label!r}" if self.source else ""
        return (
            f"Grid({self.grid_type}, shape={self.shape}, origin={self.origin}, "
            f"spacing={self.spacing}, dtype={self.data.dtype}{src})"
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        """Number of nodes along x, y and z."""
        return tuple(self.data.shape)

    @property
    def is_2d(self) -> bool:
        """True for 2D (distance-depth) travel-time and angle grids."""
        return self.grid_type.endswith("2D")

    @property
    def float_type(self) -> str:
        """``FLOAT`` or ``DOUBLE``: the element type of the ``.buf`` file."""
        return "DOUBLE" if self.data.dtype == np.float64 else "FLOAT"

    def coordinates(self, axis: int) -> np.ndarray:
        """Node coordinates (km) along ``axis`` (0: x, 1: y, 2: z)."""
        return self.origin[axis] + self.spacing[axis] * np.arange(self.shape[axis])

    def index(self, x, y, z) -> np.ndarray:
        """Fractional node indices ``(n, 3)`` of points (km)."""
        p = np.stack(
            np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, z))), -1
        )
        return (p - np.asarray(self.origin)) / np.asarray(self.spacing)

    def position(self, i, j, k) -> np.ndarray:
        """Coordinates ``(n, 3)`` (km) of (fractional) node indices."""
        idx = np.stack(
            np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (i, j, k))), -1
        )
        return np.asarray(self.origin) + idx * np.asarray(self.spacing)

    def interpolate(self, x, y, z) -> np.ndarray:
        """
        Trilinear interpolation at points (km; arrays or scalars); NaN
        outside the grid or next to NaN nodes. For 2D grids ``y`` is the
        distance from the source; see :meth:`travel_time` for times at
        points in space.
        """
        if self.grid_type.startswith("ANGLE"):
            raise ValueError(
                "angle grids are packed words; use angles() or travel_time()"
            )
        x, y, z = _points(x, y, z)
        return _nll.interpolate(
            self.data, list(self.origin), list(self.spacing), x, y, z
        )

    def interpolate_latlon(self, latitude, longitude, depth) -> np.ndarray:
        """
        :meth:`interpolate` at geographic points: degrees, depth km below
        sea level.
        """
        if self.projection is None:
            raise ValueError("the grid has no projection")
        x, y = self.projection.to_xy(latitude, longitude)
        return self.interpolate(x, y, depth)

    def travel_time(self, x, y, z, *, with_angles: bool = False):
        """
        Travel times (s) from the source to points (km), as NLLoc reads
        them: 2D grids by epicentral distance, NaN outside the grid or
        where a neighbouring node has no time. With ``with_angles`` returns
        a dict with ``time`` and, from :attr:`angles`, the take-off
        ``ray_azimuth`` and ``takeoff_angle`` (degrees from the downward
        vertical) and ``ray_quality`` (0-10) at the source, at the 0.1 deg
        resolution of the packed angle grid; missing angles
        (outside the grid, or at its edge nodes, which have none) are NaN
        with quality 0.
        """
        if not self.grid_type.startswith("TIME") or self.source is None:
            raise ValueError("travel_time needs a TIME or TIME2D grid with a source")
        if with_angles and self.angles is None:
            raise ValueError("the grid has no angle grid")
        x, y, z = _points(x, y, z)
        out = _nll.travel_times(
            self.data,
            list(self.origin),
            list(self.spacing),
            [self.source.x, self.source.y, self.source.z],
            x,
            y,
            z,
            mode="2D" if self.is_2d else "3D",
            angles=self.angles.data
            if with_angles and self.angles is not None
            else None,
        )
        return out if with_angles else out["time"]

    def angle_values(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Unpacked angles of an ``ANGLE``/``ANGLE2D`` grid: ``ray_azimuth``
        (degrees clockwise from north; in 2D grids a flag, -1 for rays
        leaving away from the station side), ``takeoff_angle`` (degrees
        from the downward vertical) and ``ray_quality`` (0-10). Edge nodes
        have no angles: NaN, quality 0.
        """
        if not self.grid_type.startswith("ANGLE"):
            raise ValueError("angle_values needs an ANGLE or ANGLE2D grid")
        return _nll.unpack_angles(self.data)

    @classmethod
    def from_angles(
        cls, ray_azimuth, takeoff_angle, ray_quality, origin, spacing, **kwargs
    ) -> Grid:
        """
        Packed ``ANGLE`` grid from unpacked angles (0.1 degree resolution;
        NaN angles are stored as NonLinLoc's null angles).
        """
        packed = _nll.pack_angles(
            np.asarray(ray_azimuth, dtype=np.float64),
            np.asarray(takeoff_angle, dtype=np.float64),
            np.asarray(ray_quality, dtype=np.int64),
        )
        kwargs.setdefault("grid_type", "ANGLE")
        return cls(packed, origin, spacing, **kwargs)

    def header(self) -> str:
        """The ``.hdr`` text of the grid."""
        src = None if self.source is None else tuple(self.source)
        return _nll.format_grid_header(
            list(self.shape),
            list(self.origin),
            list(self.spacing),
            self.grid_type,
            float_type=self.float_type,
            source=src,
            projection=None if self.projection is None else self.projection.trans,
        )

    def write(self, path) -> Path:
        """
        Write ``<root>.hdr`` and ``<root>.buf`` (little-endian float32 or
        float64 as the data). Returns the root path. An attached angle grid
        is not written; write it to its own root (NonLinLoc uses
        ``<root>.time`` and ``<root>.angle``).

        The two files are replaced as a pair: both are written to
        temporary files first, then the old files are moved aside and the
        new ones put in place; if any step fails, the old pair is restored
        (and an error raised), so a failed write never leaves a header of
        one grid with the values of another. Grids that memory-map the old
        files (e.g. the grid being written, read from ``root``) keep their
        values (on Windows this needs POSIX rename semantics: NTFS,
        Windows 10 1607 or later). Not guarded: a crash between the
        renames, which can leave the old files under temporary names, and
        concurrent writers to the same root (in threads or processes),
        whose files can mix; serialize writes to one root.
        """
        root = _root(path)
        data = np.ascontiguousarray(self.data, dtype=self.data.dtype.newbyteorder("<"))
        _replace_files(
            [
                (root.with_name(root.name + ".buf"), data.tofile),
                (root.with_name(root.name + ".hdr"), self.header().encode()),
            ]
        )
        return root


_TMP_COUNT = itertools.count()


def _temporary(path: Path, tag: str) -> Path:
    """A new name next to ``path``, unique in this process and call."""
    return path.with_name(f"{path.name}.{tag}{os.getpid()}-{next(_TMP_COUNT)}")


def _replace(path: Path, content) -> None:
    """:func:`_replace_files` of one file."""
    _replace_files([(path, content)])


def _replace_files(files) -> None:
    """
    Replace the files of ``(path, content)`` pairs as a group: write bytes,
    or call ``content(file)``, to a temporary file per path, then let Rust
    put them in place (``_aseis.nonlinloc.replace_files``: the old files
    are moved aside and deleted once the new ones are in, or put back on a
    failure). Rust's renames replace memory-mapped files on Windows too,
    where ``os.replace`` cannot, and maps of the old files stay valid.
    """
    temps = []
    try:
        for path, content in files:
            temps.append(_temporary(path, "tmp"))
            with open(temps[-1], "wb") as f:
                if isinstance(content, bytes):
                    f.write(content)
                else:
                    content(f)
    except BaseException:
        for tmp in temps:
            tmp.unlink(missing_ok=True)
        raise
    pairs = [(str(p), str(t)) for (p, _), t in zip(files, temps, strict=True)]
    _nll.replace_files(pairs)


def _points(*values) -> list[np.ndarray]:
    """
    Broadcast coordinates as flat float64 arrays, refusing more points than
    a grid has nodes before anything is allocated.
    """
    shape = np.broadcast_shapes(*(np.shape(v) for v in values))
    n = math.prod(shape)
    if n > MAX_POINTS:
        raise ValueError(f"{n} points is more than {MAX_POINTS}; split the call")
    return [
        np.ascontiguousarray(np.broadcast_to(v, shape), dtype=np.float64).reshape(-1)
        for v in values
    ]


def read_grid(path, *, mmap: bool = True, phase: str | None = None) -> Grid:
    """
    Read a NonLinLoc grid from ``<root>.hdr`` and ``<root>.buf``.

    With ``mmap`` the data is a read-only array memory-mapped from the
    ``.buf`` file (nothing is read until used; on Linux and macOS no file
    stays open, on Windows each map holds a file handle, so any number of
    grids can be mapped); otherwise it is read into memory. A mapped file
    can still be replaced by :meth:`Grid.write` or
    :func:`travel_time_grids`, but not truncated or overwritten in place
    (Windows refuses; elsewhere the map sees the new bytes, or faults if
    the file shrinks).
    Travel-time grids get a matching angle grid (``<root>`` with ``.time``
    replaced by ``.angle``) attached when one exists. ``phase`` labels a
    travel-time grid; by default it is taken from file names of the form
    ``<model>.<phase>.<station>.time``.

    Parameters
    ----------
    path : str or Path
        The ``.hdr`` or ``.buf`` file, or their root.
    mmap : bool, default True
        Memory-map the values instead of reading them into memory.
    phase : str, optional
        Phase of a travel-time grid; by default from the file name.

    Returns
    -------
    Grid
        The grid, with its angle grid attached if one exists.
    """
    root = _root(path)
    hdr = root.with_name(root.name + ".hdr")
    buf = root.with_name(root.name + ".buf")
    h = _nll.parse_grid_header(hdr.read_text())
    dtype = _DTYPES[h["float_type"]]
    shape = tuple(h["shape"])
    count = int(np.prod(shape))
    size = os.path.getsize(buf)
    if size < count * dtype.itemsize:
        raise ValueError(
            f"{buf} has {size} bytes; the header needs {count * dtype.itemsize}"
        )
    if mmap:
        data = _nll.map_grid(str(buf), list(shape), h["float_type"])
    else:
        data = np.fromfile(buf, dtype=dtype, count=count).reshape(shape)
    angles = None
    if h["grid_type"].startswith("TIME") and root.suffix == ".time":
        aroot = root.with_suffix(".angle")
        if aroot.with_name(aroot.name + ".hdr").exists():
            angles = read_grid(aroot, mmap=mmap)
    if phase is None and h["grid_type"].startswith(("TIME", "ANGLE")):
        parts = root.name.split(".")
        phase = parts[-3] if len(parts) >= 4 else None
    return Grid(
        data,
        h["origin"],
        h["spacing"],
        h["grid_type"],
        projection=h["projection"],
        source=h["source"],
        phase=phase,
        angles=angles,
    )


def write_grid(path, grid: Grid) -> Path:
    """
    Write a grid to ``<root>.hdr`` and ``<root>.buf`` (see :meth:`Grid.write`).

    Parameters
    ----------
    path : str or Path
        Root of the files (a ``.hdr`` or ``.buf`` suffix is removed).
    grid : Grid
        The grid to write.

    Returns
    -------
    Path
        The root.
    """
    return grid.write(path)
