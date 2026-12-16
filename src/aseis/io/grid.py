"""
NonLinLoc grid files: ``<root>.hdr`` (text header) and ``<root>.buf``
(values), every grid type (``VELOCITY``, ``SLOW_LEN``, ``TIME``, ``ANGLE``,
``PROB_DENSITY``, ...), as the xarray grids of `aseis.core.grid`.

`read_grid()` memory-maps the values, pairs a ``.time`` grid with the
``.angle`` grid next to it, and returns a DataArray (a Dataset with
``time`` and ``angles`` for a paired travel-time grid); `write_grid()`
replaces each file atomically, one after the other (a reader between them
can see a new header with an old buffer, or new times with old angles).
Coordinates are metres (the headers' km converted). The values are the
one exception to aseis's SI units: they stay as the file holds them, in
the units of the grid type (``attrs["units"]``: ``TIME`` s, ``VELOCITY``
km/s, ``SLOWNESS`` s/km, ...), so that they can be memory-mapped without
a copy; read a velocity model with `aseis.io.read_velocity_model()`,
which returns m/s. The usual route is
`aseis.io.read_grid()` and `aseis.io.write_grid()`, which detect this
format.
"""

from __future__ import annotations

from pathlib import Path

import xarray as xr

from aseis._aseis import common as _common
from aseis.core import grid as _grid
from aseis.io._format import Format
from aseis.io._source import Source, require_path

__all__ = ["grid_header", "read_grid", "write_grid"]

#: The NonLinLoc header of a grid (`aseis.core.grid.grid_header()`).
grid_header = _grid.grid_header


def read_grid(path, *, mmap: bool = True, phase: str | None = None):
    """
    Read a NonLinLoc grid as a DataArray, or a Dataset of times and angles.

    A travel-time grid ``<root>.time`` with an angle grid ``<root>.angle``
    next to it is returned as a Dataset with ``time`` and (packed)
    ``angles``. Coordinates, spacings and the source are in metres; the
    values are the file's, in the units of the grid type
    (``attrs["units"]``; e.g. km/s for ``VELOCITY``), as they are mapped
    without a copy.

    Parameters
    ----------
    path : str or os.PathLike
        The grid: ``<root>.hdr``, ``<root>.buf`` or the root.
    mmap : bool, default True
        Memory-map the values: a read-only array mapped from the ``.buf``
        file (nothing is read until used; on Linux and macOS no file stays
        open, on Windows each map holds a file handle). A mapped file can
        still be replaced by `write_grid()`, but not truncated or overwritten
        in place. Otherwise the values are read into memory.
    phase : str, optional
        Labels time and angle grids; by default taken from names like
        ``<model>.<phase>.<station>.time``.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        A DataArray, or a Dataset with ``time`` and ``angles`` for a
        travel-time grid with its angle grid next to it.

    Raises
    ------
    TypeError
        If ``path`` is not a path.
    ValueError
        If the ``.buf`` file is shorter than the header says, a 2D grid has
        more than one x node, or an angle grid is not on the nodes of its time
        grid.
    """
    return _grid._read_grid(
        require_path(path, "a NonLinLoc grid"), mmap=mmap, phase=phase
    )


def write_grid(grid: xr.DataArray | xr.Dataset, path) -> None:
    """
    Write a grid to ``<root>.hdr`` and ``<root>.buf``, each atomically.

    Values are written as they are stored (float32 as ``FLOAT``, float64 as
    ``DOUBLE``), streamed without a copy, so they must be in the units of
    the grid type (``attrs["units"]``; e.g. km/s for ``VELOCITY``);
    coordinates are metres, the header holds the files' km.
    Each file is written to a temporary file and renamed over the old one,
    so a grid read from ``path`` (memory-mapped) can be written back to it
    (on Windows this needs POSIX rename semantics: NTFS, Windows 10 1607 or
    later). A Dataset of ``time`` and ``angles`` is written to a root ending
    in ``.time`` and to the ``.angle`` root next to it; a time grid written
    without angles to a ``.time`` root removes the angle files there. The
    projection must have a NonLinLoc ``TRANSFORM`` form.

    Parameters
    ----------
    grid : xarray.DataArray or xarray.Dataset
        The grid, or a Dataset of ``time`` and ``angles``.
    path : str or os.PathLike
        Either file or the root.

    Raises
    ------
    TypeError
        If ``path`` is not a path.
    ValueError
        If the grid fails `aseis.core.grid.check_grid()`, a Dataset with
        angles is written to a root that does not end in ``.time``, or the
        projection has no NonLinLoc ``TRANSFORM`` form.
    """
    _grid._write_grid(grid, require_path(path, "a NonLinLoc grid"))


def header_path(path: Path) -> Path:
    """The ``.hdr`` file of a grid path (either file or the root)."""
    if path.suffix in (".hdr", ".buf"):
        return path.with_suffix(".hdr")
    return path.with_name(path.name + ".hdr")


def _sniff(src: Source, kind: str | None) -> bool:
    if src.path is None or not src.path.name:  # (no grid is named "." or "/")
        return False
    hdr = header_path(src.path)
    try:
        _grid._common.parse_grid_header(_common.read_text(hdr))
    except (OSError, ValueError):
        return False
    return True


def _read(src: Source, kind: str, mmap: bool = True, phase: str | None = None):
    path = src.require_path("a NonLinLoc grid")
    return read_grid(path, mmap=mmap, phase=phase)


def _write(data, dest, kind: str) -> None:
    write_grid(data, dest)


FORMATS = (
    Format(
        name="nonlinloc.grid",
        module="aseis.io.grid",
        description="NonLinLoc grid files <root>.hdr and <root>.buf",
        reads=("grid",),
        writes=("grid",),
        read=_read,
        write=_write,
        sniff=_sniff,
        extensions=(".hdr", ".buf"),
        aliases=("nlloc_grid",),
        read_options=("mmap", "phase"),
    ),
)
