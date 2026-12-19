"""
NonLinLoc grid files: ``<root>.hdr`` (text header) and ``<root>.buf``
(values), every grid type (``VELOCITY``, ``SLOW_LEN``, ``TIME``, ``ANGLE``,
``PROB_DENSITY``, ...), as the xarray grids of `seis.core.grid`.

`read_grid()` memory-maps the values, pairs a ``.time`` grid with the
``.angle`` grid next to it, and returns a DataArray (a Dataset with
``time`` and ``angles`` for a paired travel-time grid); `write_grid()`
replaces each file atomically, one after the other (a reader between them
can see a new header with an old buffer, or new times with old angles).
Coordinates are metres (the headers' km converted) and values are SI
(``attrs["units"]``). The grid types whose files are in km (``VELOCITY``,
``SLOWNESS``, ``VEL2``, ``SLOW2``, ``DEPTH`` and ``LENGTH``) are converted,
which takes a copy instead of a map; the values of every other type are
the file's. ``PROB_DENSITY`` is the one type that is then not SI: NLLoc's
files hold a density per km³. Read a velocity model with
`seis.io.read_velocity_model()`, which gives ``vp`` and ``vs`` in m/s
whatever the model's grid type. The usual route is `seis.io.read_grid()`
and `seis.io.write_grid()`, which detect this format.
"""

from __future__ import annotations

from pathlib import Path

import xarray as xr

from seis._seis import common as _common
from seis.core import grid as _grid
from seis.io._format import Format
from seis.io._source import Source, require_path

__all__ = ["grid_header", "read_grid", "write_grid"]

#: The NonLinLoc header of a grid (`seis.core.grid.grid_header()`).
grid_header = _grid.grid_header


def read_grid(path, *, mmap: bool = True, phase: str | None = None):
    """
    Read a NonLinLoc grid as a DataArray, or a Dataset of times and angles.

    A travel-time grid ``<root>.time`` with an angle grid ``<root>.angle``
    next to it is returned as a Dataset with ``time`` and (packed)
    ``angles``. Coordinates, spacings and the source are in metres, and
    the values are SI (``attrs["units"]``): the grid types whose files are
    in km (``VELOCITY`` km/s, ``SLOWNESS`` s/km, ``VEL2``, ``SLOW2``,
    ``DEPTH`` and ``LENGTH``) are converted as they are read, a copy in the
    file's float type; every other type is the file's values, which for
    ``PROB_DENSITY`` are densities per km³. The ``.buf`` file must be
    little-endian, as NonLinLoc writes it on every platform seis supports.

    Parameters
    ----------
    path : str or os.PathLike
        The grid: ``<root>.hdr``, ``<root>.buf`` or the root.
    mmap : bool, default True
        Memory-map the values: a read-only array mapped from the ``.buf``
        file (nothing is read until used; on Linux and macOS no file stays
        open, on Windows each map holds a file handle). A mapped file can
        still be replaced by `write_grid()`, but not truncated or overwritten
        in place. Otherwise the values are read into memory, as are the
        values converted to SI.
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

    Values are SI (``attrs["units"]``) and written in their float type
    (float32 as ``FLOAT``, float64 as ``DOUBLE``), streamed without a copy;
    the grid types whose files are in km (``VELOCITY`` km/s, ``SLOWNESS``
    s/km, ``VEL2``, ``SLOW2``, ``DEPTH`` and ``LENGTH``) are converted to
    the file's units first, a copy, and are refused if ``attrs["units"]``
    names another unit. Coordinates are metres, the header holds the files'
    km.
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
        If the grid fails `seis.core.grid.check_grid()`, a Dataset with
        angles is written to a root that does not end in ``.time``, or the
        projection has no NonLinLoc ``TRANSFORM`` form.
    """
    _grid._write_grid(grid, require_path(path, "a NonLinLoc grid"))


def _header_path(path: Path) -> Path:
    """The ``.hdr`` file of a grid path (either file or the root)."""
    if path.suffix in (".hdr", ".buf"):
        return path.with_suffix(".hdr")
    return path.with_name(path.name + ".hdr")


def _sniff(src: Source, kind: str | None) -> bool:
    if src.path is None or not src.path.name:  # (no grid is named "." or "/")
        return False
    hdr = _header_path(src.path)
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


_FORMATS = (
    Format(
        name="nonlinloc.grid",
        module="seis.io.grid",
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
