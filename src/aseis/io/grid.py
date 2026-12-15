"""
NonLinLoc grid files: ``<root>.hdr`` (text header) and ``<root>.buf``
(values), every grid type (``VELOCITY``, ``SLOW_LEN``, ``TIME``, ``ANGLE``,
``PROB_DENSITY``, ...), as the xarray grids of `aseis.core.grid`.

`read_grid()` memory-maps the values, pairs a ``.time`` grid with the
``.angle`` grid next to it, and returns a DataArray (a Dataset with
``time`` and ``angles`` for a paired travel-time grid); `write_grid()`
replaces each file atomically, one after the other (a reader between them
can see a new header with an old buffer, or new times with old angles).
They are `aseis.core.grid.read_grid()` and
`aseis.core.grid.write_grid()` (see those for the details).
"""

from __future__ import annotations

from pathlib import Path

import xarray as xr

from aseis._aseis import common as _common
from aseis.core import grid as _grid
from aseis.io._format import Format
from aseis.io._source import Source, require_path

__all__ = ["grid_header", "read_grid", "write_grid"]

#: The NonLinLoc header of a grid (:func:`aseis.core.grid.grid_header`).
grid_header = _grid.grid_header


def read_grid(path, *, mmap: bool = True, phase: str | None = None):
    """
    Read a NonLinLoc grid as a DataArray, or a Dataset of times and angles.

    See `aseis.core.grid.read_grid()`.

    Parameters
    ----------
    path : str or os.PathLike
        The grid: ``<root>.hdr``, ``<root>.buf`` or the root.
    mmap : bool, default True
        Map the values instead of reading them.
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
    """
    return _grid.read_grid(
        require_path(path, "a NonLinLoc grid"), mmap=mmap, phase=phase
    )


def write_grid(grid: xr.DataArray | xr.Dataset, path) -> None:
    """
    Write a grid to ``<root>.hdr`` and ``<root>.buf``, each atomically.

    A Dataset of ``time`` and ``angles`` also writes the ``.angle`` grid. See
    `aseis.core.grid.write_grid()`.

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
    """
    _grid.write_grid(require_path(path, "a NonLinLoc grid"), grid)


def header_path(path: Path) -> Path:
    """The ``.hdr`` file of a grid path (either file or the root)."""
    if path.suffix in (".hdr", ".buf"):
        return path.with_suffix(".hdr")
    return path.with_name(path.name + ".hdr")


def _sniff(src: Source, kind: str | None) -> bool:
    if src.path is None:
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
