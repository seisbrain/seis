"""
NonLinLoc grid files: ``<root>.hdr`` (text header) and ``<root>.buf``
(values), every grid type (``VELOCITY``, ``SLOW_LEN``, ``TIME``, ``ANGLE``,
``PROB_DENSITY``, ...), as the grids of `seis.core.grid`.

The values are memory-mapped, into a spool of the grid and of the ``.angle``
grid next to a ``.time`` grid; each file is replaced atomically, one after the
other (a reader between them can see a new header with an old buffer, or new
times with old angles).
Coordinates are metres (the headers' km converted) and values are SI
(the attr ``data_units``). The grid types whose files are in km (``VELOCITY``,
``SLOWNESS``, ``VEL2``, ``SLOW2``, ``DEPTH`` and ``LENGTH``) are converted,
which takes a copy instead of a map; the values of every other type are
the file's. ``PROB_DENSITY`` is the one type that is then not SI: NLLoc's
files hold a density per km³. `seis.io.read_velocity_model()` gives a
`seis.GridModel` in m/s whatever the model's grid type.
"""

from __future__ import annotations

from pathlib import Path

from seis._patch import Spool
from seis._seis import common as _common
from seis.core import grid as _grid
from seis.io._format import Format
from seis.io._source import Source, require_path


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


def _read(src: Source, kind: str, phase: str | None = None) -> Spool:
    return _grid._read_grid(src.require_path("a NonLinLoc grid"), phase=phase)


def _write(data, dest, kind: str) -> None:
    _grid._write_grid(data, require_path(dest, "a NonLinLoc grid"))


_FORMATS = (
    Format(
        name="nonlinloc.grid",
        description="NonLinLoc grid files <root>.hdr and <root>.buf",
        reads=("grid",),
        writes=("grid",),
        read=_read,
        write=_write,
        sniff=_sniff,
        extensions=(".hdr", ".buf"),
        aliases=("nlloc_grid",),
        read_options=("phase",),
    ),
)
