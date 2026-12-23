"""
Files: one place to read and write every kind of data seis uses.

Two layers:

- **Kind-level functions** return one type per kind of data, whatever the
  file format, so every program takes what any of them reads:
  `read_stations()` (a channel table), `read_events()`
  (`seis.core.EventTables`, whose ``picks`` is the picks table),
  `read_differential_times()` (the differential time table),
  `read_velocity_model()` (a table of layers for a 1D model, a
  `seis.Spool` of ``vp`` and ``vs`` for a 3D one) and `read_grid()` (a
  `seis.Spool`), with a ``write_<kind>`` for each.
  Inventories are read by ``seis.read_inventory``. Green's-function
  stores (`seis.greens.Store`) are zarr stores: `read_greens()` and
  `write_greens()`.
- **Format modules** read and write each format losslessly:
  `seis.io.table` (CSV, Parquet), `seis.io.stationxml`, `seis.io.quakeml`
  (QuakeML as frozen ObsPy catalogs) and `seis.io.grid` (NonLinLoc grid
  files). NetCDF and zarr hold a grid whole, so they have no functions of
  their own.

`formats()` lists the formats; `detect_format()` names the format
of a file. A function's return type never depends on a keyword: where a
kind has two types (velocity models), the file decides.

Sources. A reader's ``source`` is a path (``str`` or `os.PathLike`;
a ``str`` is always a path), ``bytes``, or a binary or text file object;
literal text goes through ``text=``. gzip, bz2, xz and zstd content is
recognized by its first bytes and decompressed. Text is decoded in Rust,
the same on every platform: UTF-8 with invalid bytes replaced by U+FFFD, a
leading byte order mark dropped, and ``\\n``, ``\\r\\n`` and lone ``\\r``
line endings all read as line ends (the locale's encoding is never used).

Formats. ``format=`` takes a format's name or alias, case-insensitive. Without
it, the format is the one the file's extension names (after a compression
suffix), else the one whose own parser recognizes the start of the content;
`seis.exceptions.FormatError` (a ``ValueError``) if none or several do. For events
and stations, ObsPy's formats are read and written by their names
(``format="NORDIC"``) and content no seis format recognizes is tried with
ObsPy.

Writers. A writer's ``path`` is a path, written atomically (a temporary
file next to it renamed over it: readers see the old file or the new one,
and a failed write leaves the old file; a zarr store, a directory, is
written whole under a temporary name and never replaces an existing one;
a NonLinLoc grid's files are each replaced atomically, one after the
other), compressed by a ``.gz``,
``.bz2``, ``.xz`` or ``.zst`` suffix (not NetCDF, zarr or grid files),
or a binary file object (not NetCDF, zarr or grid files). Text is written as
UTF-8 bytes with ``\\n`` line endings on every platform. Writers return
None. ``format=`` defaults to the format the extension names.

Programs. Every program's ``velocity_model`` takes a path as well as a
model, read by `as_velocity_model()` (with
`read_velocity_model()`, its formats detected as above, without
options: a model that needs one, such as a CRH file's Vp/Vs, is read
with `read_velocity_model()` first). The program formats of velocity
models (Hypoinverse CRH, GrowClust, NonLinLoc ``LAYER`` statements and
model grids, hypoDD.inp) are read by each program's own parser.

A program's own files are read and written by its ``io`` module
(``seis.locate.hypoinverse.io``, ``seis.locate.nonlinloc.io``,
``seis.locate.growclust.io``, ``seis.locate.hypodd.io``,
``seis.source.hash.io``), with this module's sources and destinations.

Event ids. Formats whose event ids are integers (HypoDD's and
GrowClust's) never number events when written: `number_events()`
numbers the events of tables first and returns the mapping.

NetCDF 4 (HDF5) and zarr need the optional extra ``pip install
'seis[io]'`` (h5netcdf, h5py and zarr); NetCDF 3 needs nothing more.
"""

from typing import TYPE_CHECKING

from seis import _lazy
from seis.io._api import (
    as_velocity_model,
    detect_format,
    read_differential_times,
    read_events,
    read_grid,
    read_stations,
    read_velocity_model,
    write_differential_times,
    write_events,
    write_grid,
    write_stations,
    write_velocity_model,
)
from seis.io._format import KINDS
from seis.io._ids import number_events
from seis.io._registry import formats

if TYPE_CHECKING:  # the lazy names below, for type checkers
    from seis.greens._io import read_greens as read_greens
    from seis.greens._io import write_greens as write_greens

# (Imported on first access: seis.greens needs ObsPy, the rest of this does not.)
__getattr__, __dir__ = _lazy.attributes(
    __name__,
    globals(),
    names={"read_greens": "seis.greens._io", "write_greens": "seis.greens._io"},
)

__all__ = [
    "KINDS",
    "as_velocity_model",
    "detect_format",
    "formats",
    "number_events",
    "read_differential_times",
    "read_events",
    "read_greens",
    "read_grid",
    "read_stations",
    "read_velocity_model",
    "write_differential_times",
    "write_events",
    "write_greens",
    "write_grid",
    "write_stations",
    "write_velocity_model",
]
