"""
Files: one place to read and write every kind of data aseis uses.

Two layers:

- **Kind-level functions** return one type per kind of data, whatever the
  file format, so every program takes what any of them reads:
  :func:`read_stations` (a channel table), :func:`read_events`
  (:class:`aseis.core.EventTables`), :func:`read_picks` (the picks
  table), :func:`read_differential_times` (the differential time table),
  :func:`read_velocity_model` (an :class:`xarray.Dataset`, a 1D or a 3D
  model) and :func:`read_grid` (an
  :class:`xarray.DataArray` or Dataset), with a ``write_<kind>`` for each
  but picks. :func:`read_inventory` is ``aseis.read_inventory``.
- **Format modules** read and write each format losslessly:
  :mod:`aseis.io.table` (CSV, Parquet), :mod:`aseis.io.xarray` (NetCDF,
  zarr), :mod:`aseis.io.stationxml` and :mod:`aseis.io.grid` (NonLinLoc
  grid files).

:func:`formats` lists the formats; :func:`detect_format` names the format
of a file. A function's return type never depends on a keyword: where a
kind has two types (grids), the file decides.

Sources. A reader's ``source`` is a path (``str`` or :class:`os.PathLike`;
a ``str`` is always a path), ``bytes``, or a binary or text file object;
literal text goes through ``text=``. gzip, bz2, xz and zstd content is
recognized by its first bytes and decompressed. Text is decoded in Rust,
the same on every platform: UTF-8 with invalid bytes replaced by U+FFFD, a
leading byte order mark dropped, and ``\\n``, ``\\r\\n`` and lone ``\\r``
line endings all read as line ends (the locale's encoding is never used).

Formats. ``format=`` takes a format's name or alias, case-insensitive. Without
it, the format is the one the file's extension names (after a compression
suffix), else the one whose own parser recognizes the start of the content;
:class:`FormatError` (a ``ValueError``) if none or several do. For events,
picks and stations, ObsPy's formats are read and written by their names
(``format="NORDIC"``) and content no aseis format recognizes is tried with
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
Dataset, read by :func:`as_velocity_model` (with
:func:`read_velocity_model`, its formats detected as above, without
options: a model that needs one, such as a CRH file's Vp/Vs, is read
with :func:`read_velocity_model` first). The program formats of velocity
models (Hypoinverse CRH, GrowClust, NonLinLoc ``LAYER`` statements and
model grids, hypoDD.inp) are read by each program's own parser.

Event ids. Formats whose event ids are integers (HypoDD's and
GrowClust's) never number events when written: :func:`number_events`
numbers the events of tables first and returns the mapping.

NetCDF 4 (HDF5) and zarr need the optional extra ``pip install
'aseis[io]'`` (h5netcdf, h5py and zarr); NetCDF 3 needs nothing more.
"""

from aseis.inventory import read_inventory
from aseis.io._api import (
    as_velocity_model,
    detect_format,
    read_differential_times,
    read_events,
    read_grid,
    read_picks,
    read_stations,
    read_velocity_model,
    write_differential_times,
    write_events,
    write_grid,
    write_stations,
    write_velocity_model,
)
from aseis.io._format import KINDS, FormatError
from aseis.io._ids import number_events
from aseis.io._registry import formats

__all__ = [
    "KINDS",
    "FormatError",
    "as_velocity_model",
    "detect_format",
    "formats",
    "number_events",
    "read_differential_times",
    "read_events",
    "read_grid",
    "read_inventory",
    "read_picks",
    "read_stations",
    "read_velocity_model",
    "write_differential_times",
    "write_events",
    "write_grid",
    "write_stations",
    "write_velocity_model",
]
