"""
Files: one place to read and write every kind of data seis uses.

One type per kind of data, whatever the file format, so that every program takes
what any reader returns: `read_stations()` (a channel table), `read_events()`
(`seis.core.EventTables`), `read_differential_times()` (a table),
`read_velocity_model()` (a table of layers for a 1D model, a `seis.Spool` of
``vp`` and ``vs`` for a 3D one: the file decides), `read_grid()` (a `seis.Spool`)
and `read_greens()` (a `seis.greens.Store`), with a ``write_<kind>`` for each.
``seis.spool`` reads waveforms and ``seis.read_inventory`` inventories with
their responses. `seis.io.quakeml.read_quakeml()` reads QuakeML as an ObsPy
catalog.

Sources. A reader's ``path`` is a path (``str`` or `os.PathLike`;
a ``str`` is always a path), ``bytes``, or a binary or text file object;
literal text goes through ``text=``. gzip, bz2, xz and zstd content is
recognized by its first bytes and decompressed. Text is decoded in Rust,
the same on every platform: UTF-8 with invalid bytes replaced by U+FFFD, a
leading byte order mark dropped, and ``\n``, ``\r\n`` and lone ``\r``
line endings all read as line ends (the locale's encoding is never used).

Formats. ``file_format`` takes a format's name or alias (`formats()`),
case-insensitive. Without it, the format is the one the file's extension names
(after a compression suffix), else the one whose own parser recognizes the start
of the content (`detect_format()`); `seis.exceptions.FormatError` (a
``ValueError``) if none or several do. For events and stations, ObsPy's formats
are read and written by their names (``"NORDIC"``) and content no seis format
recognizes is tried with ObsPy.

Writers. A writer's ``path`` is a path, written atomically (a temporary
file next to it renamed over it: readers see the old file or the new one,
and a failed write leaves the old file; a zarr store, a directory, is
written whole under a temporary name and never replaces an existing one;
a NonLinLoc grid's files are each replaced atomically, one after the
other), compressed by a ``.gz``,
``.bz2``, ``.xz`` or ``.zst`` suffix (not NetCDF, zarr or grid files),
or a binary file object (not NetCDF, zarr or grid files). Text is written as
UTF-8 bytes with ``\n`` line endings on every platform. Writers return
None. ``file_format`` defaults to the format the extension names.

Programs. Every program's ``catalog`` and ``stations`` take a path too, which
`read_events()` and `read_stations()` read.
Every program's ``velocity_model`` takes a path as well as a model.
A file that needs an option (a CRH file's Vp/Vs, the ``gradient_step`` of a
model with gradients) is read with `read_velocity_model()` first. Its depths
are below sea level then, those of a CRH file too.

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
from seis.io._api import as_velocity_model as as_velocity_model  # (the programs')
from seis.io._api import (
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
from seis.io._ids import number_events
from seis.io._registry import formats

if TYPE_CHECKING:  # the lazy names below, for type checkers
    from seis.greens._io import read_greens as read_greens
    from seis.greens._io import write_greens as write_greens

# (Imported on first access, as the rest of this does not need seis.greens.)
__getattr__, __dir__ = _lazy.attributes(
    __name__,
    globals(),
    names={"read_greens": "seis.greens._io", "write_greens": "seis.greens._io"},
)

__all__ = [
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
