"""The kind-level readers and writers of :mod:`aseis.io`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import xarray as xr

from aseis.core.params import reject_unknown
from aseis.core.tables import EventTables
from aseis.io import _obspy, _registry
from aseis.io._format import Format, FormatError
from aseis.io._source import Source, is_path, open_source, suffix
from aseis.io.grid import header_path

#: Kinds that content no aseis format recognizes is tried with ObsPy for.
_OBSPY_KINDS = ("events", "picks", "stations")


def _source(source, text) -> Source:
    """The source of a reader. A NonLinLoc grid path with its ``.hdr`` next
    to it (the root, which is no file, or either file) is kept as the path
    alone: a ``.buf`` holds raw samples, which may start like compressed
    data."""
    if text is None and is_path(source):
        path = Path(source)
        if (not path.exists() or path.suffix in (".hdr", ".buf")) and header_path(
            path
        ).exists():
            return Source(str(path), path=path, extension=suffix(path.name))
    return open_source(source, text=text)


def _read(kind: str, function: str, source, format, text, options: dict):
    fmt = None if format is None else _registry.resolve(format, kind, "read")
    if fmt is not None:
        _registry.check_options(fmt, options, "read", function)
    src = _source(source, text)
    if fmt is None:
        try:
            fmt = _registry.detect(src, kind)
        except FormatError as e:
            if kind not in _OBSPY_KINDS:
                raise
            reject_unknown(function, options)
            try:
                return _obspy.detected(src, kind)
            except (TypeError, ValueError) as obspy_error:
                raise FormatError(
                    f"{e}; ObsPy did not read it either ({obspy_error})"
                ) from obspy_error
        _registry.check_options(fmt, options, "read", function)
    return fmt.read(src, kind, **options)


def _write(kind: str, function: str, data, path, format, options: dict) -> None:
    if format is None:
        extension = suffix(str(Path(path))) if is_path(path) else ""
        named = _registry.by_extension(extension, kind, "write") if extension else []
        if len(named) != 1:
            names = [f.name for f in _registry.FORMATS if kind in f.writes]
            raise FormatError(
                f"cannot tell the format to write {kind} in from {path!r}; pass "
                f"format= one of {names}"
            )
        fmt: Format = named[0]
    else:
        fmt = _registry.resolve(format, kind, "write")
    _registry.check_options(fmt, options, "write", function)
    assert fmt.write is not None  # (resolve and by_extension give writers)
    fmt.write(data, path, kind, **options)


# ------------------------------------------------------------------ readers


def read_stations(source=None, format=None, *, text=None, **options) -> pd.DataFrame:
    """
    Read stations as a channel table (:func:`aseis.core.stations.channel_table`:
    network, station, location, channel, latitude, longitude, elevation
    and depth in m), which every program takes as ``stations``.

    Formats: ``csv``, ``parquet`` and ``stationxml``, and ObsPy's inventory
    formats by name (``format="STATIONTXT"``, ...); content no aseis format
    recognizes is read by ObsPy if it can.

    ``source`` is a path, ``bytes`` or a file object (compressed or not),
    or literal text through ``text=``; ``format`` names the format
    (:func:`aseis.io.formats`), detected from the extension and then the
    content when omitted; ``options`` are the format's own keywords (see
    :mod:`aseis.io`).

    Examples
    --------
    >>> import aseis.io as aio
    >>> stations = aio.read_stations("stations.xml")  # doctest: +SKIP
    """
    return _read("stations", "read_stations", source, format, text, options)


def read_events(source=None, format=None, *, text=None, **options) -> EventTables:
    """
    Read events as :class:`aseis.core.EventTables` (events, origins, picks,
    arrivals, amplitudes, focal mechanisms, magnitudes), which every
    program takes as its catalog. Events without an origin are kept.

    Formats: ``quakeml``, and ObsPy's event formats by name
    (``format="NORDIC"``, ...); content no aseis format recognizes is read
    by ObsPy if it can. For an ObsPy or pydantic catalog, convert the
    tables with :func:`aseis.core.to_obspy` or :func:`aseis.core.to_pydantic`.

    ``source`` is a path, ``bytes`` or a file object (compressed or not),
    or literal text through ``text=``; ``format`` names the format
    (:func:`aseis.io.formats`), detected from the extension and then the
    content when omitted; ``options`` are the format's own keywords (see
    :mod:`aseis.io`).

    Examples
    --------
    >>> import aseis.io as aio
    >>> tables = aio.read_events("catalog.xml")  # doctest: +SKIP
    >>> tables.origins  # doctest: +SKIP
    """
    return _read("events", "read_events", source, format, text, options)


def read_picks(source=None, format=None, *, text=None, **options) -> pd.DataFrame:
    """
    Read the picks of an event file: the ``picks`` table of
    :func:`read_events`'s tables (the same formats), for programs that
    take picks alone.

    ``source`` is a path, ``bytes`` or a file object (compressed or not),
    or literal text through ``text=``; ``format`` names the format
    (:func:`aseis.io.formats`), detected from the extension and then the
    content when omitted; ``options`` are the format's own keywords (see
    :mod:`aseis.io`).
    """
    return _read("picks", "read_picks", source, format, text, options)


def read_differential_times(
    source=None, format=None, *, text=None, **options
) -> pd.DataFrame:
    """
    Read differential times as the table of
    :func:`aseis.core.relative.check_differential_times` (event ids as
    text, network, station, phase P or S, dt in s, weight, cc, kind), which
    the relative relocation programs take as ``differential_times``.

    Formats: ``csv`` and ``parquet``.

    ``source`` is a path, ``bytes`` or a file object (compressed or not),
    or literal text through ``text=``; ``format`` names the format
    (:func:`aseis.io.formats`), detected from the extension and then the
    content when omitted; ``options`` are the format's own keywords (see
    :mod:`aseis.io`).
    """
    return _read(
        "differential_times", "read_differential_times", source, format, text, options
    )


def read_velocity_model(
    source=None, format=None, *, text=None, **options
) -> xr.Dataset:
    """
    Read a velocity model, an :class:`xarray.Dataset`
    (:mod:`aseis.core.velocity`): a 1D model
    (:func:`aseis.core.velocity.layered_model`) from a table (``csv``,
    ``parquet``: one row per layer, ``depth`` of its top in km, ``vp`` and
    ``vs`` in km/s), and whatever model a ``netcdf`` file or ``zarr`` store
    holds: a 1D model, read and checked, or a 3D model with ``vp`` (and
    ``vs``) grids (:func:`aseis.core.velocity.velocity_grid`), opened lazily
    (values load when first used; the variables, dimensions and projection
    are checked on reading, the values by
    :func:`aseis.core.velocity.check_velocity_grid`). Whether it is 1D or
    3D depends on the file, never on a keyword.

    ``source`` is a path, ``bytes`` or a file object (compressed or not),
    or literal text through ``text=``; ``format`` names the format
    (:func:`aseis.io.formats`), detected from the extension and then the
    content when omitted; ``options`` are the format's own keywords (see
    :mod:`aseis.io`).

    Examples
    --------
    >>> import aseis.io as aio
    >>> model = aio.read_velocity_model("model.csv")  # doctest: +SKIP
    >>> model_3d = aio.read_velocity_model("model.nc")  # doctest: +SKIP
    """
    return _read("velocity_model", "read_velocity_model", source, format, text, options)


def read_grid(source, format=None, **options) -> xr.DataArray | xr.Dataset:
    """
    Read a grid (:mod:`aseis.core.grid`): a DataArray, or a Dataset for a
    file of several grids (a travel-time grid with its take-off angles, a
    NetCDF file of several variables). Which of the two depends on the
    file, never on a keyword.

    Formats: ``nonlinloc.grid`` (``<root>.hdr`` and ``<root>.buf``;
    ``source`` names either file or the root; options ``mmap`` and
    ``phase``, see :func:`aseis.io.grid.read_grid`), ``netcdf`` (option
    ``engine``) and ``zarr``, the last two opened lazily (see
    :mod:`aseis.io.xarray`).
    """
    return _read("grid", "read_grid", source, format, None, options)


def detect_format(source=None, kind: str | None = None, *, text=None) -> str:
    """
    The name of the format of ``source`` (or ``text=``) for reading
    ``kind`` (any kind when None), detected as the readers detect it: by
    the file extension, then by the content. :class:`aseis.io.FormatError`
    if no format, or several, are recognized. Content left to ObsPy is not
    named here (the readers try ObsPy after this fails).

    Examples
    --------
    >>> import aseis.io as aio
    >>> aio.detect_format(b"network,station,latitude,longitude,elevation\\n")
    'csv'
    """
    _registry.check_kind(kind)
    return _registry.detect(_source(source, text), kind).name


# ------------------------------------------------------------------ writers


def write_stations(stations, path, format=None, **options) -> None:
    """
    Write stations (an ObsPy or aseis Inventory, or a station or channel
    table) as ``csv``, ``parquet`` (the channel table) or ``stationxml``,
    or as an ObsPy inventory format by name.

    ``path`` is a path, written atomically (compressed by a ``.gz``,
    ``.bz2``, ``.xz`` or ``.zst`` suffix for text formats), or a binary
    file object for text and Parquet formats; text is UTF-8 with ``\\n``
    line endings on every platform. ``format`` names the format, taken
    from the extension of ``path`` when omitted (see :mod:`aseis.io`).
    """
    _write("stations", "write_stations", stations, path, format, options)


def write_events(catalog, path, format=None, **options) -> None:
    """
    Write events (event tables, an ObsPy or an obsplus pydantic catalog)
    as ``quakeml``, or as an ObsPy event format by name.

    ``path`` is a path, written atomically (compressed by a ``.gz``,
    ``.bz2``, ``.xz`` or ``.zst`` suffix for text formats), or a binary
    file object for text and Parquet formats; text is UTF-8 with ``\\n``
    line endings on every platform. ``format`` names the format, taken
    from the extension of ``path`` when omitted (see :mod:`aseis.io`).
    """
    _write("events", "write_events", catalog, path, format, options)


def write_differential_times(differential_times, path, format=None, **options) -> None:
    """
    Write differential times (checked with
    :func:`aseis.core.relative.check_differential_times`) as ``csv`` or
    ``parquet``.

    ``path`` is a path, written atomically (compressed by a ``.gz``,
    ``.bz2``, ``.xz`` or ``.zst`` suffix for text formats), or a binary
    file object for text and Parquet formats; text is UTF-8 with ``\\n``
    line endings on every platform. ``format`` names the format, taken
    from the extension of ``path`` when omitted (see :mod:`aseis.io`).
    """
    _write(
        "differential_times",
        "write_differential_times",
        differential_times,
        path,
        format,
        options,
    )


def write_velocity_model(model, path, format=None, **options) -> None:
    """
    Write a velocity model (an :class:`xarray.Dataset` that
    :func:`aseis.core.velocity.check_velocity_model` accepts): a 1D model
    as ``csv``, ``parquet``, ``netcdf`` or ``zarr``, a 3D model as
    ``netcdf`` or ``zarr`` (a new store: ``FileExistsError`` if ``path``
    exists).

    ``path`` is a path, written atomically (compressed by a ``.gz``,
    ``.bz2``, ``.xz`` or ``.zst`` suffix for text formats), or a binary
    file object for text and Parquet formats; text is UTF-8 with ``\\n``
    line endings on every platform. ``format`` names the format, taken
    from the extension of ``path`` when omitted (see :mod:`aseis.io`).
    """
    _write("velocity_model", "write_velocity_model", model, path, format, options)


def write_grid(grid, path, format=None, **options) -> None:
    """
    Write a grid (DataArray) or a Dataset of grids as ``nonlinloc.grid``
    (``<root>.hdr`` and ``<root>.buf``, each replaced atomically),
    ``netcdf`` or ``zarr`` (a new store: ``FileExistsError`` if ``path``
    exists).

    ``path`` is a path, written atomically (compressed by a ``.gz``,
    ``.bz2``, ``.xz`` or ``.zst`` suffix for text formats), or a binary
    file object for text and Parquet formats; text is UTF-8 with ``\\n``
    line endings on every platform. ``format`` names the format, taken
    from the extension of ``path`` when omitted (see :mod:`aseis.io`).
    """
    _write("grid", "write_grid", grid, path, format, options)
