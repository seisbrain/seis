"""The kind-level readers and writers of `seis.io`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from seis._patch import Spool
from seis.core._keys import is_path
from seis.core.earth import (
    GradientModel,
    GridModel,
    LayeredModel,
    SectionModel,
    to_model,
)
from seis.core.stations import channel_table
from seis.core.tables import EventTables, to_tables
from seis.core.velocity import old_form, require_1d
from seis.exceptions import FormatError
from seis.io import _obspy, _registry
from seis.io._grid import _header_path
from seis.io._models import model_roots
from seis.io._source import Source, open_source, suffix

#: What makes the shared type of what a file has.
_SHARED: dict[str, Callable] = {
    "events": to_tables,
    "stations": channel_table,
    "velocity_model": to_model,
}
#: The kinds that ObsPy reads too.
_OBSPY = ("events", "stations")


def _source(source, text) -> Source:
    """The source of a reader. A NonLinLoc grid path with its ``.hdr`` next
    to it (the root, which is no file, or either file), or the ``<root>`` of
    ``<root>.P.mod`` and ``<root>.S.mod`` model grids, is kept as the path
    alone: a ``.buf`` holds raw samples, which may start like compressed
    data."""
    if text is None and is_path(source):
        path = Path(source)
        grid = (not path.exists() or path.suffix in (".hdr", ".buf")) and (
            _header_path(path).exists() or bool(model_roots(path))
        )
        if grid:
            return Source(str(path), path=path, extension=suffix(path.name))
    return open_source(source, text=text)


def _read(
    kind: str, source, file_format=None, text=None, *, whole: bool = False, **options
):
    """What ``source`` holds of ``kind`` in its shared type, or ``whole``: of stations
    an inventory with its responses, or a table with all its columns. An option that
    is not None is an error for a format that doesn't take it."""
    named = file_format is not None
    fmt = _registry.resolve(file_format, kind, "read") if named else None
    src = _source(source, text)
    if fmt is None:
        try:
            fmt = _registry.detect(src, kind)
        except FormatError as e:
            if kind not in _OBSPY:
                raise
            _obspy.require(str(e), FormatError)
            try:
                found = _obspy.read(src, kind)
            except ValueError as obspy_error:
                raise FormatError(
                    f"{e}; ObsPy did not read it either ({obspy_error})"
                ) from obspy_error
    if fmt is not None:
        given = {k: v for k, v in options.items() if v is not None}
        if unknown := given.keys() - set(fmt.read_options):
            raise TypeError(
                f"{src.name} is read as {fmt.name}, which takes no "
                f"{', '.join(sorted(unknown))}"
            )
        found = fmt.read(src, kind, **given)
    if whole or kind not in _SHARED:
        return found
    try:
        return _SHARED[kind](found)
    except ValueError as e:
        raise ValueError(f"{src.name}: {e}") from e


def _writer(kind: str, path, file_format) -> tuple[str, Callable]:
    """The name of the format to write ``kind`` to ``path`` in, and its writer."""
    if file_format is None:
        extension = suffix(str(Path(path))) if is_path(path) else ""
        named = _registry.by_extension(extension, kind, "write") if extension else []
        if len(named) != 1:
            raise FormatError(
                f"cannot tell the format to write {kind} in from {path!r}; give "
                f"file_format, one of {_registry.choices(kind, 'write')}"
            )
        fmt = named[0]
    else:
        fmt = _registry.resolve(file_format, kind, "write")
    assert fmt.write is not None  # (resolve and by_extension give writers)
    return fmt.name, fmt.write


def _write(kind: str, data, path, file_format) -> None:
    _, write = _writer(kind, path, file_format)
    write(data, path, kind)


# ------------------------------------------------------------------ readers


def read_stations(path=None, file_format=None, *, text=None) -> pd.DataFrame:
    """
    Read stations as a channel table, which every program takes as ``stations``.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    file_format : str, optional
        ``csv``, ``parquet``, ``stationxml``, another of `formats()` or one of
        ObsPy's inventory formats (``"STATIONTXT"``). By default the extension
        says it, else the first bytes of XML and Parquet.
    text : str, optional
        Literal text to read instead of ``path``.

    Returns
    -------
    DataFrame
        A channel table (`seis.core.channel_table()`): network,
        station, location, channel, latitude, longitude, elevation (m above
        sea level) and depth (the burial depth, m below the ground surface),
        and the epoch's time_min and time_max, one row per channel epoch.

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected, and ObsPy did not
        read the content either.

    Examples
    --------
    ```python
    import seis.io as sio

    stations = sio.read_stations("stations.xml")
    ```
    """
    return _read("stations", path, file_format, text)


def read_events(path=None, file_format=None, *, text=None) -> EventTables:
    """
    Read events as event tables, which every program takes as its catalog.

    Events without an origin are kept. For an ObsPy catalog, convert the tables
    with `seis.core.to_catalog()`. A CSV or Parquet file is one table, of picks if
    it has a column ``station``, else of events (`seis.core.to_tables()`).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    file_format : str, optional
        ``quakeml``, ``csv``, another of `formats()` or one of ObsPy's event formats
        (``"NORDIC"``). By default the extension says it, else the first bytes of XML
        and Parquet.
    text : str, optional
        Literal text to read instead of ``path``.

    Returns
    -------
    EventTables
        `seis.core.EventTables` (events, origins, picks, arrivals,
        amplitudes, focal mechanisms, magnitudes).

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected, and ObsPy did not
        read the content either.

    Examples
    --------
    ```python
    import seis.io as sio

    tables = sio.read_events("catalog.xml")
    tables.origins
    ```
    """
    return _read("events", path, file_format, text)


def read_differential_times(path=None, file_format=None, *, text=None) -> pd.DataFrame:
    """
    Read differential times as the table the relative relocation programs take.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    file_format : str, optional
        ``csv`` or ``parquet``. By default the extension says it, else the first
        bytes of Parquet.
    text : str, optional
        Literal text to read instead of ``path``.

    Returns
    -------
    DataFrame
        The table of `seis.locate.check_differential_times()`, with the
        optional and provenance columns the file has (columns in the
        [io guide](../user-guide/io.qmd#differential-times)).

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected.
    """
    return _read("differential_times", path, file_format, text)


def read_velocity_model(
    path=None,
    file_format=None,
    *,
    text=None,
    vp_vs_ratio: float | None = None,
    s_source=None,
) -> LayeredModel | GradientModel | GridModel:
    """
    Read an earth model. The format says which kind it is.

    ``csv`` and ``parquet`` hold layers, with the arguments of `seis.LayeredModel` as
    columns, and ``netcdf`` and ``zarr`` a grid. The files of the programs are in the
    [io guide](../user-guide/io.qmd#choose-the-format).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not). NonLinLoc
        model grids need a path: ``<root>``, or either grid's file or root.
    file_format : str, optional
        The format's name (`formats()`). By default the extension says it,
        else the first bytes of Parquet and NetCDF.
    text : str, optional
        Literal text to read instead of ``path``.
    vp_vs_ratio : float, optional
        Gives the S velocities, P over this, of a file that has none.
    s_source : str, os.PathLike, bytes or file object, optional
        The CRH file of the S layers, of a ``hypoinverse.crh``. The model has the layer
        tops of both files.

    Returns
    -------
    LayeredModel, GradientModel or GridModel
        The model, with the numbers that the file has.

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected.
    TypeError
        If ``s_source`` is given for another format.
    ValueError
        If the file holds no such model, or has S velocities beside ``vp_vs_ratio``.

    Examples
    --------
    ```python
    import seis.io as sio

    crust = sio.read_velocity_model("model.csv")
    tomography = sio.read_velocity_model("model.nc")
    planet = sio.read_velocity_model("prem.nd")
    p_layers = sio.read_velocity_model("model.crh", vp_vs_ratio=1.78)
    ```
    """
    model = _read("velocity_model", path, file_format, text, s_source=s_source)
    return to_model(model, vp_vs_ratio=vp_vs_ratio)


def as_velocity_model(value, *, program: str, only_1d: str | None = None, **options):
    """
    The velocity model a program is given, in the form of `seis.core.velocity`: read
    (`read_velocity_model()`, which takes the ``options``) if it is a path. ``only_1d``
    is for a program that takes layers only and says what to do with a 3D model instead
    (`require_1d()`).
    """
    given = read_velocity_model(value, **options) if is_path(value) else value
    model = old_form(given, program)
    if only_1d is not None:
        require_1d(model, program, only_1d)
    return model


def read_grid(path, file_format=None, *, phase: str | None = None) -> Spool:
    """
    Read a grid (`seis.core.grid`), a travel-time grid with its take-off angles.

    Coordinates are in m (``depth`` below sea level) and values SI (the attr
    ``data_units``: m/s for velocities, s for travel times). The values of
    NonLinLoc's files are mapped from the disk, but for the grid types in km
    (``VELOCITY``, ``SLOWNESS``, ``VEL2``, ``SLOW2``, ``DEPTH``, ``LENGTH``),
    which are converted. One type is not SI: ``PROB_DENSITY`` holds densities
    per km³.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object
        The file; for ``nonlinloc.grid``, either file or the root.
    file_format : str, optional
        ``nonlinloc.grid`` (``<root>.hdr`` and ``<root>.buf``), ``netcdf`` or
        ``zarr``. By default the extension says it, else the header, the first
        bytes or the files of the store.
    phase : str, optional
        The phase of the travel times of ``nonlinloc.grid``, for a file whose
        name doesn't say it (``<model>.<phase>.<station>.time``).

    Returns
    -------
    seis.Spool
        The grids of the file: one, or a travel-time grid and its take-off
        angles, or the ``vp`` and ``vs`` of a model.

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected.
    TypeError
        If ``phase`` is given for another format.
    ValueError
        If the file is not a grid of its format.
    """
    return _read("grid", path, file_format, phase=phase)


def detect_format(path=None, kind: str | None = None, *, text=None) -> str:
    """
    Name the format of a source, detected as the readers detect it.

    Detection is by the file extension, then by the first bytes, which XML, Parquet
    and NetCDF have of their own (a zarr store and a NonLinLoc grid have files).
    What is left to ObsPy is not named here (the readers try ObsPy after this fails).

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    kind : str, optional
        What is read: ``stations``, ``events``, ``differential_times``,
        ``velocity_model`` or ``grid``; any of them by default.
    text : str, optional
        Literal text to look at instead of ``path``.

    Returns
    -------
    str
        The name of the format.

    Raises
    ------
    FormatError
        If no format is recognized.
    ValueError
        If ``kind`` is none of these.

    Examples
    --------
    ```python
    import seis.io as sio

    sio.detect_format("events.csv.gz")
    # 'csv'
    ```
    """
    _registry.check_kind(kind)
    return _registry.detect(_source(path, text), kind).name


# ------------------------------------------------------------------ writers


def write_stations(stations, path, file_format=None) -> None:
    """
    Write stations as a table or StationXML.

    StationXML of a table has its networks, stations and channels with their
    coordinates and epochs, and what its columns ``azimuth`` and ``dip``
    (degrees), ``sampling_rate`` (Hz) and ``site`` hold; of an inventory, or a
    file of one, everything it has.

    Parameters
    ----------
    stations : path, Inventory or pandas.DataFrame
        A file, an ObsPy or seis Inventory, or a station or channel table.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix for text formats), or a binary file object.
    file_format : str, optional
        ``csv``, ``parquet`` (both the channel table) or ``stationxml``. By
        default the extension of ``path`` says it. ObsPy writes other formats:
        ``write(path, "STATIONTXT")`` of an ObsPy inventory
        (`seis.Inventory.to_obspy()` gives one).

    Raises
    ------
    FormatError
        If the format is unknown, does not write stations, or cannot be told
        from the extension of ``path``.
    ValueError
        If the format cannot hold a value (StationXML a latitude of 91).
    """
    if is_path(stations):
        stations = _read("stations", stations, whole=True)
    _write("stations", stations, path, file_format)


def write_events(catalog, path, file_format=None) -> None:
    """
    Write events as QuakeML.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Anything `seis.core.to_tables()` reads.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix), or a binary file object.
    file_format : str, optional
        ``quakeml``. By default the extension of ``path`` says it. ObsPy writes
        other formats: ``seis.core.to_catalog(catalog).write(path, "NORDIC")``.

    Raises
    ------
    FormatError
        If the format is unknown, does not write events, or cannot be told
        from the extension of ``path``.
    """
    _write("events", catalog, path, file_format)


def write_differential_times(differential_times, path, file_format=None) -> None:
    """
    Write differential times as ``csv`` or ``parquet``.

    Parameters
    ----------
    differential_times : DataFrame
        Differential times, checked with
        `seis.locate.check_differential_times()`; its optional and
        provenance columns are written too, other columns are not.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix for CSV), or a binary file object.
    file_format : str, optional
        ``csv`` or ``parquet``. By default the extension of ``path`` says it.

    Raises
    ------
    FormatError
        If the format is unknown, does not write differential times, or cannot
        be told from the extension of ``path``.
    """
    _write("differential_times", differential_times, path, file_format)


#: The formats that hold each kind of model.
_MODEL_FORMATS: dict[type, tuple[str, ...]] = {
    LayeredModel: ("csv", "parquet"),
    GradientModel: ("taup.nd",),
    SectionModel: (),
    GridModel: ("netcdf", "zarr"),
}


def write_velocity_model(velocity_model, path, file_format=None) -> None:
    """
    Write an earth model.

    Layers are written as CSV or Parquet, gradients as TauP's ``.nd``, and a grid as
    NetCDF or zarr. A `seis.SectionModel` has no file format.

    Parameters
    ----------
    velocity_model : model, pandas.DataFrame or path-like
        A model, a table of layers, or a file of either.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix for text formats), or a binary file object for
        layers and gradients.
    file_format : str, optional
        ``csv``, ``parquet``, ``taup.nd``, ``netcdf`` or ``zarr``. By default the
        extension of ``path`` says it.

    Raises
    ------
    FormatError
        If the format is unknown, does not write velocity models, or cannot be
        told from the extension of ``path``.
    ValueError
        If the format holds another kind of model.
    FileExistsError
        If ``path`` exists and the format is ``zarr``.
    """
    model = to_model(velocity_model)
    formats = _MODEL_FORMATS[type(model)]
    if not formats:
        raise ValueError(
            "a SectionModel has no file format: write its layers, model.layers"
        )
    name, write = _writer("velocity_model", path, file_format)
    if name not in formats:
        raise ValueError(
            f"a {type(model).__name__} is written as {' or '.join(formats)}, not {name}"
        )
    write(model, path, "velocity_model")


def write_grid(grid, path, file_format=None) -> None:
    """
    Write a grid as NonLinLoc grid files, NetCDF or zarr.

    NonLinLoc's files get its units (`read_grid()`), NetCDF and zarr the values
    as they are. A travel-time grid with its angles goes to a root ending in
    ``.time`` and the ``.angle`` next to it.

    Parameters
    ----------
    grid : seis.Patch or seis.Spool
        A grid, or a spool of it, of a travel-time grid and its take-off
        angles, or of a 3D model: coordinates in m and values in SI.
    path : str or os.PathLike
        Where to write, atomically; for ``nonlinloc.grid``, the root or either
        file.
    file_format : str, optional
        ``nonlinloc.grid`` (``<root>.hdr`` and ``<root>.buf``), ``netcdf`` or
        ``zarr``. By default the extension of ``path`` says it.

    Raises
    ------
    FormatError
        If the format is unknown, does not write grids, or cannot be told
        from the extension of ``path``.
    ValueError
        If the format cannot hold the grids (one grid a file, or a projection
        that NonLinLoc doesn't know).
    FileExistsError
        If ``path`` exists and the format is ``zarr``.
    """
    _write("grid", grid, path, file_format)
