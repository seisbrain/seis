"""The kind-level readers and writers of `seis.io`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import overload

import pandas as pd
import xarray as xr

from seis.core._params import reject_unknown
from seis.core.tables import EventTables
from seis.core.velocity import _is_3d, check_velocity_model, require_1d
from seis.exceptions import FormatError
from seis.io import _obspy, _registry
from seis.io._format import Format
from seis.io._models import THREE_D_ONLY, model_roots
from seis.io._source import Source, is_path, open_source, suffix
from seis.io.grid import _header_path

#: Kinds that content no seis format recognizes is tried with ObsPy for.
_OBSPY_KINDS = ("events", "stations")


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
            _obspy.require(str(e), FormatError)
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
            names = [f.name for f in _registry.all_formats() if kind in f.writes]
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
    Read stations as a channel table, which every program takes as ``stations``.

    Formats: ``csv``, ``parquet`` and ``stationxml``, and ObsPy's inventory
    formats by name (``format="STATIONTXT"``, ...); content no seis format
    recognizes is read by ObsPy if it can.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    format : str, optional
        The format's name (`seis.io.formats()`); detected from the extension
        and then the content when omitted.
    text : str, optional
        Literal text to read instead of ``source``.
    **options
        The format's own keywords (see `seis.io`).

    Returns
    -------
    DataFrame
        A channel table (`seis.core.stations.channel_table()`): network,
        station, location, channel, latitude, longitude, elevation (m above
        sea level) and depth (the burial depth, m below the ground surface),
        and the epoch's start_date and end_date, one row per channel epoch.

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected, and ObsPy did not
        read the content either.
    TypeError
        For a keyword the format does not take.

    Examples
    --------
    ```python
    import seis.io as sio

    stations = sio.read_stations("stations.xml")
    ```
    """
    return _read("stations", "read_stations", source, format, text, options)


def read_events(source=None, format=None, *, text=None, **options) -> EventTables:
    """
    Read events as event tables, which every program takes as its catalog.

    Events without an origin are kept.

    Formats: ``quakeml``, and ObsPy's event formats by name
    (``format="NORDIC"``, ...); content no seis format recognizes is read
    by ObsPy if it can. For an ObsPy or pydantic catalog, convert the
    tables with `seis.core.to_catalog()` or `seis.core.to_pydantic()`.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    format : str, optional
        The format's name (`seis.io.formats()`); detected from the extension
        and then the content when omitted.
    text : str, optional
        Literal text to read instead of ``source``.
    **options
        The format's own keywords (see `seis.io`).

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
    TypeError
        For a keyword the format does not take.

    Examples
    --------
    ```python
    import seis.io as sio

    tables = sio.read_events("catalog.xml")
    tables.origins
    ```
    """
    return _read("events", "read_events", source, format, text, options)


def read_differential_times(
    source=None, format=None, *, text=None, **options
) -> pd.DataFrame:
    """
    Read differential times as the table the relative relocation programs take.

    The programs take it as ``differential_times``. Formats: ``csv`` and
    ``parquet``.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    format : str, optional
        The format's name (`seis.io.formats()`); detected from the extension
        and then the content when omitted.
    text : str, optional
        Literal text to read instead of ``source``.
    **options
        The format's own keywords (see `seis.io`).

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
    TypeError
        For a keyword the format does not take.
    """
    return _read(
        "differential_times", "read_differential_times", source, format, text, options
    )


def read_velocity_model(
    source=None, format=None, *, text=None, **options
) -> pd.DataFrame | xr.Dataset:
    """
    Read a 1D or 3D velocity model.

    A 1D model is a table of layers (`seis.core.velocity.layered_model()`), a
    3D model an `xarray.Dataset` of ``vp`` (and ``vs``) grids
    (`seis.core.velocity.velocity_grid()`). Whether the model is 1D
    or 3D depends on the file, never on a keyword. A conversion that loses
    information happens only with the option that asks for it.

    Formats (``format=``, else detected from the extension and then the
    content):

    - ``csv``, ``parquet``: a table of layers (one row per layer, ``depth``
      of its top in m, ``vp`` and ``vs`` in m/s, optionally ``density`` in
      kg/m³, ``qp`` and ``qs``), 1D.
    - ``netcdf``, ``zarr``: a 3D model, opened lazily (values load when first
      used; the variables, dimensions and projection are checked on reading, the
      values by `seis.core.velocity.check_velocity_grid()`), or the 1D model
      of an older file. Option ``engine`` (NetCDF).
    - ``hypoinverse.crh`` (``.crh``): the layers of one wave, 1D. Needs
      ``vp_vs_ratio=`` (S velocities are P / ``vp_vs_ratio``) or ``s_source=`` (a CRH
      file of the S layers: the model's layers are split at the tops of
      both files); without either, ``ValueError``.
    - ``hypoinverse.crt`` (``.crt``): a travel-time table, not a velocity
      model: ``ValueError``.
    - ``growclust.vzmodel``: GrowClust's ``depth vp vs`` points (km,
      km/s), 1D. Options: ``datum`` (m above sea level from which the
      file measures depths, default 0; GrowClust's is the mean elevation
      of the listed stations with station list format 2), ``vp_vs_ratio``
      (a Vs of 0 is Vp / factor, default 1.732) and ``gradient_step``
      (gradients are cut into layers of at most this many m, default 250).
    - ``nonlinloc.layer``: the ``LAYER`` statements of a NonLinLoc control
      file (or a file of them), 1D. Velocity gradients are refused unless
      ``gradient_step=`` (m) is given, which cuts them into layers that
      thin (each at its mean velocity); densities are dropped.
    - ``nonlinloc.model``: NonLinLoc model grids ``<root>.P.mod`` and, when
      present, ``<root>.S.mod`` (any model grid type, converted to m/s),
      3D; ``source`` names either grid's ``.hdr``, ``.buf`` or root, or
      ``<root>``.
    - ``hypodd.inp``: the model of a hypoDD.inp file, 1D, with its first
      layer top at 0 as `seis.locate.hypodd.io.read_inputs()` puts it; only
      with ``format="hypodd.inp"``.
    - ``taup.nd`` (``.nd``), ``taup.tvel`` (``.tvel``): TauP's model files,
      1D. Their velocities are linear between points: gradients are refused
      unless ``gradient_step=`` (m) is given, which cuts them into layers
      that thin (each at its mean velocity); fluid layers (an ocean, a core)
      are refused, and density and Q are dropped. `seis.taup` takes the
      files themselves, whole.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not). NonLinLoc
        model grids need a path.
    format : str, optional
        The format's name (`seis.io.formats()`), one of those above;
        detected from the extension and then the content when omitted.
    text : str, optional
        Literal text to read instead of ``source``.
    **options
        The format's own keywords, listed above (see `seis.io`).

    Returns
    -------
    pandas.DataFrame or xarray.Dataset
        The 1D or 3D velocity model.

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected.
    TypeError
        For a keyword the format does not take.
    ValueError
        For a CRH file without ``vp_vs_ratio`` or ``s_source``, a CRT file,
        NonLinLoc or TauP velocity gradients without ``gradient_step``, or
        a TauP model with fluid layers.

    Examples
    --------
    ```python
    import seis.io as sio

    model = sio.read_velocity_model("model.csv")
    model_3d = sio.read_velocity_model("model.nc")
    p_only = sio.read_velocity_model("model.crh", vp_vs_ratio=1.78)
    ```
    """
    return _read("velocity_model", "read_velocity_model", source, format, text, options)


@overload
def as_velocity_model(
    value: str | os.PathLike,
    *,
    program: str,
    only_1d: str | None = None,
    format: str | None = None,
    **options,
) -> pd.DataFrame | xr.Dataset: ...


@overload
def as_velocity_model[T](
    value: T,
    *,
    program: str,
    only_1d: str | None = None,
    format: str | None = None,
    **options,
) -> T: ...


def as_velocity_model(value, *, program, only_1d=None, format=None, **options):
    """
    The velocity model a program is given, read from a file if it is a path.

    A path is read with `read_velocity_model()` and checked
    (`seis.core.velocity.check_velocity_model()`), its values loaded and
    the file closed; anything else is returned as given (the same object, not
    copied: the program checks it).

    Parameters
    ----------
    value : str, os.PathLike or object
        The model: a path (``str`` or `os.PathLike`) of a model file, or
        anything else, returned as given.
    program : str
        The program's name, used in messages.
    only_1d : str, optional
        For a program that supports 1D models only, what to do with a 3D
        model instead: a 3D model raises ``ValueError("<program> supports 1D
        velocity models only; <only_1d>")``
        (`seis.core.velocity.require_1d()`), before its values are read (a
        NetCDF or zarr file is opened lazily, NonLinLoc model grids are not
        read at all).
    format : str, optional
        The file's format, as for `read_velocity_model()`; a path only.
    **options
        The format's own keywords, as for `read_velocity_model()`; a path
        only.

    Returns
    -------
    pandas.DataFrame, xarray.Dataset or object
        The checked model read from a path, else ``value`` itself.

    Raises
    ------
    TypeError
        If ``format`` or ``options`` are given with a value that is not a
        path, or the format does not take an option.
    ValueError
        If ``only_1d`` is given and the model is 3D, or the model read is
        not valid.
    FormatError
        If the file's format is unknown or cannot be detected.

    Examples
    --------
    >>> import seis.io as sio
    >>> model = sio.as_velocity_model("model.csv", program="HypoDD")  # doctest: +SKIP
    """
    if not is_path(value):
        if format is not None or options:
            raise TypeError(
                "format= and reading options apply to a path, not to a "
                f"{type(value).__name__}"
            )
        return value
    src = _source(value, None)
    if format is None:
        fmt = _registry.detect(src, "velocity_model")
    else:
        fmt = _registry.resolve(format, "velocity_model", "read")
    taken = fmt.read_options or ()
    unknown = [k for k in options if k not in taken]
    if unknown:
        raise TypeError(
            f"{src.name} is read as {fmt.name}, which takes no {unknown[0]}= "
            f"(it takes {list(taken)})"
        )
    if only_1d is not None and fmt.name in THREE_D_ONLY:
        raise ValueError(f"{program} supports 1D velocity models only; {only_1d}")
    model = fmt.read(src, "velocity_model", **options)
    if _is_3d(model):
        with model:  # (a lazily opened file is closed, read or refused)
            if only_1d is not None:
                require_1d(model, program, only_1d)
            model.load()
    return check_velocity_model(model)


def read_grid(source, format=None, **options) -> xr.DataArray | xr.Dataset:
    """
    Read a grid (`seis.core.grid`) as a DataArray, or a Dataset of grids.

    Which of the two depends on the file, never on a keyword.

    Formats: ``nonlinloc.grid`` (``<root>.hdr`` and ``<root>.buf``),
    ``netcdf`` and ``zarr``, the last two opened lazily (see
    `seis.io.xarray`).

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object
        The file; for ``nonlinloc.grid``, either file or the root.
    format : str, optional
        The format's name (`seis.io.formats()`); detected from the extension
        and then the content when omitted.
    **options
        The format's own keywords: ``mmap`` and ``phase`` for
        ``nonlinloc.grid`` (see `seis.io.grid.read_grid()`), ``engine`` for
        ``netcdf``.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        A DataArray, or a Dataset for a file of several grids (a travel-time
        grid with its take-off angles, a NetCDF file of several variables).
        Coordinates are in m (``depth`` below sea level), and values are SI
        (``attrs["units"]``: m/s for velocities, s for travel times). The
        NonLinLoc grid types whose files are in km are converted (see
        `seis.io.grid.read_grid()`). One type is not SI: NonLinLoc's
        ``PROB_DENSITY`` files hold a density per km³, read as it is.

    Raises
    ------
    FormatError
        If the format is unknown or cannot be detected.
    TypeError
        For a keyword the format does not take.
    """
    return _read("grid", "read_grid", source, format, None, options)


def detect_format(source=None, kind: str | None = None, *, text=None) -> str:
    """
    Name the format of a source, detected as the readers detect it.

    Detection is by the file extension, then by the content. Content left to
    ObsPy is not named here (the readers try ObsPy after this fails).

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, ``bytes`` or a file object (compressed or not).
    kind : str, optional
        The kind to read (one of `seis.io.KINDS`); any kind when None.
    text : str, optional
        Literal text to look at instead of ``source``.

    Returns
    -------
    str
        The name of the format.

    Raises
    ------
    FormatError
        If no format, or several, are recognized.
    ValueError
        If ``kind`` is not one of `seis.io.KINDS`.

    Examples
    --------
    ```python
    import seis.io as sio

    sio.detect_format(b"network,station,latitude,longitude,elevation\\n")
    # 'csv'
    ```
    """
    _registry.check_kind(kind)
    return _registry.detect(_source(source, text), kind).name


# ------------------------------------------------------------------ writers


def write_stations(stations, path, format=None, **options) -> None:
    """
    Write stations as a table, StationXML or an ObsPy inventory format.

    The formats are ``csv``, ``parquet`` (the channel table) or
    ``stationxml``, or an ObsPy inventory format by name.

    Parameters
    ----------
    stations : Inventory or DataFrame
        An ObsPy or seis Inventory, or a station or channel table.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix for text formats), or a binary file object
        for text and Parquet formats; text is UTF-8 with ``\\n`` line endings
        on every platform.
    format : str, optional
        The format's name; taken from the extension of ``path`` when omitted
        (see `seis.io`).
    **options
        The format's own keywords (see `seis.io`).

    Raises
    ------
    FormatError
        If the format is unknown, does not write stations, or cannot be told
        from the extension of ``path``.
    TypeError
        For a keyword the format does not take.
    """
    _write("stations", "write_stations", stations, path, format, options)


def write_events(catalog, path, format=None, **options) -> None:
    """
    Write events as QuakeML or an ObsPy event format.

    The formats are ``quakeml``, or an ObsPy event format by name.

    Parameters
    ----------
    catalog : EventTables or Catalog
        Event tables, an ObsPy or a pydantic catalog.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix for text formats), or a binary file object
        for text and Parquet formats; text is UTF-8 with ``\\n`` line endings
        on every platform.
    format : str, optional
        The format's name; taken from the extension of ``path`` when omitted
        (see `seis.io`).
    **options
        The format's own keywords (see `seis.io`).

    Raises
    ------
    FormatError
        If the format is unknown, does not write events, or cannot be told
        from the extension of ``path``.
    TypeError
        For a keyword the format does not take.
    """
    _write("events", "write_events", catalog, path, format, options)


def write_differential_times(differential_times, path, format=None, **options) -> None:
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
        ``.xz`` or ``.zst`` suffix for text formats), or a binary file object
        for text and Parquet formats; text is UTF-8 with ``\\n`` line endings
        on every platform.
    format : str, optional
        The format's name; taken from the extension of ``path`` when omitted
        (see `seis.io`).
    **options
        The format's own keywords (see `seis.io`).

    Raises
    ------
    FormatError
        If the format is unknown, does not write differential times, or cannot be told
        from the extension of ``path``.
    TypeError
        For a keyword the format does not take.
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
    Write a 1D or 3D velocity model as a table, NetCDF or zarr.

    A 1D model is written as ``csv`` or ``parquet``, a 3D model as ``netcdf``
    or ``zarr`` (a new store: ``FileExistsError`` if ``path`` exists).

    Parameters
    ----------
    model : pandas.DataFrame or xarray.Dataset
        A velocity model that `seis.core.velocity.check_velocity_model()`
        accepts.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix for text formats), or a binary file object
        for text and Parquet formats; text is UTF-8 with ``\\n`` line endings
        on every platform.
    format : str, optional
        The format's name; taken from the extension of ``path`` when omitted
        (see `seis.io`).
    **options
        The format's own keywords (see `seis.io`).

    Raises
    ------
    FormatError
        If the format is unknown, does not write velocity models, or cannot be told
        from the extension of ``path``.
    TypeError
        For a keyword the format does not take.
    FileExistsError
        If ``path`` exists and the format is ``zarr``.
    """
    _write("velocity_model", "write_velocity_model", model, path, format, options)


def write_grid(grid, path, format=None, **options) -> None:
    """
    Write a grid or a Dataset of grids as NonLinLoc grid files, NetCDF or zarr.

    The formats are ``nonlinloc.grid`` (``<root>.hdr`` and ``<root>.buf``,
    each replaced atomically), ``netcdf`` or ``zarr`` (a new store:
    ``FileExistsError`` if ``path`` exists).

    Parameters
    ----------
    grid : xarray.DataArray or xarray.Dataset
        A grid (DataArray) or a Dataset of grids: coordinates in m and
        values in SI (see `read_grid()`). NonLinLoc files get NonLinLoc's
        units (`seis.io.grid.write_grid()`), NetCDF and zarr the values as
        they are.
    path : str, os.PathLike or file object
        A path, written atomically (compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix for text formats), or a binary file object
        for text and Parquet formats; text is UTF-8 with ``\\n`` line endings
        on every platform.
    format : str, optional
        The format's name; taken from the extension of ``path`` when omitted
        (see `seis.io`).
    **options
        The format's own keywords (see `seis.io`).

    Raises
    ------
    FormatError
        If the format is unknown, does not write grids, or cannot be told
        from the extension of ``path``.
    TypeError
        For a keyword the format does not take.
    FileExistsError
        If ``path`` exists and the format is ``zarr``.
    """
    _write("grid", "write_grid", grid, path, format, options)
