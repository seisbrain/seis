"""
The registry of `seis.io`: every format by name, alias and
extension, the resolution of ``file_format`` and content detection.

Detection, in order: an explicit ``file_format`` (case-insensitive; a name or
an alias); else the file's extension (after a compression suffix), if one
format of the kind has it; else the content: each remaining candidate's
sniffer looks at the start of the content (or at a directory or grid
header) with the format's own parser, and exactly one must recognize it.
"""

from __future__ import annotations

import functools

import pandas as pd

from seis.exceptions import FormatError
from seis.io import _grid, _models, _netcdf, _obspy, _stationxml, _table, quakeml
from seis.io._format import KINDS, Format
from seis.io._source import Source


@functools.cache
def all_formats() -> tuple[Format, ...]:
    """Every format, in the order of `formats()`. The programs' formats
    are imported on first use: their packages import `seis.io`."""
    from seis.locate.nonlinloc import io as nonlinloc_io
    from seis.source.hash import io as hash_io

    return (
        *_table._FORMATS,
        *_netcdf._FORMATS,
        *_grid._FORMATS,
        *_models.FORMATS,
        *_stationxml._FORMATS,
        *quakeml._FORMATS,
        *nonlinloc_io._FORMATS,
        *hash_io._FORMATS,
    )


@functools.cache
def _by_name() -> dict[str, Format]:
    return {n: f for f in all_formats() for n in (f.name, *f.aliases)}


def check_kind(kind: str | None, allow_none: bool = True) -> None:
    """``ValueError`` unless ``kind`` is one of `KINDS` (or None)."""
    if (kind is None and allow_none) or kind in KINDS:
        return
    raise ValueError(f"kind: must be one of {list(KINDS)}, got {kind!r}")


def choices(kind: str, mode: str) -> str:
    """What ``file_format`` may be to read or write ``kind``, for an error."""
    names = f"{[f.name for f in all_formats() if kind in _kinds(f, mode)]}"
    if kind not in ("events", "stations"):
        return names
    if mode == "write":
        return f"{names}; ObsPy writes more: {_obspy.WRITERS[kind]}"
    more = " or a format name of ObsPy" if _obspy.installed() else _obspy.MISSING
    return names + more


def _kinds(fmt: Format, mode: str) -> tuple[str, ...]:
    return fmt.reads if mode == "read" else fmt.writes


def resolve(name, kind: str, mode: str) -> Format:
    """
    The format named ``name`` (a name or alias, case-insensitive) that
    reads (``mode="read"``) or writes ``kind``; to read, ObsPy's format of
    that name for events and stations when seis has none for the kind.
    `FormatError` otherwise.
    """
    if not isinstance(name, str):
        raise TypeError(f"file_format: must be a str, got {type(name).__name__}")
    fmt = _by_name().get(name.lower())
    if fmt is not None and kind in _kinds(fmt, mode):
        return fmt
    if mode == "read":
        obspy = _obspy.fallback(name, kind)
        if obspy is not None:
            return obspy
    wrong = f"unknown format {name!r}"
    if fmt is not None:
        wrong = f"format {fmt.name!r} does not {mode} {kind}"
    raise FormatError(f"{wrong}; the formats that {mode} {kind}: {choices(kind, mode)}")


def by_extension(extension: str, kind: str, mode: str) -> list[Format]:
    """The formats of ``kind`` (and ``mode``) named by a file extension."""
    return [
        f
        for f in all_formats()
        if kind in _kinds(f, mode) and extension in f.extensions
    ]


def _sniffs(fmt: Format, src: Source, kind: str | None) -> bool:
    return fmt.sniff is not None and bool(fmt.sniff(src, kind))


def detect(src: Source, kind: str | None) -> Format:
    """
    The format of ``src`` for reading ``kind`` (None: any kind), by
    extension and then content (see the module docstring);
    `FormatError` if none or several are recognized.
    """
    candidates = [f for f in all_formats() if kind is None or kind in f.reads]
    if src.extension:
        named = [f for f in candidates if src.extension in f.extensions]
        if len(named) == 1:
            return named[0]
        candidates = named or candidates
    hits = [f for f in candidates if _sniffs(f, src, kind)]
    if len(hits) == 1:
        return hits[0]
    of = "" if kind is None else f" of {kind}"
    if hits:
        raise FormatError(
            f"{src.name} reads as several formats{of}: {[f.name for f in hits]}; "
            "give file_format"
        )
    if kind == "velocity_model" and _models.is_table_of_numbers(src):
        raise FormatError(
            f"{src.name}: a table of numbers does not say if its velocities are "
            "constant in each layer. If they are linear between the lines, read it "
            'with seis.io.read_velocity_model(path, "growclust.vzmodel"); else write '
            "it as CSV with the columns depth_min, vp, vs (m, m/s)"
        )
    raise FormatError(
        f"no format{of} recognized in {src.name}; give file_format, one of "
        f"{[f.name for f in candidates]}"
    )


def formats(kind: str | None = None) -> pd.DataFrame:
    """
    List the formats of `seis.io`, one row each.

    ObsPy's event and inventory formats are read too, by name (``"NORDIC"``),
    and content no format recognizes is tried with ObsPy for events and
    stations.

    Parameters
    ----------
    kind : str, optional
        List only the formats of ``stations``, ``events``,
        ``differential_times``, ``velocity_model`` or ``grid``.

    Returns
    -------
    DataFrame
        One row per format: ``name`` (the ``file_format`` of the readers and
        writers), ``aliases``, ``reads`` and ``writes`` (the kinds),
        ``extensions`` (that detect it), ``detect`` (whether its content is
        recognized) and ``description``.

    Raises
    ------
    ValueError
        If ``kind`` is none of these.
    """
    check_kind(kind)
    rows = [
        {
            "name": f.name,
            "aliases": f.aliases,
            "reads": f.reads,
            "writes": f.writes,
            "extensions": f.extensions,
            "detect": f.sniff is not None,
            "description": f.description,
        }
        for f in all_formats()
        if kind is None or kind in f.reads or kind in f.writes
    ]
    return pd.DataFrame(rows)  # (every kind has formats)
