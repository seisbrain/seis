"""
The registry of `aseis.io`: every format by name, alias and
extension, the resolution of ``format=`` and content detection.

Detection, in order: an explicit ``format=`` (case-insensitive; a name or
an alias); else the file's extension (after a compression suffix), if one
format of the kind has it; else the content: each remaining candidate's
sniffer looks at the start of the content (or at a directory or grid
header) with the format's own parser, and exactly one must recognize it.
"""

from __future__ import annotations

import pandas as pd

from aseis.core.params import reject_unknown
from aseis.io import _models, _obspy, grid, hash, stationxml, table, xarray
from aseis.io._format import KINDS, Format, FormatError
from aseis.io._source import Source

#: Every format, in the order of :func:`formats`.
FORMATS: tuple[Format, ...] = (
    *table.FORMATS,
    *xarray.FORMATS,
    *grid.FORMATS,
    *_models.FORMATS,
    *stationxml.FORMATS,
    *_obspy.FORMATS,
    *hash.FORMATS,
)

_BY_NAME = {n: f for f in FORMATS for n in (f.name, *f.aliases)}


def check_kind(kind: str | None, allow_none: bool = True) -> None:
    """``ValueError`` unless ``kind`` is one of `KINDS` (or None)."""
    if (kind is None and allow_none) or kind in KINDS:
        return
    raise ValueError(f"kind must be one of {list(KINDS)}, not {kind!r}")


def _names(kind: str | None, mode: str) -> list[str]:
    return [f.name for f in FORMATS if kind in _kinds(f, mode)]


def _kinds(fmt: Format, mode: str) -> tuple[str, ...]:
    return fmt.reads if mode == "read" else fmt.writes


def resolve(name, kind: str, mode: str) -> Format:
    """
    The format named ``name`` (a name or alias, case-insensitive) that
    reads (``mode="read"``) or writes ``kind``; ObsPy's format of that name
    for events, picks and stations when aseis has none for the kind.
    `FormatError` otherwise.
    """
    if not isinstance(name, str):
        raise TypeError(f"format must be a str, not {type(name).__name__}")
    fmt = _BY_NAME.get(name.lower())
    if fmt is not None and kind in _kinds(fmt, mode):
        return fmt
    obspy = _obspy.fallback(name, kind, mode)
    if obspy is not None:
        return obspy
    choices = f"the formats that {mode} {kind}: {_names(kind, mode)}"
    if fmt is not None:
        raise FormatError(f"format {fmt.name!r} does not {mode} {kind}; {choices}")
    obspy_hint = (
        " or a format name of ObsPy" if kind in ("events", "picks", "stations") else ""
    )
    raise FormatError(f"unknown format {name!r}; {choices}{obspy_hint}")


def by_extension(extension: str, kind: str, mode: str) -> list[Format]:
    """The formats of ``kind`` (and ``mode``) named by a file extension."""
    return [f for f in FORMATS if kind in _kinds(f, mode) and extension in f.extensions]


def _sniffs(fmt: Format, src: Source, kind: str | None) -> bool:
    return fmt.sniff is not None and bool(fmt.sniff(src, kind))


def detect(src: Source, kind: str | None) -> Format:
    """
    The format of ``src`` for reading ``kind`` (None: any kind), by
    extension and then content (see the module docstring);
    `FormatError` if none or several are recognized.
    """
    candidates = [f for f in FORMATS if kind is None or kind in f.reads]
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
            "pass format="
        )
    raise FormatError(
        f"no format{of} recognized in {src.name}; pass format= one of "
        f"{[f.name for f in candidates]}"
    )


def check_options(fmt: Format, options: dict, mode: str, function: str) -> None:
    """``TypeError`` for a keyword the format does not take."""
    allowed = fmt.read_options if mode == "read" else fmt.write_options
    if allowed is not None:
        reject_unknown(function, {k: v for k, v in options.items() if k not in allowed})


def formats(kind: str | None = None) -> pd.DataFrame:
    """
    List the formats of `aseis.io`, one row each.

    ObsPy's event and inventory formats are read and written too, by name
    (``format="NORDIC"``), and content no format recognizes is tried with
    ObsPy for events, picks and stations.

    Parameters
    ----------
    kind : str, optional
        List only the formats that read or write this kind (one of
        `aseis.io.KINDS`); every format when None.

    Returns
    -------
    DataFrame
        One row per format: ``name`` (pass it as ``format=``), ``aliases``,
        ``reads`` and ``writes`` (the kinds), ``extensions`` (that detect it),
        ``detect`` (whether its content is recognized), ``module`` (its
        lossless functions) and ``description``.

    Raises
    ------
    ValueError
        If ``kind`` is not one of `aseis.io.KINDS`.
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
            "module": f.module,
            "description": f.description,
        }
        for f in FORMATS
        if kind is None or kind in f.reads or kind in f.writes
    ]
    return pd.DataFrame(rows)  # (every kind has formats)
