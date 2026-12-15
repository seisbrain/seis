"""
QuakeML and ObsPy's other event and inventory formats, read and written
through ObsPy: events become :class:`aseis.core.EventTables`
(:func:`aseis.core.to_tables`), inventories channel tables.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import tempfile
from collections.abc import Generator

from aseis._aseis import common as _common
from aseis.core.tables import EventTables, convert, to_tables
from aseis.io import stationxml
from aseis.io._format import Format
from aseis.io._source import Source, write_bytes

_COMMENT = re.compile(r"<!--.*?(-->|$)", re.S)
_ELEMENT = re.compile(r"<(?![?!])(?:[\w.\-]+:)?([\w.\-]+)")


def xml_root(src: Source) -> str | None:
    """The local name (lower case) of the root element of XML content, or
    None if the content does not start like XML."""
    text = _COMMENT.sub("", _common.decode_text(src.prefix())).lstrip()
    if not text.startswith("<"):
        return None
    m = _ELEMENT.search(text)
    return m.group(1).lower() if m else None


@contextlib.contextmanager
def on_disk(src: Source) -> Generator[str]:
    """
    The (decompressed) content of ``src`` as a file that ObsPy opens itself,
    in text or binary mode as each of its readers needs (they disagree on
    file objects): a temporary copy in a new directory, whose name has no
    glob characters (ObsPy globs path names).
    """
    with tempfile.TemporaryDirectory(prefix="aseis-io-") as tmp:
        path = os.path.join(tmp, "data" + src.extension)
        with open(path, "wb") as f:
            f.write(src.data())
        yield path


def read_events(src: Source, format: str | None = None, **options) -> EventTables:
    """
    The event tables of a file read by ``obspy.read_events`` (``format``
    None: detected by ObsPy). Events without a usable origin are kept
    (``to_tables(..., need_origin=False)``).
    """
    import obspy

    try:
        with on_disk(src) as path:
            catalog = obspy.read_events(path, format=format, **options)
    except TypeError:
        raise  # (unknown keywords, and ObsPy's "unknown format")
    except Exception as e:  # (ObsPy's readers raise many kinds)
        what = format or "an event file"
        raise ValueError(f"{src.name}: not readable as {what}: {e}") from e
    return to_tables(catalog, need_origin=False)


def write_events(catalog, dest, format: str, **options) -> None:
    """Write ``catalog`` (anything :func:`aseis.core.to_tables` reads) with
    ObsPy's ``format`` writer to ``dest``."""
    catalog = convert(catalog, "obspy")
    write_bytes(dest, obspy_bytes(catalog, format, "events", options))


def _written(obj, target, format: str, options: dict):
    """``obj.write(target, ...)``, or None if the writer cannot write to a
    target of this kind (ObsPy's writers disagree on file objects); other
    errors, a ``TypeError`` for an unknown keyword included, are raised."""
    try:
        obj.write(target, format=format, **options)
    except (TypeError, AttributeError) as e:
        if "keyword argument" in str(e):
            raise
        return None
    return target


def obspy_bytes(obj, format: str, what: str, options: dict) -> bytes:
    """
    The file ObsPy's ``obj.write`` writes in ``format``, written to memory:
    a binary buffer, or a text one for writers that write text (whose
    ``\n`` endings stay as they are, where a text file on Windows would get
    ``\r\n``), or, for writers that take only a file name, a file in a new
    temporary directory (with the line endings the writer writes).
    ``ValueError`` for a format that writes several files.
    """
    try:
        buf = _written(obj, io.BytesIO(), format, options)
        if buf is not None:
            return buf.getvalue()
        text = _written(obj, io.StringIO(), format, options)
        if text is not None:
            return text.getvalue().encode("utf-8")
        with tempfile.TemporaryDirectory(prefix="aseis-io-") as tmp:
            obj.write(os.path.join(tmp, "out"), format=format, **options)
            files = os.listdir(tmp)  # (a writer may add an extension)
            if len(files) != 1:
                raise ValueError(f"it writes {len(files)} files, not one")
            with open(os.path.join(tmp, files[0]), "rb") as f:
                return f.read()
    except TypeError:
        raise  # (unknown keywords)
    except Exception as e:  # (ObsPy's writers raise many kinds)
        raise ValueError(f"cannot write the {what} as {format}: {e}") from e


def _picks_or_tables(tables: EventTables, kind: str):
    return tables.picks if kind == "picks" else tables


def _plugins(group: str) -> set[str]:
    from obspy.core.util.base import ENTRY_POINTS

    return set(ENTRY_POINTS[group])


#: ObsPy's plugin groups by kind and mode.
_GROUPS = {
    ("events", "read"): "event",
    ("picks", "read"): "event",
    ("events", "write"): "event_write",
    ("stations", "read"): "inventory",
    ("stations", "write"): "inventory_write",
}


def fallback(name: str, kind: str | None, mode: str) -> Format | None:
    """
    A format record for ObsPy's format ``name`` (case-insensitive) of
    ``kind`` (``mode`` "read" or "write"), or None if ObsPy has none.
    Options are passed to ObsPy unchecked.
    """
    group = _GROUPS.get((kind, mode)) if kind is not None else None
    if group is None or name.upper() not in _plugins(group):
        return None
    upper = name.upper()
    if kind == "stations":
        reads, writes = ("stations",), ("stations",)

        def read(src, kind, **options):
            return stationxml.read_stations(src, upper, **options)

        def write(data, dest, kind, **options):
            stationxml.write_inventory(data, dest, upper, **options)

    else:
        reads, writes = ("events", "picks"), ("events",)

        def read(src, kind, **options):
            return _picks_or_tables(read_events(src, upper, **options), kind)

        def write(data, dest, kind, **options):
            write_events(data, dest, upper, **options)

    return Format(
        name=f"obspy:{upper}",
        module="obspy",
        description=f"ObsPy's {upper} format",
        reads=reads,
        writes=writes,
        read=read,
        write=write,
        read_options=None,
        write_options=None,
    )


def detected(src: Source, kind: str):
    """Content no aseis format recognized, read by ObsPy's own detection
    (events and picks: ``obspy.read_events``; stations:
    ``aseis.read_inventory``)."""
    if kind == "stations":
        return stationxml.read_stations(src)
    return _picks_or_tables(read_events(src), kind)


def _read_quakeml(src: Source, kind: str):
    return _picks_or_tables(read_events(src, "QUAKEML"), kind)


def _write_quakeml(data, dest, kind: str) -> None:
    write_events(data, dest, "QUAKEML")


FORMATS = (
    Format(
        name="quakeml",
        module="obspy",
        description="QuakeML 1.2 event files (read and written by ObsPy)",
        reads=("events", "picks"),
        writes=("events",),
        read=_read_quakeml,
        write=_write_quakeml,
        sniff=lambda src, kind: xml_root(src) == "quakeml",
        extensions=(".xml", ".qml", ".quakeml"),
    ),
)
