"""
ObsPy's event and inventory formats other than QuakeML and StationXML,
read through ObsPy.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import tempfile
from collections.abc import Generator

from seis._seis import common as _common
from seis.io._format import Format
from seis.io._source import Source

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
    with tempfile.TemporaryDirectory(prefix="seis-io-") as tmp:
        path = os.path.join(tmp, "data" + src.extension)
        with open(path, "wb") as f:
            f.write(src.data())
        yield path


def read(src: Source, kind: str, format: str | None = None):
    """The ObsPy catalog (of the ``kind`` events) or inventory (stations) of a file
    in ``format`` (None: ObsPy detects it)."""
    import obspy

    reader = obspy.read_events if kind == "events" else obspy.read_inventory
    try:
        with on_disk(src) as path:
            return reader(path, format=format)
    except Exception as e:  # (ObsPy's readers raise many kinds)
        what = format or f"a file of {kind}"
        raise ValueError(f"{src.name}: not readable as {what}: {e}") from e


#: What the error for a file or format seis does not read adds where ObsPy
#: is missing.
MISSING = " (ObsPy, which is not installed, reads more: pip install 'seis[obspy]')"

#: How ObsPy writes the formats that seis does not.
WRITERS = {
    "events": 'seis.core.to_catalog(catalog).write(path, "NORDIC")',
    "stations": (
        'write(path, "STATIONTXT") of an ObsPy inventory '
        "(seis.Inventory.to_obspy() gives one)"
    ),
}


def installed() -> bool:
    """Whether ObsPy can be imported."""
    return importlib.util.find_spec("obspy") is not None


def require(problem: str, error: type[ValueError] = ValueError) -> None:
    """Raise ``error`` with the ``problem`` that only ObsPy solves if it is not
    installed."""
    if not installed():
        raise error(f"{problem}{MISSING}") from None


def _plugins(group: str) -> set[str]:
    from obspy.core.util.base import ENTRY_POINTS

    return set(ENTRY_POINTS[group])


#: ObsPy's plugin groups that read each kind.
_GROUPS = {"events": "event", "stations": "inventory"}


def fallback(name: str, kind: str) -> Format | None:
    """
    A format record that reads ``kind`` in ObsPy's format ``name``
    (case-insensitive), or None if ObsPy has none or is not installed.
    """
    upper = name.upper()
    group = _GROUPS.get(kind)
    if group is None or not installed() or upper not in _plugins(group):
        return None
    return Format(
        name=f"obspy:{upper}",
        description=f"ObsPy's {upper} format",
        reads=(kind,),
        writes=(),
        read=lambda src, kind: read(src, kind, upper),
    )
