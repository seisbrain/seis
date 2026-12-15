"""
Event numbers for formats whose event ids are integers (HypoDD's and
GrowClust's files). Their writers never number events: they refuse an id
that is not an integer (`integer_ids()`), and `number_events()`
numbers the events of tables first, returning the mapping so that results
read back from the original programs can be joined to the text ids.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

from aseis.core.schema import TABLES
from aseis.core.tables import EventTables, to_tables

_DECIMAL = re.compile(r"0|[1-9][0-9]*")

#: The largest event number (int64).
_MAX = 2**63 - 1


def event_numbers(ids: Iterable[str], *, max_number: int = _MAX) -> dict[str, int]:
    """
    An integer for each distinct text id of ``ids``. An id that is the
    decimal text of an integer from 0 to ``max_number`` keeps that number
    (``"123"`` is 123), so ids read from such a file write back unchanged;
    any other id (``"smi:..."``, ``"007"``, ``"+1"``, ``" 1"``: writing them
    as integers would change them) is numbered after the largest number
    kept, in order of first appearance. ``ValueError`` if the numbers would
    pass ``max_number`` (the largest the format holds).
    """
    ids = list(dict.fromkeys(ids))
    out: dict[str, int] = {}
    for i in ids:
        if not isinstance(i, str):
            raise TypeError(f"event ids are text, not {type(i).__name__}")
        if _DECIMAL.fullmatch(i) and int(i) <= max_number:
            out[i] = int(i)
    numbered = [i for i in ids if i not in out]
    start = max(out.values(), default=0) + 1
    if numbered and start + len(numbered) - 1 > max_number:
        raise ValueError(
            f"{len(numbered)} event ids need numbers above {start - 1}, past the "
            f"largest the format holds ({max_number})"
        )
    out.update((i, start + k) for k, i in enumerate(numbered))
    return out


def number_events(tables) -> tuple[EventTables, dict[str, int]]:
    """
    Number events for a file format whose event ids are integers.

    HypoDD's and GrowClust's formats have integer event ids. An id that is
    the decimal text of an integer (``"123"``) keeps its number; every other
    id (``"smi:local/event/1"``, ``"007"``) is numbered after the largest
    kept, in order of first appearance (in the events table, then the other
    tables). The writers of integer-id formats never number events
    themselves: they refuse other ids.

    Parameters
    ----------
    tables : EventTables, Catalog or pydantic catalog
        Anything `aseis.core.to_tables()` reads (event tables, an ObsPy or
        obsplus pydantic catalog); it is not changed.

    Returns
    -------
    numbered : EventTables
        New event tables whose ``event_id`` columns (in every table) hold
        the numbers as text.
    mapping : dict of str to int
        The number of each original id, to join results read back from
        such files to the original ids.

    Examples
    --------
    >>> import pandas as pd
    >>> import aseis.io as aio
    >>> from aseis import core
    >>> tables = core.EventTables(
    ...     events=pd.DataFrame({"event_id": ["smi:a", "7", "smi:b"]})
    ... )
    >>> numbered, mapping = aio.number_events(tables)
    >>> mapping
    {'smi:a': 8, '7': 7, 'smi:b': 9}
    >>> numbered.events["event_id"].tolist()
    ['8', '7', '9']
    """
    tables = to_tables(tables)
    frames = tables.as_dict()
    mapping = event_numbers(
        i for name in TABLES for i in frames[name]["event_id"].tolist()
    )
    text = {k: str(v) for k, v in mapping.items()}
    new = {
        name: df.assign(
            event_id=pd.array(df["event_id"].map(text).tolist(), dtype="str")
        )
        for name, df in frames.items()
    }
    return EventTables._trusted(new, tables.unread), mapping


def integer_ids(values, what: str) -> np.ndarray:
    """
    Event ids to write to an integer-id format, as int64: integers, or the
    decimal text of one (as `number_events()` writes them). ``ValueError``
    naming ``what`` (the column) for any other id, pointing to
    `number_events()`; ids are never numbered or truncated here.
    """
    series = pd.Series(values, copy=False)
    if series.dtype.kind == "i":
        return np.ascontiguousarray(series.to_numpy(np.int64))
    out = np.empty(len(series), dtype=np.int64)
    for k, v in enumerate(series.tolist()):
        number = _integer(v)
        if number is None:
            raise ValueError(
                f"{what}: event id {v!r} is not an integer; number the events "
                "first with aseis.io.number_events, which returns the mapping "
                "to the original ids"
            )
        out[k] = number
    return out


def _integer(value) -> int | None:
    """``value`` as an event number, or None if it is not one."""
    if isinstance(value, str):
        given = _DECIMAL.fullmatch(value) is not None
    elif isinstance(value, float):
        given = value.is_integer()
    else:
        given = isinstance(value, int | np.integer) and not isinstance(value, bool)
    if not given:
        return None
    number = int(value)
    return number if -_MAX - 1 <= number <= _MAX else None
