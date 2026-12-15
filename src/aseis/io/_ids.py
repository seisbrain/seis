"""
Event numbers for formats whose event ids are integers (HypoDD's and
GrowClust's files). Their writers return the mapping :func:`event_numbers`
gives, so results read back from the original programs can be joined to
the text ids of the event tables.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_DECIMAL = re.compile(r"0|[1-9][0-9]*")


def event_numbers(ids: Iterable[str], *, max_number: int = 2**63 - 1) -> dict[str, int]:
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
