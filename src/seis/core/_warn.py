"""One aggregated warning per kind and call, pointing at the user's line."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path

from seis.warnings import AdjustedWarning, EventSkippedWarning, PoorFitWarning

#: The seis package directory, whose frames warnings skip.
_PACKAGE = str(Path(__file__).resolve().parents[1])

#: Items (event ids, stations, ...) listed in one warning; the count covers
#: all of them.
MAX_LISTED = 20


def warning_message(
    what: str,
    items: Iterable,
    *,
    noun: str = "event(s)",
    limit: int = MAX_LISTED,
    count: int | None = None,
) -> str:
    """
    The text of an aggregated warning: ``"<n> <noun> <what>: a, b, c and
    <m> more"``. Items are listed once each, in order of first appearance;
    at most ``limit`` are named. ``n`` is ``count`` when given (e.g. the
    number of picks when the items are their stations), else the number
    of distinct items.
    """
    unique = list(dict.fromkeys(str(i) for i in items))
    listed = ", ".join(unique[:limit])
    more = f" and {len(unique) - limit} more" if len(unique) > limit else ""
    n = len(unique) if count is None else count
    return f"{n} {noun} {what}: {listed}{more}"


def warn_events(
    category: type[Warning],
    what: str,
    items: Iterable,
    *,
    noun: str = "event(s)",
    limit: int = MAX_LISTED,
    count: int | None = None,
    stacklevel: int = 2,
) -> bool:
    """
    Emit one warning of ``category`` about ``items`` (event ids, or other
    things named by ``noun``; ``count`` as in `warning_message()`),
    unless there are none. Returns whether a warning was emitted.

    The warning points at the first caller outside the seis package,
    however deep the call: ``stacklevel`` counts only frames outside it
    (2, the default, is that caller; 3 its caller).
    """
    items = list(items)
    if not items:
        return False
    warn(
        category,
        warning_message(what, items, noun=noun, limit=limit, count=count),
        stacklevel=stacklevel,
    )
    return True


def skip_events(what: str, events: Iterable) -> None:
    """One `EventSkippedWarning` about the ``events`` (ids) that are left out,
    ``what`` they are (e.g. ``"without a magnitude"``), unless there are none."""
    warn_events(EventSkippedWarning, f"{what} left out", events)


def not_allowed(noted: Iterable[tuple[str, str, str | None]]) -> None:
    """One `AdjustedWarning` about the values that a file's format does not allow,
    ``(name, value, of)`` each: what it is, its text, and what has it if that is
    known, unless there are none."""
    warn_events(
        AdjustedWarning,
        "are not what the file format allows and are read as missing",
        [f"{name} {v!r}" + (f" of {of}" if of else "") for name, v, of in noted],
        noun="value(s)",
    )


def if_none(data, what: str, category: type[Warning] = EventSkippedWarning) -> None:
    """One warning of ``category`` where there are no ``data`` (``what`` names
    them), as the result is empty then."""
    if not len(data):
        warn(category, f"{what}, so the result is empty")


def search_stopped(best: str, instead: str) -> None:
    """The `PoorFitWarning` of a search that ended before its best ``best``
    (e.g. ``"model"``), with what to try ``instead``."""
    warn(PoorFitWarning, f"the search stopped before its best {best}: try {instead}")


def warn(category: type[Warning], message: str, *, stacklevel: int = 2) -> None:
    """
    Emit one warning of ``category`` pointing at the first caller outside
    the seis package (``stacklevel`` as in `warn_events()`).
    """
    warnings.warn(
        message, category, stacklevel=stacklevel, skip_file_prefixes=(_PACKAGE,)
    )
