"""
Warning classes shared by the program interfaces, and one aggregated
warning per kind and call.

Each program defines its base class and subclasses the shared kinds, so a
warning can be filtered either by program or by kind::

    from seis.core import warnings as aw

    class HashWarning(aw.SeisWarning):
        "Base class of the warnings of seis.source.hash."

    class EventSkippedWarning(HashWarning, aw.EventSkippedWarning):
        "Events left out: no usable origin."

    aw.warn_events(EventSkippedWarning, "have no origin", skipped_ids)

A program warning subclasses a shared kind only when it means exactly
that kind (so a filter on the kind catches what it names and nothing
else); otherwise it subclasses only its program's base class. The kinds:

- `EventSkippedWarning`: whole events left out of a run (no usable
  origin, too few picks). HASH, NonLinLoc and HypoDD ``EventSkippedWarning``;
  GrowClust ``UnusableEventWarning``.
- `LocationFailedWarning`: a location program ran on an event and
  found no location. Hypoinverse and NonLinLoc ``LocationFailedWarning``;
  HypoDD ``NotRelocatedWarning``. Not HASH's ``MechanismFailedWarning``
  (a mechanism is not a location): that subclasses only ``HashWarning``.
- `PickSkippedWarning`: single picks left out of a run, the rest of
  the event used (no time, out of the time window, invalid uncertainty).
  Hypoinverse and NonLinLoc ``PickSkippedWarning``.
  `DuplicatePickWarning` is its subclass for picks of one station
  and phase.
- `MissingStationWarning`: picks or data at stations without
  coordinates, left out. Hypoinverse, NonLinLoc and GrowClust
  ``MissingStationWarning``.
- `DuplicateWarning`: objects that repeat a resource id within an
  event; `seis.core.tables.to_tables()` keeps the first and leaves the
  others out of the tables. Only the core emits it; programs do not
  subclass it.
- `DepthClampedWarning`: source depths moved to the edge of a model
  or table. HASH ``DepthClampedWarning``.
- `TimeOutOfRangeWarning`, `MissingCorrelationWarning`,
  `StationPositionWarning`: core only.

Warnings about a program's own conditions (GrowClust
``TravelTimeWarning``, NonLinLoc ``GridFailedWarning``, HypoDD
``DataDroppedWarning``, ...) subclass only the program's base class.
"""

from __future__ import annotations

import warnings as _warnings
from collections.abc import Iterable
from pathlib import Path

#: The seis package directory, whose frames warnings skip.
_PACKAGE = str(Path(__file__).resolve().parents[1])

MAX_LISTED = 20
"""
Items (event ids, stations, ...) listed in one warning; the count covers
all of them.
"""


class SeisWarning(UserWarning):
    """Base class of all seis warnings."""


class EventSkippedWarning(SeisWarning):
    """Events left out of a run, e.g. without a usable origin or picks."""


class LocationFailedWarning(SeisWarning):
    """Events for which a program found no solution."""


class MissingStationWarning(SeisWarning):
    """Picks or data at stations without coordinates, left out."""


class PickSkippedWarning(SeisWarning):
    """
    Single picks left out of a run, the rest of their event used (e.g. no
    time, outside the program's time window, an invalid uncertainty).
    """


class DuplicatePickWarning(PickSkippedWarning):
    """Picks of the same station and phase in one event, all but one left out."""


class DuplicateWarning(SeisWarning):
    """
    Objects (picks, origins, magnitudes, focal mechanisms) that repeat a
    resource id within an event: the first is kept, the others are left out
    of the tables, and the event is kept. The message names the event, the
    kind and the id.
    """


class DepthClampedWarning(SeisWarning):
    """Source depths outside a model or table, moved to its edge."""


class MissingCorrelationWarning(SeisWarning):
    """
    Differential times without a cross-correlation coefficient (no ``cc``
    column, or ``cc`` NaN) given to a program that reads one (GrowClust's
    rxcor, which ``min_cc`` selects on): those coefficients are taken as
    1.0. GrowClust's ``MissingCorrelationWarning`` subclasses it.
    """


class StationPositionWarning(SeisWarning):
    """
    Channels or epochs of one station at different positions where one
    position is needed (`seis.core.stations`): a pick whose candidate
    channels are at several positions (left without coordinates), rows of
    one channel epoch listed twice (the first kept), or a program with one
    position per station or label (the first listed used).
    """


class TimeOutOfRangeWarning(SeisWarning):
    """
    Times outside the ``datetime64[ns]`` range (1677-09-21 to 2262-04-11):
    on fields a program does not need (creation times and the like) stored
    as missing; a pick or origin time out of range leaves that pick or
    origin out of the tables (and an event whose reference origin it is,
    with an `EventSkippedWarning`).
    """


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


def warn(category: type[Warning], message: str, *, stacklevel: int = 2) -> None:
    """
    Emit one warning of ``category`` pointing at the first caller outside
    the seis package (``stacklevel`` as in `warn_events()`).
    """
    _warnings.warn(
        message, category, stacklevel=stacklevel, skip_file_prefixes=(_PACKAGE,)
    )


__all__ = [
    "MAX_LISTED",
    "DepthClampedWarning",
    "DuplicatePickWarning",
    "DuplicateWarning",
    "EventSkippedWarning",
    "LocationFailedWarning",
    "MissingCorrelationWarning",
    "MissingStationWarning",
    "PickSkippedWarning",
    "SeisWarning",
    "StationPositionWarning",
    "TimeOutOfRangeWarning",
    "warn",
    "warn_events",
    "warning_message",
]
