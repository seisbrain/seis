"""What the location programs share: their result, and the events not located."""

from __future__ import annotations

from typing import Any, NamedTuple

from seis.core import _failed, _warn
from seis.core import tables as T
from seis.warnings import LocationFailedWarning


class Location(NamedTuple):
    """What the ``locate()`` of a location program finds."""

    #: The catalog, of the kind given, with the new origins.
    catalog: Any


def warn_not_located(failed: dict[str, str]) -> None:
    """One warning about the events that were ``failed`` (id: reason)."""
    _warn.warn_events(
        LocationFailedWarning,
        "not located (the events' comments say why)",
        [f"{event} ({reason})" for event, reason in failed.items()],
    )


def output_results(
    catalog,
    tables: T.EventTables,
    results: dict,
    program: str,
    title: str,
    failed: dict[str, str],
):
    """`seis.core._failed.output_results()` of a location program."""
    return _failed.output_results(
        catalog, tables, results, program, f"{title}: not located", failed
    )


__all__ = ["Location", "output_results", "warn_not_located"]
