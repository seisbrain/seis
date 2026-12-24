"""The events that a location program did not locate."""

from __future__ import annotations

from seis.core import _failed, _warn
from seis.core import tables as T
from seis.warnings import LocationFailedWarning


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


__all__ = ["output_results", "warn_not_located"]
