"""The warnings of `seis.locate.nonlinloc` (NonLinLoc location).

Every class subclasses `NonLinLocWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class NonLinLocWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.locate.nonlinloc`."""


class LocationFailedWarning(NonLinLocWarning, aw.LocationFailedWarning):
    """Events not located (rejected on the grid boundary, too few phases...)."""


class EventSkippedWarning(NonLinLocWarning, aw.EventSkippedWarning):
    """Events left out: no usable picks."""


class PickSkippedWarning(NonLinLocWarning, aw.PickSkippedWarning):
    """
    Picks not used, with the reason.

    The reasons are no time, an invalid uncertainty, or a drop by the
    location (``DROP_REASONS``: no grid, grid too small for the search
    grid...). Picks on channels without coordinates
    (`MissingStationWarning`) and duplicates
    (`DuplicatePickWarning`) are skipped picks too.
    """


class MissingStationWarning(PickSkippedWarning, aw.MissingStationWarning):
    """Picks on channels without coordinates (left out)."""


class DuplicatePickWarning(PickSkippedWarning, aw.DuplicatePickWarning):
    """
    Picks dropped by the location as duplicates.

    A duplicate is another pick of the same station and phase
    (``duplicates``).
    """


class GridFailedWarning(NonLinLocWarning):
    """Stations whose travel-time grid could not be computed."""


class SearchEdgeWarning(NonLinLocWarning):
    """
    Events whose maximum-likelihood hypocentre is on an edge of the search
    grid, the top especially: the grid, not the data, bounds them.
    """


__all__ = [
    "DuplicatePickWarning",
    "EventSkippedWarning",
    "GridFailedWarning",
    "LocationFailedWarning",
    "MissingStationWarning",
    "NonLinLocWarning",
    "PickSkippedWarning",
    "SearchEdgeWarning",
]
