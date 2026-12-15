"""The warnings of :mod:`aseis.hypoinverse` (Hypoinverse locations).

Every class subclasses :class:`HypoinverseWarning`, and the shared kind of
:mod:`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class HypoinverseWarning(aw.AseisWarning):
    """Base class of the warnings of :mod:`aseis.hypoinverse`."""


class LocationFailedWarning(HypoinverseWarning, aw.LocationFailedWarning):
    """Events that could not be located (left unchanged)."""


class MissingStationWarning(HypoinverseWarning, aw.MissingStationWarning):
    """Picks on channels without coordinates (left out)."""


class PickSkippedWarning(HypoinverseWarning, aw.PickSkippedWarning):
    """
    Picks left out of a location.

    Picks without a time, and picks more than 6 minutes from the event's
    reference minute (as Hypoinverse skips them).
    """


class DuplicatePickWarning(PickSkippedWarning, aw.DuplicatePickWarning):
    """More than one P or S pick on a channel (the first is used)."""


__all__ = [
    "DuplicatePickWarning",
    "HypoinverseWarning",
    "LocationFailedWarning",
    "MissingStationWarning",
    "PickSkippedWarning",
]
