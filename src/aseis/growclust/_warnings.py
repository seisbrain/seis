"""The warnings of :mod:`aseis.growclust` (GrowClust relocations).

Every class subclasses :class:`GrowClustWarning`, and the shared kind of
:mod:`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class GrowClustWarning(aw.AseisWarning):
    """Base class of the warnings of :mod:`aseis.growclust`."""


class UnusableEventWarning(GrowClustWarning, aw.EventSkippedWarning):
    """Events without a usable origin (time, latitude, longitude) are left out."""


class UnknownEventWarning(GrowClustWarning):
    """Differential times name events that are not relocated; they are dropped."""


class MissingStationWarning(GrowClustWarning, aw.MissingStationWarning):
    """Differential times at stations without coordinates or travel-time grids."""


class TravelTimeWarning(GrowClustWarning):
    """Events lie outside the velocity model or travel-time grids."""


class GridSourceWarning(GrowClustWarning):
    """
    A travel-time grid's source is more than 1 m from its station.

    The grid (of another station, or computed in another frame) is used
    anyway.
    """


class DifferentialTimeWarning(GrowClustWarning):
    """Differential times larger than ``tdifmax`` in magnitude are dropped."""


class TimeOutOfRangeWarning(GrowClustWarning, aw.TimeOutOfRangeWarning):
    """
    Relocated origin times outside ``datetime64[ns]``.

    Those events are reported as not relocated (time NaT).
    """


class MissingCorrelationWarning(GrowClustWarning, aw.MissingCorrelationWarning):
    """
    Differential times lack a correlation.

    Cross-correlation differential times (``kind`` "cc") without a
    correlation (``cc`` NaN: failed) are left out; or rows without a
    ``kind`` and with ``cc`` NaN are read as catalog times (rxcor 1.0) next
    to cross-correlation ones.
    """


__all__ = [
    "DifferentialTimeWarning",
    "GridSourceWarning",
    "GrowClustWarning",
    "MissingCorrelationWarning",
    "MissingStationWarning",
    "TimeOutOfRangeWarning",
    "TravelTimeWarning",
    "UnknownEventWarning",
    "UnusableEventWarning",
]
