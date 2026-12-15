"""The warnings of :mod:`aseis.hypodd` (HypoDD relocations).

Every class subclasses :class:`HypoddWarning`, and the shared kind of
:mod:`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class HypoddWarning(aw.AseisWarning):
    """Base class of the warnings of :mod:`aseis.hypodd`."""


class EventSkippedWarning(HypoddWarning, aw.EventSkippedWarning):
    """Events left out: no origin, or one without a time, latitude,
    longitude or depth."""


class DataDroppedWarning(HypoddWarning):
    """Differential times not used: of unknown (or skipped) events, or
    with a negative weight."""


class MissingStationWarning(HypoddWarning, aw.MissingStationWarning):
    """Picks or differential times at stations without coordinates,
    dropped."""


class PickWeightChangeWarning(HypoddWarning, FutureWarning):
    """
    Shown once per session: pick weights now follow aseis's catalog rule
    (:func:`aseis.core.select.pick_weights`), and some picks of the
    catalog weigh otherwise than under the rule before (1 up to 0.05 s of
    pick uncertainty, then ``(0.05 / uncertainty)**2``; the
    ``reference_uncertainty`` keyword).
    """


class NotRelocatedWarning(HypoddWarning, aw.LocationFailedWarning):
    """Events that kept their origins because HypoDD did not relocate them."""


__all__ = [
    "DataDroppedWarning",
    "EventSkippedWarning",
    "HypoddWarning",
    "MissingStationWarning",
    "NotRelocatedWarning",
    "PickWeightChangeWarning",
]
