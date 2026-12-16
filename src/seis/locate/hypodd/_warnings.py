"""The warnings of `seis.locate.hypodd` (HypoDD relocations).

Every class subclasses `HypoddWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class HypoddWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.locate.hypodd`."""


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
    Shown once per session: pick weights now follow seis's catalog rule
    (`seis.core.select.pick_weights()`), and some picks of the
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
