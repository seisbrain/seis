"""The warnings of `seis.taup` (TauP travel times).

Every class subclasses `TaupWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class TaupWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.taup`."""


class PhaseSkippedWarning(TaupWarning):
    """
    Phases the model cannot have (a reflection or conversion at a depth
    with no discontinuity, such as ``Pv410p`` in a crustal model or ``Pb``
    without a Conrad, or a surface wave of no speed, ``0kmps``), or whose
    arrivals, ray paths or pierce points cannot be computed, left out.
    """


class EventSkippedWarning(TaupWarning, aw.EventSkippedWarning):
    """Events left out: no reference origin, or one without a position."""


class DepthClampedWarning(TaupWarning, aw.DepthClampedWarning):
    """Sources above the model's top (its surface), moved down to it."""


__all__ = [
    "DepthClampedWarning",
    "EventSkippedWarning",
    "PhaseSkippedWarning",
    "TaupWarning",
]
