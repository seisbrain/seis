"""The warnings of :mod:`aseis.hash` (HASH focal mechanisms).

Every class subclasses :class:`HashWarning`, and the shared kind of
:mod:`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class HashWarning(aw.AseisWarning):
    """Base class of the warnings of :mod:`aseis.hash`."""


class EventSkippedWarning(HashWarning, aw.EventSkippedWarning):
    """Events left out: no usable origin, or a source below the tables."""


class MechanismFailedWarning(HashWarning):
    """
    Events for which HASH found no mechanism (quality E or F).

    Not a :class:`aseis.core.warnings.LocationFailedWarning`: the events'
    locations are given, not computed.
    """


class DepthClampedWarning(HashWarning, aw.DepthClampedWarning):
    """Perturbed source depths below the takeoff tables, clamped to them."""


class MissingStationWarning(HashWarning, aw.MissingStationWarning):
    """
    Polarities and S/P ratios at stations without coordinates in
    ``stations`` (with velocity models), left out.
    """


class RatioSkippedWarning(HashWarning):
    """
    S/P ratios left out: not positive numbers, or of no event in the
    catalog (one warning for each).
    """


class MissingRayWarning(HashWarning):
    """
    Polarities and S/P ratios left out (without velocity models) because
    no arrival of their event's reference origin gives a ray at their
    station.
    """


__all__ = [
    "DepthClampedWarning",
    "EventSkippedWarning",
    "HashWarning",
    "MechanismFailedWarning",
    "MissingRayWarning",
    "MissingStationWarning",
    "RatioSkippedWarning",
]
