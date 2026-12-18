"""The warnings of `seis.associate.real` (REAL association).

Every class subclasses `RealWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class RealWarning(aw.SeisWarning):
    """Base class of REAL's warnings."""


class MissingStationWarning(RealWarning, aw.MissingStationWarning):
    """Picks at stations without coordinates are left out."""


class PickSkippedWarning(RealWarning, aw.PickSkippedWarning):
    """Picks that are not P or S (or have no time) are left out."""


__all__ = [
    "MissingStationWarning",
    "PickSkippedWarning",
    "RealWarning",
]
