"""The warnings of `seis.associate.octo` (Octo association).

Every class subclasses `OctoWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class OctoWarning(aw.SeisWarning):
    """Base class of Octo's warnings."""


class MissingStationWarning(OctoWarning, aw.MissingStationWarning):
    """Picks at stations without coordinates are left out."""


class PickSkippedWarning(OctoWarning, aw.PickSkippedWarning):
    """Picks that are not P or S (or have no time) are left out."""


__all__ = [
    "MissingStationWarning",
    "OctoWarning",
    "PickSkippedWarning",
]
