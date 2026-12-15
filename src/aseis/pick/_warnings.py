"""The warnings of :mod:`aseis.pick` (the pickers).

Every class subclasses :class:`PickWarning`, and the shared kind of
:mod:`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class PickWarning(aw.AseisWarning):
    """Base class of the warnings of :mod:`aseis.pick`."""


class PickSkippedWarning(PickWarning, aw.PickSkippedWarning):
    """Picks :func:`refine` leaves unchanged: no trace holds them."""


class StationSkippedWarning(PickWarning):
    """
    Stations :func:`ar_aic` leaves out: no vertical and two horizontals at
    the same time, or components of different sampling rates or sample
    times.
    """


__all__ = [
    "PickSkippedWarning",
    "PickWarning",
    "StationSkippedWarning",
]
