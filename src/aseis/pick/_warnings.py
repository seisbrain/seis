"""The warnings of `aseis.pick` (the pickers).

Every class subclasses `PickWarning`, and the shared kind of
`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class PickWarning(aw.AseisWarning):
    """Base class of the warnings of `aseis.pick`."""


class PickSkippedWarning(PickWarning, aw.PickSkippedWarning):
    """
    Picks `refine()` leaves unchanged (no trace holds them), and picks
    `polarity()` leaves unchanged (not P picks, no vertical trace holds
    them, or a `POLARITY_STATUS` other than measured).
    """


class StationSkippedWarning(PickWarning):
    """
    Stations `ar_aic()` leaves out: no vertical and two horizontals at
    the same time, or components of different sampling rates or sample
    times.
    """


__all__ = [
    "PickSkippedWarning",
    "PickWarning",
    "StationSkippedWarning",
]
