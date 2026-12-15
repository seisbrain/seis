"""The warnings of :mod:`aseis.pyocto` (PyOcto association).

Every class subclasses :class:`PyOctoWarning`, and the shared kind of
:mod:`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class PyOctoWarning(aw.AseisWarning):
    """Base class of the PyOcto port's warnings."""


class MissingStationWarning(PyOctoWarning, aw.MissingStationWarning):
    """Picks at stations without coordinates are left out."""


class PickSkippedWarning(PyOctoWarning, aw.PickSkippedWarning):
    """Picks that are not P or S (or have no time) are left out."""


__all__ = [
    "MissingStationWarning",
    "PickSkippedWarning",
    "PyOctoWarning",
]
