"""The warnings of `seis.greens`.

Every class subclasses `GreensWarning`.
"""

from __future__ import annotations

from seis.core import warnings as aw


class GreensWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.greens`."""


class CoarseStoreWarning(GreensWarning):
    """
    Linear interpolation between grid nodes more than a quarter of the
    shortest S wavelength apart (at the store's ``max_frequency``, or the
    inverse of the shortest source duration if lower): the seismograms are
    approximate. Use a finer store, or ``interpolation="nearest"``.
    """


class ShortSourceWarning(GreensWarning):
    """
    A source time function shorter than 1/``max_frequency`` of the
    store: the seismograms hold frequencies the store does not.
    """
