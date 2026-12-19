"""The warnings of `seis.greens`.

Every class subclasses `GreensWarning`.
"""

from __future__ import annotations

from seis.core import warnings as aw


class GreensWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.greens`."""


class CoarseStoreWarning(GreensWarning):
    """
    Linear interpolation between grid nodes more than a tenth of the
    shortest S wavelength apart (at the store's ``max_frequency``, or the
    inverse of the shortest source duration if lower): the seismograms are
    approximate. Midway between nodes a tenth of a wavelength apart, a pulse
    of that frequency loses up to 5% of its amplitude. Use a finer store, or
    ``interpolation="nearest"``.
    """


class ShortSourceWarning(GreensWarning):
    """
    A triangle or boxcar shorter than 2/``max_frequency`` of the store, or
    another source time function shorter than 1/``max_frequency``: the
    seismograms hold frequencies the store does not.
    """


class WavenumberCapWarning(GreensWarning):
    """
    hspec96's low-frequency wavenumber cap ends the sum of a source and a
    receiver at one depth under a free surface, or near it with one of them
    on it, below the wavenumbers the static displacement needs: their static and late
    displacement may be off by tens of percent, or several times near the
    source. The cap rises with the damping ``alp`` over the FFT period: a
    larger ``alp``, or a shorter period (a shorter duration or a higher
    ``max_frequency``), raises it; larger distances need less.
    """
