"""
Surface waves in a layered earth: how fast each mode of the Rayleigh and
Love waves travels at each period, and what in the model it depends on.

`dispersion()` gives the phase and group velocities of the modes, and
`sensitivity()` the same with their partial derivatives to the properties of
each layer. They compute what `srfdis96`, `srfdrr96` and `srfdrl96` of
Computer Programs in Seismology do (Herrmann, 2013). `invert_dispersion()`
finds the S velocities of the layers from measured curves.

Units are SI: velocities in m/s, periods in s, depths and thicknesses in m,
densities in kg/m³.
"""

from seis.surface.core import (
    DEFAULTS,
    LIMITS,
    dispersion,
    invert_dispersion,
    sensitivity,
)

__all__ = ["DEFAULTS", "LIMITS", "dispersion", "invert_dispersion", "sensitivity"]
