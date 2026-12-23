"""
Surface waves in a layered earth: how fast each mode of the Rayleigh and
Love waves travels at each period, and what in the model it depends on.

`dispersion()` gives the phase and group velocities of the modes, and
`sensitivity()` the same with their partial derivatives to the properties of
each layer. They compute what `srfdis96`, `srfdrr96` and `srfdrl96` of
Computer Programs in Seismology do (Herrmann, 2013). `measure_dispersion()`
measures the curves of earthquakes and of correlations of noise,
`pick_dispersion()` those in the image of a line of sensors
(`seis.Patch.dispersion_phase_shift()`), and `invert_dispersion()` finds the S
velocities of the layers from them. `SETTINGS` has the names and defaults of
their rarely used ``settings``.

Units are SI: velocities in m/s, periods in s, depths and thicknesses in m,
densities in kg/m³.
"""

from seis.surface.core import (
    SETTINGS,
    dispersion,
    dispersion_energy,
    invert_dispersion,
    measure_dispersion,
    pick_dispersion,
    sensitivity,
)

__all__ = [
    "SETTINGS",
    "dispersion",
    "dispersion_energy",
    "invert_dispersion",
    "measure_dispersion",
    "pick_dispersion",
    "sensitivity",
]
