"""
srfdis96, srfdrr96, srfdrl96 and sacmft96 (Computer Programs in Seismology, R. B.
Herrmann): the dispersion of surface waves, its partial derivatives, and the
filters that measure it, in seis's units. See `dispersion()`, `sensitivity()` and
`multiple_filter()`.
"""

from seis.test.reference.surface.core import dispersion, multiple_filter, sensitivity

__all__ = ["dispersion", "multiple_filter", "sensitivity"]
