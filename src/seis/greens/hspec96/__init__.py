"""
Green's functions of flat, attenuating layers over a half-space by
Herrmann's wavenumber integration (hspec96, Computer Programs in
Seismology): `compute()` for a store, `SETTINGS` for the names and defaults
of its rarely used ``settings``. `seis.greens.hspec96.legacy` repeats the
original programs.
"""

from seis.greens.hspec96 import legacy
from seis.greens.hspec96.core import SETTINGS, compute

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("herrmann2013cps", "bouchon1981", "wang1980")

__all__ = ["SETTINGS", "compute", "legacy"]
