"""
Green's functions of a layered, attenuating half-space by the
reflectivity method of QSEIS (Wang, 1999): `compute()` for a store,
`SETTINGS` for the names and defaults of its rarely used ``settings``.
`seis.synthetic.qseis.legacy` repeats the original program.
"""

from seis.synthetic.qseis import legacy
from seis.synthetic.qseis.core import SETTINGS, compute

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("wang1999",)

__all__ = ["SETTINGS", "compute", "legacy"]
