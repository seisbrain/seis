"""
ISOLA (Sokos & Zahradník, 2008; ISOLA-BaBoo 2024): centroid moment tensors from
three-component waveforms and a 1D model.

`moment_tensors()` gives a catalog the moment tensors of its events; `SETTINGS` has the
names and defaults of its rarely used ``settings``. `seis.source.isola.io` reads
ISOLA's own files, and `seis.source.isola.legacy` has the function with the
original's errors.
"""

from seis.source.isola import io, legacy
from seis.source.isola.core import SETTINGS, moment_tensors

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = (
    "sokos2008",
    "sokos2013",
    "zahradnik2018isola",
    "zahradnik2025isola2024",
    "zahradnik2026baboo",
    "zahradnik2025isolababoo",
    "vackar2017",
)

__all__ = ["SETTINGS", "io", "legacy", "moment_tensors"]
