"""
HASH (Hardebeck & Shearer, 2002, 2003): focal mechanisms from P-wave
polarities and, optionally, S/P amplitude ratios.

`focal_mechanisms()` gives a catalog the mechanisms of its events; `SETTINGS` has the
names and defaults of its rarely used ``settings``. `seis.source.hash.io` reads
HASH's own files, and `seis.source.hash.legacy` has HASH v1.2 with its errors.
"""

from seis.source.hash import io, legacy
from seis.source.hash.core import SETTINGS, focal_mechanisms

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("hardebeck2002", "hardebeck2003", "hardebeck2008hash")

__all__ = ["SETTINGS", "focal_mechanisms", "io", "legacy"]
