"""
GrowClust (Trugman & Shearer, 2017) and GrowClust3D (Trugman et al., 2023):
relocation of events relative to each other from differential times.

`relocate()` takes a catalog, and the ``catalog`` of its result has the new origins.
`SETTINGS` has the names and defaults of its rarely used ``settings``.
`seis.locate.growclust.io` reads GrowClust's own files.
"""

from seis.locate.growclust import io
from seis.locate.growclust.core import SETTINGS, relocate

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("trugman2017", "trugman2023")

__all__ = ["SETTINGS", "io", "relocate"]
