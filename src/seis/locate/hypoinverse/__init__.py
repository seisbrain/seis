"""
Hypoinverse 1.41 (Klein, 2002): locations of earthquakes in a layered velocity
model from P and S picks.

`locate()` takes a catalog, and the ``catalog`` of its result has the new origins.
`SETTINGS` has the names and defaults of its rarely used ``settings``.
`origin_table()` gives the located origins with Hypoinverse's model depth, depth
datum, remark and quality letter as columns. `CrustModel` is a velocity model of one
of Hypoinverse's own kinds. `seis.locate.hypoinverse.io` reads and writes
Hypoinverse's files, and `seis.locate.hypoinverse.legacy` locates with the errors of
the original.
"""

from seis.locate.hypoinverse import io, legacy
from seis.locate.hypoinverse.core import SETTINGS, CrustModel, locate, origin_table

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("klein2002",)

__all__ = ["SETTINGS", "CrustModel", "io", "legacy", "locate", "origin_table"]
