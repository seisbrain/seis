"""
REAL: phase association and location by grid search (Zhang et al., 2019).

`associate()` takes a pick table; the ``catalog`` of its result has the events, as
event tables. `SETTINGS` has the names and defaults of its rarely used ``settings``.
`seis.associate.real.legacy` has the errors of the original,
`seis.associate.real.compat` its command line, and `seis.associate.real.io` reads
and writes its files.
"""

from seis.associate.real import compat, io, legacy
from seis.associate.real.core import SETTINGS, associate

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("zhang2019real",)

__all__ = ["SETTINGS", "associate", "compat", "io", "legacy"]
