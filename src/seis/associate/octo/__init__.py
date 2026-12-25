"""
Octo: phase association by octree space-time partitioning, based on PyOcto
(Münchmeyer, 2024).

`associate()` takes a pick table; the ``catalog`` of its result has the events, as
event tables. `SETTINGS` has the names and defaults of its rarely used ``settings``.
`seis.associate.octo.legacy` has the errors of the original, and
`seis.associate.octo.compat` its interface, in its km: PyOcto scripts run with
``import seis.associate.octo.compat as pyocto``.
"""

from seis.associate.octo import compat, legacy
from seis.associate.octo.core import SETTINGS, associate

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("munchmeyer2024pyocto",)

__all__ = ["SETTINGS", "associate", "compat", "legacy"]
