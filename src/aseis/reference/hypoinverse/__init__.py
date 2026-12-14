"""
Hypoinverse (Klein, USGS) earthquake location.

Use :func:`locate` to locate the events of an ObsPy catalog; the format
helpers in :mod:`aseis.hypoinverse.formats` read and write the station,
crust model and Y2000 archive files.
"""

from aseis.reference.hypoinverse.core import locate
from aseis.reference.hypoinverse.formats import read_archive

__all__ = ["locate", "read_archive"]
