"""
Hypoinverse (Klein, USGS) earthquake location.

Use `locate()` to locate the events of an ObsPy catalog; the format
helpers in `seis.test.reference.hypoinverse.formats` read and write the station,
crust model and Y2000 archive files.
"""

from seis.test.reference.hypoinverse.core import locate
from seis.test.reference.hypoinverse.formats import read_archive

__all__ = ["locate", "read_archive"]
