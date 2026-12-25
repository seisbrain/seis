"""
Hypoinverse (Klein, USGS) earthquake location.

Use `locate()` to locate the events of an ObsPy catalog; the format
helpers in `seis.test.reference.hypoinverse.formats` write the station,
crust model and phase files.
"""

from seis.test.reference.hypoinverse.core import locate

__all__ = ["locate"]
