"""
Earthquake locations with Hypoinverse 1.41 (Klein, USGS).

See `locate()` for ObsPy catalogs and `locate_arrays()` for plain
arrays, with the settings and their defaults in `DEFAULTS`;
`origin_table()` gives the located origins with Hypoinverse's model
depth, depth datum, remark and quality letter as columns. `io` reads
and writes the original's station, delay, CRH and CRT model and Y2000
archive (phase) files.
"""

from seis.locate.hypoinverse import io
from seis.locate.hypoinverse._catalog import (
    REMARKS,
    STATUS,
    layered_model,
    weight_code,
    weight_codes,
)
from seis.locate.hypoinverse._warnings import (
    DuplicatePickWarning,
    HypoinverseWarning,
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
)
from seis.locate.hypoinverse.core import (
    DEFAULTS,
    HYPOINVERSE_DEFAULTS,
    CrustModel,
    distance_azimuth,
    locate,
    locate_arrays,
    origin_table,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("klein2002",)

__all__ = [
    "DEFAULTS",
    "HYPOINVERSE_DEFAULTS",
    "REMARKS",
    "STATUS",
    "CrustModel",
    "DuplicatePickWarning",
    "HypoinverseWarning",
    "LocationFailedWarning",
    "MissingStationWarning",
    "PickSkippedWarning",
    "distance_azimuth",
    "io",
    "layered_model",
    "locate",
    "locate_arrays",
    "origin_table",
    "weight_code",
    "weight_codes",
]
