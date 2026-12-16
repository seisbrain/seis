"""
Earthquake locations with Hypoinverse 1.41 (Klein, USGS).

See `locate()` for ObsPy catalogs and `locate_arrays()` for plain
arrays, with the settings and their defaults in `DEFAULTS`;
`origin_table()` gives the located origins with Hypoinverse's model
depth, depth datum, remark and quality letter as columns. The
readers and writers handle the original's station, delay, CRH and CRT
model and Y2000 archive (phase) files as columns.
"""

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
from seis.locate.hypoinverse.formats import (
    read_archive,
    read_crh,
    read_crt,
    read_dataset,
    read_delays,
    read_stations,
    write_archive,
    write_crh,
    write_crt,
    write_delays,
    write_stations,
)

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
    "layered_model",
    "locate",
    "locate_arrays",
    "origin_table",
    "read_archive",
    "read_crh",
    "read_crt",
    "read_dataset",
    "read_delays",
    "read_stations",
    "weight_code",
    "weight_codes",
    "write_archive",
    "write_crh",
    "write_crt",
    "write_delays",
    "write_stations",
]
