"""
HASH (Hardebeck & Shearer) focal mechanisms from P-wave polarities and,
optionally, S/P amplitude ratios. See
`focal_mechanisms()` for catalogs (ObsPy, obsplus pydantic or event
tables) and `focal_mechanisms_arrays()` for plain arrays;
`focal_mechanism_inputs()` gives the arrays of a catalog, and `io` reads
HASH's own input files. The environment
variable ``SEIS_HASH_KERNEL`` selects the grid-search build and is read
once per process; see `kernel()`.
"""

from seis.source.hash import io
from seis.source.hash._warnings import (
    DepthClampedWarning,
    EventSkippedWarning,
    HashWarning,
    MechanismFailedWarning,
    MissingRayWarning,
    MissingStationWarning,
    PolarityCoverageWarning,
    RatioSkippedWarning,
)
from seis.source.hash.core import (
    DEFAULTS,
    LIMITS,
    STATUS,
    TakeoffTable,
    focal_mechanism_inputs,
    focal_mechanisms,
    focal_mechanisms_arrays,
    kernel,
    takeoff_table,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("hardebeck2002", "hardebeck2003", "hardebeck2008hash")

__all__ = [
    "DEFAULTS",
    "LIMITS",
    "STATUS",
    "DepthClampedWarning",
    "EventSkippedWarning",
    "HashWarning",
    "MechanismFailedWarning",
    "MissingRayWarning",
    "MissingStationWarning",
    "PolarityCoverageWarning",
    "RatioSkippedWarning",
    "TakeoffTable",
    "focal_mechanism_inputs",
    "focal_mechanisms",
    "focal_mechanisms_arrays",
    "io",
    "kernel",
    "takeoff_table",
]
