"""
HASH (Hardebeck & Shearer) focal mechanisms from P-wave polarities and,
optionally, S/P amplitude ratios, computed by the Rust rewrite. See
`focal_mechanisms()` for catalogs (ObsPy, obsplus pydantic or event
tables) and `focal_mechanisms_arrays()` for plain arrays;
`focal_mechanism_inputs()` gives the arrays of a catalog. The environment
variable ``ASEIS_HASH_KERNEL`` selects the grid-search build and is read
once per process; see `kernel()`.
"""

from aseis.hash._warnings import (
    DepthClampedWarning,
    EventSkippedWarning,
    HashWarning,
    MechanismFailedWarning,
    MissingRayWarning,
    MissingStationWarning,
    RatioSkippedWarning,
)
from aseis.hash.core import (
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
    "RatioSkippedWarning",
    "TakeoffTable",
    "focal_mechanism_inputs",
    "focal_mechanisms",
    "focal_mechanisms_arrays",
    "kernel",
    "takeoff_table",
]
