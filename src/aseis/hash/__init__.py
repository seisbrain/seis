"""
HASH (Hardebeck & Shearer) focal mechanisms from P-wave polarities and,
optionally, S/P amplitude ratios, computed by the Rust rewrite. See
:func:`focal_mechanisms` for catalogs (ObsPy, obsplus pydantic or event
tables) and :func:`focal_mechanisms_arrays` for plain arrays. The environment
variable ``ASEIS_HASH_KERNEL`` selects the grid-search build and is read
once per process; see :func:`kernel`.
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
    "focal_mechanisms",
    "focal_mechanisms_arrays",
    "kernel",
    "takeoff_table",
]
