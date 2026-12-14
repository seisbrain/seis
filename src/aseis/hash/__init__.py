"""
HASH (Hardebeck & Shearer) focal mechanisms from P-wave polarities and,
optionally, S/P amplitude ratios, computed by the Rust rewrite. See
:func:`focal_mechanisms` for catalogs (ObsPy, obsplus pydantic or event
tables) and :func:`focal_mechanisms_from_arrays` for plain arrays. The environment
variable ``ASEIS_HASH_KERNEL`` selects the grid-search build and is read
once per process; see :func:`kernel`.
"""

from aseis.hash._catalog import (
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
    FAILURES,
    TakeoffTable,
    focal_mechanisms,
    focal_mechanisms_from_arrays,
    kernel,
    takeoff_table,
)

__all__ = [
    "DEFAULTS",
    "FAILURES",
    "DepthClampedWarning",
    "EventSkippedWarning",
    "HashWarning",
    "MechanismFailedWarning",
    "MissingRayWarning",
    "MissingStationWarning",
    "RatioSkippedWarning",
    "TakeoffTable",
    "focal_mechanisms",
    "focal_mechanisms_from_arrays",
    "kernel",
    "takeoff_table",
]
