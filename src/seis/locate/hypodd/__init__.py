"""
HypoDD (Waldhauser & Ellsworth, 2000) double-difference relocation and the ph2dt
selection of catalog differential times. See
`relocate()` and `ph2dt_differential_times()` for ObsPy or obsplus pydantic
catalogs (or the shared event tables of `seis.core.tables`),
`relocate_tables()` for a table of the new origins, `relocate_arrays()`,
`ph2dt_differential_times_arrays()` and `travel_times()` for arrays, and
`seis.locate.hypodd.io` for the HypoDD files.
"""

from seis.locate.hypodd import io
from seis.locate.hypodd._warnings import (
    DataDroppedWarning,
    DuplicatePickWarning,
    EventSkippedWarning,
    HypoddWarning,
    MissingStationWarning,
    NotRelocatedWarning,
    PickSkippedWarning,
)
from seis.locate.hypodd.core import (
    CLUSTER_STATUS,
    DEFAULTS,
    EVENT_RESULT_COLUMNS,
    LIMITS,
    ORIGIN_COLUMNS,
    PH2DT_STATUS,
    STATUS,
    ph2dt_differential_times,
    ph2dt_differential_times_arrays,
    relocate,
    relocate_arrays,
    relocate_tables,
    travel_times,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("waldhauser2000", "waldhauser2001")

__all__ = [
    "CLUSTER_STATUS",
    "DEFAULTS",
    "EVENT_RESULT_COLUMNS",
    "LIMITS",
    "ORIGIN_COLUMNS",
    "PH2DT_STATUS",
    "STATUS",
    "DataDroppedWarning",
    "DuplicatePickWarning",
    "EventSkippedWarning",
    "HypoddWarning",
    "MissingStationWarning",
    "NotRelocatedWarning",
    "PickSkippedWarning",
    "io",
    "ph2dt_differential_times",
    "ph2dt_differential_times_arrays",
    "relocate",
    "relocate_arrays",
    "relocate_tables",
    "travel_times",
]
