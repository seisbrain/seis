"""
HypoDD (Waldhauser & Ellsworth, 2000) double-difference relocation and the ph2dt
selection of catalog differential times, computed by a clean-room Rust rewrite. See
:func:`relocate` and :func:`catalog_differential_times` for ObsPy or obsplus pydantic
catalogs (or the shared event tables of :mod:`aseis.core.tables`),
:func:`relocate_tables` for a table of the new origins, :func:`relocate_arrays`,
:func:`catalog_differential_times_arrays` and :func:`travel_times` for arrays, and
:mod:`aseis.hypodd.io` for the HypoDD files.
"""

from aseis.hypodd import io
from aseis.hypodd._warnings import (
    DataDroppedWarning,
    EventSkippedWarning,
    HypoddWarning,
    MissingStationWarning,
    NotRelocatedWarning,
    PickWeightChangeWarning,
)
from aseis.hypodd.core import (
    CLUSTER_STATUS,
    DEFAULTS,
    EVENT_RESULT_COLUMNS,
    LIMITS,
    ORIGIN_COLUMNS,
    PH2DT_STATUS,
    STATUS,
    catalog_differential_times,
    catalog_differential_times_arrays,
    relocate,
    relocate_arrays,
    relocate_tables,
    travel_times,
)

__all__ = [
    "CLUSTER_STATUS",
    "DEFAULTS",
    "EVENT_RESULT_COLUMNS",
    "LIMITS",
    "ORIGIN_COLUMNS",
    "PH2DT_STATUS",
    "STATUS",
    "DataDroppedWarning",
    "EventSkippedWarning",
    "HypoddWarning",
    "MissingStationWarning",
    "NotRelocatedWarning",
    "PickWeightChangeWarning",
    "catalog_differential_times",
    "catalog_differential_times_arrays",
    "io",
    "relocate",
    "relocate_arrays",
    "relocate_tables",
    "travel_times",
]
