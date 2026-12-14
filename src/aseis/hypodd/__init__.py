"""
HypoDD (Waldhauser & Ellsworth, 2000) double-difference relocation and
the ph2dt selection of catalog differential times, computed by a
clean-room Rust rewrite. See :func:`relocate` and
:func:`catalog_differential_times` for ObsPy or obsplus pydantic
catalogs (or the shared event tables of :mod:`aseis.core.tables`),
:func:`relocate_df` for a table of the new origins,
:func:`relocate_arrays`, :func:`ph2dt` and :func:`travel_times` for
arrays, and :mod:`aseis.hypodd.io` for the HypoDD files.
"""

from aseis.hypodd import io
from aseis.hypodd._catalog import (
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
    EVENT_STATUS,
    MAX_BROADCAST_RAYS,
    MAX_DIFF_TIMES,
    MAX_EVENTS,
    MAX_PICKS,
    MAX_STATIONS,
    ORIGIN_COLUMNS,
    PH2DT_STATUS,
    RELOCATE_KEYWORDS,
    catalog_differential_times,
    ph2dt,
    relocate,
    relocate_arrays,
    relocate_df,
    travel_times,
)

__all__ = [
    "CLUSTER_STATUS",
    "DEFAULTS",
    "EVENT_RESULT_COLUMNS",
    "EVENT_STATUS",
    "MAX_BROADCAST_RAYS",
    "MAX_DIFF_TIMES",
    "MAX_EVENTS",
    "MAX_PICKS",
    "MAX_STATIONS",
    "ORIGIN_COLUMNS",
    "PH2DT_STATUS",
    "RELOCATE_KEYWORDS",
    "DataDroppedWarning",
    "EventSkippedWarning",
    "HypoddWarning",
    "MissingStationWarning",
    "NotRelocatedWarning",
    "PickWeightChangeWarning",
    "catalog_differential_times",
    "io",
    "ph2dt",
    "relocate",
    "relocate_arrays",
    "relocate_df",
    "travel_times",
]
