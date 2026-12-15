"""
GrowClust (Trugman & Shearer, 2017) and GrowClust3D (Trugman et al., 2023)
relative relocation from differential times, computed by the Rust rewrite.

:func:`relocate_tables` works on plain tables (events, stations,
differential times) and returns a result table; :func:`relocate` wraps it
for catalogs (ObsPy, obsplus pydantic, or the shared event tables of
:mod:`aseis.core.tables`); :func:`relocate_arrays` takes numpy arrays.
:mod:`aseis.growclust.io` reads GrowClust's own input files into those
tables. Table and catalog depths are in m; array depths and distances in
km.
"""

from aseis.core.relative import catalog_differential_times
from aseis.growclust import io
from aseis.growclust._catalog import events_table, origin_rows, relocate
from aseis.growclust._warnings import (
    DifferentialTimeWarning,
    GrowClustWarning,
    MissingCorrelationWarning,
    MissingStationWarning,
    TimeOutOfRangeWarning,
    TravelTimeWarning,
    UnknownEventWarning,
    UnusableEventWarning,
)
from aseis.growclust.core import (
    DEFAULTS,
    LIMITS,
    RESULT_COLUMNS,
    Projection,
    TravelTimeGrid,
    TravelTimeTables,
    as_travel_time_grid,
    read_nll_grid,
    relocate_arrays,
    relocate_tables,
    table_grid,
    travel_time_tables,
)

__all__ = [
    "DEFAULTS",
    "LIMITS",
    "RESULT_COLUMNS",
    "DifferentialTimeWarning",
    "GrowClustWarning",
    "MissingCorrelationWarning",
    "MissingStationWarning",
    "Projection",
    "TimeOutOfRangeWarning",
    "TravelTimeGrid",
    "TravelTimeTables",
    "TravelTimeWarning",
    "UnknownEventWarning",
    "UnusableEventWarning",
    "as_travel_time_grid",
    "catalog_differential_times",
    "events_table",
    "io",
    "origin_rows",
    "read_nll_grid",
    "relocate",
    "relocate_arrays",
    "relocate_tables",
    "table_grid",
    "travel_time_tables",
]
