"""
GrowClust (Trugman & Shearer, 2017) and GrowClust3D (Trugman et al., 2023)
relative relocation from differential times.

`relocate_tables()` works on plain tables (events, stations,
differential times) and returns a result table; `relocate()` wraps it
for catalogs (ObsPy, obsplus pydantic, or the shared event tables of
`seis.core.tables`); `relocate_arrays()` takes numpy arrays.
GrowClust3D takes travel-time grids of `seis.core.grid` (e.g. from
`seis.locate.nonlinloc.travel_time_grids()` of a 3D velocity model, in the
frame of their `seis.core.proj.Projection`).
`seis.locate.growclust.io` reads GrowClust's own input files into those
tables. Lengths are in m and velocities in m/s throughout (tables,
catalogs, arrays and keywords).
"""

from seis.locate.growclust import io
from seis.locate.growclust._catalog import events_table, origin_rows, relocate
from seis.locate.growclust._warnings import (
    DifferentialTimeWarning,
    GridSourceWarning,
    GrowClustWarning,
    MissingCorrelationWarning,
    MissingStationWarning,
    TimeOutOfRangeWarning,
    TravelTimeWarning,
    UnknownEventWarning,
    UnusableEventWarning,
)
from seis.locate.growclust.core import (
    DEFAULTS,
    LIMITS,
    RESULT_COLUMNS,
    TravelTimeTables,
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
    "GridSourceWarning",
    "GrowClustWarning",
    "MissingCorrelationWarning",
    "MissingStationWarning",
    "TimeOutOfRangeWarning",
    "TravelTimeTables",
    "TravelTimeWarning",
    "UnknownEventWarning",
    "UnusableEventWarning",
    "events_table",
    "io",
    "origin_rows",
    "relocate",
    "relocate_arrays",
    "relocate_tables",
    "table_grid",
    "travel_time_tables",
]
