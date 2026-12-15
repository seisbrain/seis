"""
GrowClust (Trugman & Shearer, 2017) and GrowClust3D (Trugman et al., 2023)
relative relocation from differential times, computed by the Rust rewrite.

:func:`relocate_tables` works on plain tables (events, stations,
differential times) and returns a result table; :func:`relocate` wraps it
for catalogs (ObsPy, obsplus pydantic, or the shared event tables of
:mod:`aseis.core.tables`); :func:`relocate_arrays` takes numpy arrays.
GrowClust3D takes travel-time grids of :mod:`aseis.core.grid` (e.g. from
:func:`aseis.nonlinloc.travel_time_grids`, in the frame of their
:class:`aseis.core.proj.Projection`) or a 3D velocity model.
:mod:`aseis.growclust.io` reads GrowClust's own input files into those
tables. Table and catalog depths are in m; array depths and distances in
km.
"""

from aseis.core.relative import catalog_differential_times
from aseis.growclust import io
from aseis.growclust._catalog import events_table, origin_rows, relocate
from aseis.growclust._warnings import (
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
from aseis.growclust.core import (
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
    "catalog_differential_times",
    "events_table",
    "io",
    "origin_rows",
    "relocate",
    "relocate_arrays",
    "relocate_tables",
    "table_grid",
    "travel_time_tables",
]
