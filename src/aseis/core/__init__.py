"""
Shared helpers of the program interfaces.

- `aseis.core.tables`: event tables (`EventTables`), conversions
  between them and ObsPy and obsplus pydantic catalogs (`to_tables()`,
  `to_obspy()`, `to_pydantic()`), and result attachment.
- `aseis.core.schema`: the table columns and their kinds.
- `aseis.core.select`: preferred origins, P/S picks, polarity codes,
  relative times, picks joined to stations.
- `aseis.core.times`: ``datetime64[ns]`` conversions.
- `aseis.core.warnings`, `aseis.core.params`: shared warning
  kinds and parameter defaults.
- `aseis.core.geo`: longitude wrapping, spherical distances and WGS84
  geodesic distances and azimuths.
- `aseis.core.stations`, `aseis.core.velocity`,
  `aseis.core.relative`: station tables, velocity models and
  differential times. Velocity models are xarray Datasets:
  `~~aseis.core.velocity.layered_model()` makes 1D models and
  `~~aseis.core.velocity.velocity_grid()` 3D ones.
- `aseis.core.proj`: map projections (`Projection`).
- `aseis.core.grid`: evenly sampled grids as xarray DataArrays, and
  NonLinLoc grid files.
- `aseis.core.events`: ObsPy pick tables and result objects for the
  reference wrappers, made on the tables path.
"""

from aseis.core.events import pick_table
from aseis.core.programs import (
    ProgramError,
    ProgramNotFoundError,
    available_programs,
    program_path,
    run_program,
)
from aseis.core.stations import channel_table, station_table
from aseis.core.tables import (
    EventTables,
    output_results,
    to_obspy,
    to_pydantic,
    to_tables,
)

__all__ = [
    "EventTables",
    "ProgramError",
    "ProgramNotFoundError",
    "available_programs",
    "channel_table",
    "output_results",
    "pick_table",
    "program_path",
    "run_program",
    "station_table",
    "to_obspy",
    "to_pydantic",
    "to_tables",
]
