"""
Shared helpers of the program interfaces.

- :mod:`aseis.core.tables`: event tables (:class:`EventTables`), conversions
  between them and ObsPy and obsplus pydantic catalogs (:func:`to_tables`,
  :func:`to_obspy`, :func:`to_pydantic`), and result attachment.
- :mod:`aseis.core.schema`: the table columns and their kinds.
- :mod:`aseis.core.select`: preferred origins, P/S picks, polarity codes,
  relative times, picks joined to stations.
- :mod:`aseis.core.times`: ``datetime64[ns]`` conversions.
- :mod:`aseis.core.warnings`, :mod:`aseis.core.params`: shared warning
  kinds and parameter defaults.
- :mod:`aseis.core.geo`: longitude wrapping, spherical distances and WGS84
  geodesic distances and azimuths.
- :mod:`aseis.core.stations`, :mod:`aseis.core.velocity`,
  :mod:`aseis.core.relative`: station tables, velocity models and
  differential times. Velocity models are xarray Datasets:
  :func:`~aseis.core.velocity.layered_model` makes 1D models and
  :func:`~aseis.core.velocity.velocity_grid` 3D ones.
- :mod:`aseis.core.proj`: map projections (:class:`Projection`).
- :mod:`aseis.core.grid`: evenly sampled grids as xarray DataArrays, and
  NonLinLoc grid files.
- :mod:`aseis.core.events`: ObsPy pick tables and result objects for the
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
