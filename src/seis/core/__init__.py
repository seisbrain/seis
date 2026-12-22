"""
The tables, models and helpers shared by every task.

- `seis.core.tables`: event tables (`EventTables`) and the conversions
  between them and ObsPy and pydantic catalogs (`to_tables()`,
  `to_catalog()`, `to_pydantic()`; `to_obspy()` for an ordinary, mutable
  ObsPy copy); `concat_tables()` joins several and
  `EventTables.select()` keeps some events.
- `seis.core.stations`: station and channel tables (`station_table()`,
  `channel_table()`) from inventories and tables.
- `seis.core.select`: preferred origins, P/S picks
  (`~~seis.core.select.phase_picks()`), polarity codes, relative times,
  picks joined to stations.
- `seis.core.velocity`: velocity models:
  `~~seis.core.velocity.layered_model()` makes 1D models, tables with a row
  for each layer, and `~~seis.core.velocity.velocity_grid()` 3D ones, xarray
  Datasets.
- `seis.core.traveltime`: first-arrival travel times and takeoff angles
  in 1D models.
- `seis.core.grid`: evenly sampled grids as xarray DataArrays (read and
  write NonLinLoc grid files with `seis.io.read_grid()` and
  `seis.io.write_grid()`).
- `seis.core.proj`: map projections (`Projection`).
- `seis.core.geo`: longitude wrapping, spherical distances and WGS84
  geodesic distances and azimuths.
- `seis.core.times`: ``datetime64[ns]`` conversions.

Differential times are in `seis.locate`
(`seis.locate.catalog_differential_times()`).

Only what the API reference lists is stable. The rest of these modules serves
the programs of seis and changes with them.
"""

from seis.core.stations import channel_table, station_table
from seis.core.tables import (
    EventTables,
    concat_tables,
    to_catalog,
    to_obspy,
    to_pydantic,
    to_tables,
)

__all__ = [
    "EventTables",
    "channel_table",
    "concat_tables",
    "station_table",
    "to_catalog",
    "to_obspy",
    "to_pydantic",
    "to_tables",
]
