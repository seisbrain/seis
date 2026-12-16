"""
The tables, models and helpers shared by every task.

- `seis.core.tables`: event tables (`EventTables`) and the conversions
  between them and ObsPy and obsplus pydantic catalogs (`to_tables()`,
  `to_obspy()`, `to_pydantic()`).
- `seis.core.stations`: station and channel tables (`station_table()`,
  `channel_table()`) from inventories and tables.
- `seis.core.select`: preferred origins, P/S picks, polarity codes,
  relative times, picks joined to stations.
- `seis.core.velocity`: velocity models as xarray Datasets:
  `~~seis.core.velocity.layered_model()` makes 1D models and
  `~~seis.core.velocity.velocity_grid()` 3D ones.
- `seis.core.traveltime`: first-arrival travel times and takeoff angles
  in 1D models.
- `seis.core.grid`: evenly sampled grids as xarray DataArrays (read and
  write NonLinLoc grid files with `seis.io.read_grid()` and
  `seis.io.write_grid()`).
- `seis.core.proj`: map projections (`Projection`).
- `seis.core.geo`: longitude wrapping, spherical distances and WGS84
  geodesic distances and azimuths.
- `seis.core.times`: ``datetime64[ns]`` conversions.
- `seis.core.warnings`: the warning kinds every program shares.

Differential times are in `seis.locate`
(`seis.locate.catalog_differential_times()`).
"""

from seis.core._events import pick_table
from seis.core.stations import channel_table, station_table
from seis.core.tables import (
    EventTables,
    output_results,
    to_obspy,
    to_pydantic,
    to_tables,
)

__all__ = [
    "EventTables",
    "channel_table",
    "output_results",
    "pick_table",
    "station_table",
    "to_obspy",
    "to_pydantic",
    "to_tables",
]
