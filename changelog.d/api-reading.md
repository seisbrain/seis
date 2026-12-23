### Changed

- Reading and writing files has one name for each thing, and the tables, grids and velocity models that the programs share have fewer functions. With the options named here numbers are the same, but for S velocities of HASH's files in the last digit. What to write:

  | Before | Now |
  |---|---|
  | `sio.read_...(path, format="csv")`, `sio.write_...(data, path, format="csv")`, `seis.read_inventory(path, format=...)` | `file_format="csv"`, or the name alone in its place, as in `patch.write(path, "SAC")` |
  | `core.to_obspy(tables)` | `core.to_catalog(tables)` |
  | `core.station_table(stations)` | `core.channel_table(stations)`, a row for each epoch of a channel |
  | `sio.read_velocity_model("vzmodel.txt", format="growclust.vzmodel")` | with `gradient_step=250.0` where the file has gradients, and `vp_vs_ratio=1.732` where it has S velocities of 0; both were assumed |
  | `sio.read_velocity_model(path, format="growclust.vzmodel", datum=1500.0)` | `model["depth"] -= 1500.0` |
  | `sio.read_velocity_model("vz.socal", vp_vs_ratio=1.75)` | with `gradient_step=1000.0`, which gives the layers of before, one between two points of the file: it must be at least the widest interval, 1000 m in the files that come with HASH. A smaller step follows the gradient more closely, with other velocities and more layers (250.0: 241 for 61) |
  | `sio.read_grid(path, mmap=False)` | `sio.read_grid(path)`, and `numpy.array(grid.data)` for a copy |
  | `sio.write_velocity_model(model, path, engine=...)` | without `engine` |
  | `sio.write_events(catalog, path, format="NORDIC", ...)` with options of ObsPy | `catalog.write(path, "NORDIC", ...)` of ObsPy |
  | `sio.table.read_csv(path)`, `sio.table.read_parquet(path)` and their writers | `pandas.read_csv(path, dtype=str, na_filter=False)`, as codes such as `00` and `NA` are a number and a missing value to pandas otherwise; `pandas.read_parquet(path)`; `table.to_csv(path, index=False)`, `table.to_parquet(path, index=False)` |
  | `sio.quakeml.write_quakeml(catalog, path)`, `sio.stationxml.write_stationxml(stations, path)`, `sio.grid.read_grid(path)`, `sio.grid.write_grid(grid, path)` | `sio.write_events`, `sio.write_stations`, `sio.read_grid`, `sio.write_grid`, with `file_format` where the name of the file does not say it |
  | `grid.interpolate_latlon(g, latitude, longitude, depth)` | `x, y = grid.projection_of(g).to_xy(latitude, longitude)`, then `grid.interpolate(g, x, y, depth)` |
  | `tables.copy()` of event tables | `tables`, which never change |
- Velocity models with gradients have one rule. A file whose velocities change linearly with depth (GrowClust's, HASH's, TauP's, NonLinLoc's `LAYER`) is refused, by its reader and by every program that takes its path, unless `gradient_step` says how thick (m) the layers may be that it is cut into. Before, GrowClust's files were cut every 250 m and HASH's at their points without a word. `velocity.layered_model_from_profile` follows the same rule: it needs `gradient_step` only where the profile has gradients.
- `seis.Patch.from_timeseries` takes `start` in seconds since 1970 too, as `select` does.
- `patch.write(folder, "SAC")` makes the folder where it is not there. A path without an extension is a folder, as for `spool.write`.
- A table of events or picks without a column `event_id` is refused with the columns that it has, and `sio.read_events` of a CSV file says what goes into the programs instead: `{"events": pandas.read_csv(path, dtype={"event_id": str})}`. An empty magnitude in a table read as text is none.
- An option that the format of a file does not take is an error that names the format and the option. Neighbouring layers with the same velocities in a NonLinLoc `LAYER` model or a velocity file of HASH are one layer (`vz.sgm1`: 58 for 61).

### Removed

- From the reference, as no user needs them: `sio.as_velocity_model`, `sio.KINDS` and the checks and look-ups that the programs share (`velocity.check_layered_model`, `check_velocity_model`, `check_velocity_grid`, `is_layered`, `require_1d`, `velocity_at` and `layer_nodes`, `grid.check_grid`, `stations.StationLookup` and `receiver_elevation`, `select.phase_kind`, `seed_ids`, `NSLC`, `PHASE_CODES` and `POLARITY_CODES`, `tables.PICK_TABLES`). The functions that read and write a model or a table check it.
- `grid.grid_header`, and the column `module` of `sio.formats()`.
