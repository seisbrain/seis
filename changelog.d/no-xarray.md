### Changed

- `seis.taup.travel_time_table()`, `seis.associate.real.travel_time_table()` and `seis.associate.real.io.read_travel_time_table()` return a `pandas.DataFrame` with a row for each node: `phase`, `depth`, `distance`, `time`, `ray_parameter` and the angles. They were xarray Datasets. `table.time.sel(phase="P", depth=10000.0)` becomes `table.query("phase == 'P' and depth == 10000").time`, and one phase as a grid is `rows.pivot(index="distance", columns="depth", values="time")`. `seis.associate.real` takes the rows in any order and refuses a table that lacks a distance at a depth.
