### Changed

- Grids (`seis.core.grid`: travel times, take-off angles, location PDFs, 3D velocity models) are patches (`seis.Patch`) with coordinates in m, and several grids are a spool (`seis.Spool`). They were xarray DataArrays and Datasets, which now raise a `TypeError`. The attrs keep their names, but `units` is `data_units`, and the spacing is that of the coordinates. Results do not change.
- A 3D velocity model is a spool of the grids `vp` and `vs`, named by their attr `quantity`: `model["vp"].values` is `model.select(quantity="vp")[0].data`. This holds for `seis.core.velocity.velocity_grid()`, `layered_to_grid()`, `seis.io.read_velocity_model()` and the example `synthetic3d`.
- `seis.locate.nonlinloc.travel_time_grids()` and `seis.taup.travel_time_grids()` return a spool with a grid per station and phase, in place of a mapping by station and phase: `grids[label, "P"]` is `grids.select(station=label, phase="P")[0]`. In the spool of `travel_time_angle_grids()` each grid of times is followed by that of its angles.
- `grids=` of `seis.locate.nonlinloc` and `seis.locate.growclust` takes a spool or a list of grids, no longer a mapping. The attrs `station` and `phase` say whose times a grid holds, and a grid without them is refused.
- `seis.io.read_grid()` returns a spool whatever the file holds, so `[grid] = read_grid(path)` reads a file of one. NetCDF and zarr files are read whole, not when their values are first used, and need no closing. New files have the layout of the old ones, and old files are still read.
- `seis.core.grid.unpack_angles()` returns a dict of arrays, `azimuth_flag`, `dip` and `quality`.

### Removed

- `seis.io.xarray`. `seis.io.read_grid()`, `write_grid()`, `read_velocity_model()` and `write_velocity_model()` read and write NetCDF and zarr files.
- `seis.core.grid.time_dataset()`. Put the grid of the times and that of the angles in one spool.
