### Added

- A 1D velocity model may have `density` (kg/m³), `qp` and `qs` besides `vp` and `vs`: `seis.core.velocity.layered_model(..., density=, qp=, qs=)`. `seis.io` keeps them in CSV, Parquet, NetCDF and zarr files. Programs that need only the velocities work as before.

### Fixed

- `greens.hspec96.compute` and `compute_arrays` refused every model file, since reading one dropped or refused density and Q. They read a table (`top` or `depth`) or a NetCDF or zarr model now.
