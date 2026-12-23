### Fixed

- `seis.locate.nonlinloc.locate` with `grids=` of a 3D model located nothing with the default settings: the search grid reached beyond the grids, and every pick was left out as `grid_too_small` (#213). Now it covers the volume that the grids share, as with `velocity_model=`.
- With a 3D model whose node spacing is not that of the search, `seis.locate.nonlinloc.locate` could leave out every pick, as the last node of the search grid was beyond the model by rounding.
