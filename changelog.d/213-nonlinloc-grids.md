### Fixed

- `seis.locate.nonlinloc.locate` with `grids=` of a 3D model locates events with the default `margin`: the automatic search grid ends where the 3D travel-time grids end, as with `velocity_model=`. It reached beyond them, and every pick was left out as `grid_too_small` (#213). A given `margin` is cut in the same way; a given `search_grid` stays as it is. Without a `search_grid`, 3D grids that share no area raise a `ValueError`. 2D grids give the same results as before.
- With a 3D model whose node spacing is not that of the search, `seis.locate.nonlinloc.locate` could leave out every pick, as the last node of the search grid was beyond the model by rounding.

### Changed

- The `PickSkippedWarning` of picks left out as `grid_too_small` gives the extent of the search grid and names `search_grid`, `margin` and `max_depth`. The warnings of events at a side of the search grid say where the travel-time grids end the search.
