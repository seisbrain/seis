### Changed

- NonLinLoc is one function, `nll.locate(catalog, stations, velocity_model)`, with its options' defaults in the signature. NonLinLoc's other parameters go in `settings={...}`, by its own names, lengths in m and times in s; `nll.SETTINGS` has their defaults ([table](../docs/user_guide/nonlinloc.qmd#settings)). Locations are the same. What to write:

  | Before | Now |
  |---|---|
  | `gau2` | `model_uncertainty` |
  | `method`, `sigma_time`, `phase_ids`, `search_grid`, `max_memory` | the same names in `settings` |
  | `correlation_length`, `n_samples`, `seed` | `corr_len`, `num_scatter`, `random_seed` in `settings` |
  | `octree=(10, 10, 5, 10.0, 20000, True)` | `init_num_cells=(10, 10, 5)`, `min_node_size=10.0`, `max_num_nodes=20000`, `stop_on_min_node_size=True` in `settings` |
  | `max_picks`, `min_s_picks`, `max_station_grid_distance`, `min_station_grid_distance` | `max_num_phases`, `min_num_s_phases`, `max_dist_sta_grid`, `min_dist_sta_grid` in `settings` |
  | `legacy_nonlinloc=True` | `nll.legacy.locate(...)`, with the same options |
  | `nll.travel_time_angle_grids(...)` | `nll.travel_time_grids(..., angles=True)` |
  | `top`, `mode` of `travel_time_grids` | `min_depth`, and `grid_mode` in `settings` |
  | `nll.locate_arrays(..., keep_scatter=True)` | `nll.location_samples(catalog, stations, velocity_model)`, a table of latitude, longitude and depth |
  | `nll.io.read_control_inputs`, `nll.io.read_obs_inputs` | `nll.io.read_inputs(path)`, which gives the catalog, the stations and the options of `nll.locate` |
  | `DEFAULTS` | the signature and `SETTINGS` |
- A velocity table without the column `vs`, or a CSV or Parquet file of one, takes `vp_vs_ratio` in `nll.locate`.
- `nll.io.write_obs(catalog, stations, path)` writes the picks of a catalog, in place of columns of the file.
- NonLinLoc: a comment of an event that was not located says why, in words, and names the side of the search volume.
- `nll.locate` and `nll.travel_time_grids`: `grid_spacing`, `margin` and the other sizes have no effect with a 3D model or 3D grids, which have their own. They were errors.
- `seis.core.grid.station_label` of a station without network and location is its code alone, as in NonLinLoc's own files, not `_S01_--`.

### Removed

- NonLinLoc: the `solver` of the travel times. They come from the former default, the Podvin-Lecomte method, as in NonLinLoc; locations with fast marching differ by some 30 m.
- NonLinLoc: the grid search (`search="grid"`), whose results the oct-tree gives sooner, `pdf_grid`, `keep_pdf`, and the prior weights, instruments, `duplicates` and `exclude` of `locate_arrays`. Reject a pick to leave it out.
- NonLinLoc: the `SearchEdgeWarning` for events at the top of the search volume. The comment of their origin says it: "the depth is at the top of the search: not resolved".
- NonLinLoc: `LIMITS`, `STATUS`, `REASONS`, `DROP_REASONS` and `IGNORE_REASONS`. The warnings and the comments of the events say in words what the codes mean.
