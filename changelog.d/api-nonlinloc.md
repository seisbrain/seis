### Changed

- NonLinLoc is one function, `nll.locate(catalog, stations, velocity_model)`, with its options' defaults in the signature. NonLinLoc's other parameters go in `settings={...}`, by its own names, lengths in m and times in s; `nll.SETTINGS` has their defaults ([table](../docs/user_guide/nonlinloc.qmd#settings)). What to write:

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
  | `projection`, `search_spacing` | the same names in `settings`, also for `travel_time_grids` |
  | `gau2=False` with `sigma_time=0.1` | `model_uncertainty=(0.0, 0.1, 0.1)`; `sigma_time` is for `"GAU_ANALYTIC"` alone |
  | `DEFAULTS` | the signature and `SETTINGS` |
- A velocity table without the column `vs`, or a CSV or Parquet file of one, takes `vp_vs_ratio` in `nll.locate`.
- `nll.io.write_obs(catalog, stations, path)` writes the picks of a catalog, in place of columns of the file.
- NonLinLoc: a comment of an event that was not located says why, in words, and names the side of the search volume.
- `nll.locate` and `nll.travel_time_grids`: an option or setting that has no effect in a call is an error: `margin` with a 3D model, `max_depth` beside a `search_grid`, `sigma_time` with an EDT method.
- `nll.locate` searches exactly to `margin` and `max_depth`, with a layered model or 2D grids; before, it ended up to 1 km short of `margin` and up to 1 km below `max_depth`. The cells of the search shift, and the locations with them, as with any other `margin`: with the defaults by 13 to 65 m across and 0 to 52 m in depth (medians of three data sets; 244 and 412 m for three events with depth uncertainties of some 10 km). 3D models, 3D grids and a `search_grid` give the same locations as before.
- `nll.locate` refuses grids of another place than the station's, two for one station and phase, an empty `grids`, and `delays` for a phase that no pick can have.
- `nll.io.read_inputs` refuses a control file with a statement that would change the locations and that seis does not have, such as `LOCINCLUDE`.
- The comment of an origin has the Vp/Vs of its picks, without the numbers of the search, and says where the depth cannot be told from the top of the search: within its own uncertainty.
- NonLinLoc and Hypoinverse: the comment of an event that was not located is that of the newest run, and goes once the event is located.
- NonLinLoc's origins have a `time_uncertainty` (one standard deviation, with `num_scatter` of 4 or more).
- With `num_scatter` of 1 to 3 the uncertainties come from the cells of the search. They were 0 or of no use.
- `seis.core.grid.station_label` of a station without network and location is its code alone, as in NonLinLoc's own files, not `_S01_--`.

### Removed

- NonLinLoc: the `solver` of the travel times. They come from the former default, the Podvin-Lecomte method, as in NonLinLoc; locations with fast marching differ by some 30 m.
- NonLinLoc: the grid search (`search="grid"`), whose results the oct-tree gives sooner, `pdf_grid`, `keep_pdf`, and the prior weights, instruments, `duplicates` and `exclude` of `locate_arrays`. Reject a pick to leave it out.
- NonLinLoc: the `SearchEdgeWarning` for events at the top of the search volume. The comment of their origin says it: "the depth is not resolved: it may be at the top of the search".
- NonLinLoc: `LIMITS`, `STATUS`, `REASONS`, `DROP_REASONS` and `IGNORE_REASONS`. The warnings and the comments of the events say in words what the codes mean.
