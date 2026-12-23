### Changed

- GrowClust is one function, `grow.relocate(catalog, stations, velocity_model, differential_times=...)`, with five options (`min_good_cc`, `max_rms`, `min_obs`, `n_bootstrap`, `seed`) besides `fill_cc`, whose defaults are in its signature. GrowClust's other parameters go in `settings={...}`, by its own names, lengths in m and times in s; `grow.SETTINGS` has their defaults ([table](../docs/user_guide/growclust.qmd#settings)). Locations are the same. What to write:

  | Before | Now |
  |---|---|
  | `min_cc`, `min_good` | `min_good_cc`, `min_obs` |
  | `max_pair_station_distance` | `delmax` in `settings` |
  | `distmax`, `distmax2`, `hshiftmax`, `vshiftmax`, `nclustshiftmin`, `rmedmax`, `boxwid`, `samp_type`, `maxlink`, `nbeststa`, `torgdifmax` | the same names in `settings` |
  | `min_pair_cc`, `n_iterations`, `norm`, `shallow`, `min_ray_parameter`, `vp_vs_ratio` | `rpsavgmin`, `nit`, `irelonorm`, `shallowmode`, `rayparam_min`, `vpvs_factor` in `settings` |
  | `min_depth`, `max_depth`, `depth_spacing`, `min_distance`, `max_distance`, `distance_spacing` | `tt_dep0`, `tt_dep1`, `tt_ddep`, `tt_del0`, `tt_del1`, `tt_ddel` in `settings` |
  | `min_cc_keep=x`, `p_only=True` | select rows, `dt[dt["cc"] >= x]`, `dt[dt["phase"] == "P"]` |
  | `projection` | the `grids` have it. GrowClust3D in a 1D model: `grids=taup.travel_time_grids(stations, model)` |
  | `DEFAULTS` | the signature and `SETTINGS` |
- GrowClust: errors in place of silent choices. A pair of events given both as A, B and as B, A; a station with times of a phase and no grid of it (its other grid was scaled by Vp/Vs); a differential time above 30 s, in any row, which was left out with a warning (`tdifmax` is fixed); no good time at all (none with a `cc` of `min_good_cc` and a station within `delmax`), which gave residuals of NaN; grids with no projection or with different ones, or of none of the stations; an `n_bootstrap` of 1 or 2; a setting that the run does not use.
- GrowClust: `vpvs_factor`, by which `rayparam_min` is multiplied for S, is GrowClust's 1.732 and no longer the mean Vp/Vs of the model. It counts only where `rayparam_min` is above 0.
- GrowClust: an uncertainty counts only the resamples in which a cluster took the event in, and is missing with fewer than 3 of them. The others leave the event at its catalog location: one alone in most of them had an uncertainty of exactly 0 m, as in the original. The uncertainties of events that are always relocated stay the same.
- The table of differential times needs `event_id_1`, `event_id_2`, `network`, `station`, `phase` and `dt`, and for HypoDD `weight` and `kind`. GrowClust reads `cc` and `origin_time_correction` besides, and no other column.
- `grow.io.read_evlist_inputs` gives `EventTables`, which `grow.relocate` takes.

### Removed

- GrowClust: `relocate_tables`, `relocate_arrays`, `travel_time_tables`, `TravelTimeTables`, `table_grid`, `LIMITS` and `RESULT_COLUMNS`. `relocate` takes event tables too, and its new origins have the columns `cluster`, `cluster_size`, `n_dt_p`, `n_dt_s` and `standard_error`; for a table of events `core.to_tables({"events": events})` makes a catalog. The history of the merges, the single bootstrap samples and the travel-time tables are not given any more.
