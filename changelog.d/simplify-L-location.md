### Changed

- `seis.locate.hypoinverse.locate`: a `trial_depth` that is given counts for every event, also with `fix_depth=True`. It was used only for events without a depth in the catalog, without a word, unless `use_catalog_trial=False` was given too. Without a `trial_depth` an event starts at its own depth, else at 5000 m, as before, so `DEFAULTS["trial_depth"]` is None. To start only the events without a depth somewhere else, locate them in a call of their own.
- `seis.locate.nonlinloc.locate` with 3D `grids=`: the search covers all of the volume that they share, as with a 3D `velocity_model=`, and `margin` is an error. It was the stations plus `margin`. For a smaller search give a `search_grid`.
- `seis.locate.nonlinloc.locate` raises a `ValueError` if none of the `grids=` reaches all of the search grid. It gave two warnings and a catalog without new locations.
- The warnings of `seis.locate.nonlinloc.locate` about the sides of the search grid give one advice in all cases. One `SearchEdgeWarning` takes the place of two: for events at a side or the bottom, and for those within one standard deviation of it.
- The `LocalMinimumWarning` of `seis.locate.hypoinverse.locate` has two limits, not four: another start ends more than 1 km away with an RMS lower by a fifth. It names a few more events.
- `seis.locate.hypoinverse.locate` counts the picks that it does not use because their uncertainty is over the last of `weight_thresholds` (0.4 s) in a `PickSkippedWarning`. To use them, give larger `weight_thresholds`.
- `seis.taup` refuses a layered model with a top above sea level, whose layers there it cut off. Shift the tops to start at 0, and give the height of the first as `datum=`.
- `seis.taup.travel_times` says, in its docs and its warning, that a station deeper than the source gets no direct wave, and that `travel_time_table` and `travel_time_grids` have it.
- `seis.locate.invert_velocity_model` with `top_uncertainty=`: `vp_uncertainty` and `vs_uncertainty` hold what wrong tops do to the velocities, so there is nothing to add from `vp_spread` and `vs_spread`, and no `PoorFitWarning` about the spread. It needs `n_trials` of 1 or more.
