### Changed

- `seis.source.isola` has one function, `moment_tensors`, with the options that a run needs and their defaults in its signature; everything else is in `settings={...}` (`SETTINGS`, and a table in the guide). New names: `trial_depths` (`depths`), `noise_length` (`noise_duration`) and `time_shift=(-10.0, 10.0)` (`time_shift_min`, `time_shift_max`). `time_shift_step`, `source_time_function`, `source_duration`, `datum`, `receiver_depth`, `n_samples` and the parameters of the covariances are settings. An option or setting that a run would not use is an error: a `mechanism` without `mode="fixed"`, a `noise_length` without `covariance="noise"`, a `search_radius` below the `horizontal_spacing`, a `velocity_model` beside a `store`, a setting of another covariance.
- The records decide whether they are velocity or displacement, by their `data_units`; records of several sampling rates are an error, and components of a station at different places too (the station was left out).
- ISOLA's errors are in `seis.source.isola.legacy.moment_tensors` (`legacy_isola=True`).
- A `SearchEdgeWarning` counts the first and last time shift that has a solution as the ends of the search, not those that have none.
- The comment on a mechanism has no bootstrap angle where it was always 0: with `mode="fixed"` and with one station.

### Removed

- `seis.source.isola.moment_tensors_arrays`, `DEFAULTS`, `LIMITS`, `MAX_CONDITION_NUMBER` and `MIN_VARIANCE_REDUCTION`, and the options `motion`, `sampling_rate`, `trial_sources`, `n_best`, `jackknife`, `max_condition_number` and `min_variance_reduction`: a `PoorFitWarning` keeps the limits 10 and 0.5.
