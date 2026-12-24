### Changed

- `seis.source.isola` has one function, `moment_tensors`, with the 11 options that a run needs and their defaults in its signature; everything else is in `settings={...}` (`SETTINGS`, and a table in the guide). New names: `trial_depths` (`depths`), the setting `noise_length` (`noise_duration`), by default four times `window_length`, and `time_shift=(-10.0, 10.0)` (`time_shift_min`, `time_shift_max`). `horizontal_spacing`, `mechanism`, `n_bootstrap`, `time_shift_step`, `source_time_function`, `source_duration`, `datum`, `receiver_depth`, `n_samples` and the parameters of the covariances are settings. An option or setting that a run would not use is an error: a `mechanism` without `mode="fixed"`, a `noise_length` without `covariance="noise"`, a `search_radius` below the `horizontal_spacing`, a `velocity_model` beside a `store`, a setting of another covariance.
- The records decide whether they are velocity or displacement, by their `data_units`; records of several sampling rates are an error, and components of a station at different places too (the station was left out).
- ISOLA's errors are in `seis.source.isola.legacy.moment_tensors` (`legacy_isola=True`).
- A `SearchEdgeWarning` counts a best time as an end of the search if the time before or after it has no solution at the best trial source.
- With `mode="double_couple"` a trial source and time without a double couple has no solution, and an event without any is skipped; it got a deviatoric tensor.
- An event is skipped, with the reason, if one of the `trial_depths`, or the catalog's depth where none are given, is not below the model's top (such depths were left out in silence), and if a `store` ends before both the window and the slowest S wave of its model at a station (its final values stood for the rest).
- `freqmax` can be at most a quarter of the sampling rate with a `store` too.
- The offset of a record is the median of the samples after the last missing one before the origin time, as after a gap.
- The `use_z`, `use_n` and `use_e` of `station_settings` must be booleans: the text "False" and 0 are errors.
- The magnitude is the event's preferred one if it had none.
- An uncertainty of exactly 0 is missing, and so is that of a time or depth of which one value has a solution.
- The comment on a mechanism and the `PoorFitWarning` give every variance reduction in %.
- The comment on a mechanism has no bootstrap angle where it was always 0: with `mode="fixed"` and with one station.

### Removed

- `seis.source.isola.io.read_elemse`, `read_elemse_inputs` and `write_elemse`: ISOLA's elementary seismograms, which seis does not use.
- `seis.source.isola.moment_tensors_arrays`, `DEFAULTS`, `LIMITS`, `MAX_CONDITION_NUMBER` and `MIN_VARIANCE_REDUCTION`, and the options `motion`, `sampling_rate`, `trial_sources`, `n_best`, `jackknife`, `max_condition_number` and `min_variance_reduction`: a `PoorFitWarning` keeps the limits 10 and 0.5.
