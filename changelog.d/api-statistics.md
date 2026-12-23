### Changed

- `seis.catalog` has nine functions, with their defaults in the signature. The other parameters go in `settings={...}`; `catalog.SETTINGS` has their defaults ([table](../docs/user_guide/catalog.qmd#settings)). The results are the same. What to write:

  | Before | Now |
  |---|---|
  | `decluster_nearest_neighbors(events)` | `decluster(events)` |
  | `decluster_links(events, 2.0)` | `decluster(events, method="links", completeness_magnitude=2.0)` |
  | `decluster_windows(events)` | `decluster(events, method="windows")` |
  | `fractal_dimension`, `b_value`, `threshold` of nearest neighbours | the same names in `settings` |
  | `tau_min`, `tau_max`, `p`, `xk`, `radius_factor` of links | `taumin`, `taumax`, `p1`, `xk`, `rfact` in `settings` |
  | `completeness_magnitude(events, "goodness_of_fit")` | `completeness_magnitude(events, method="goodness_of_fit")` |
  | `correction`, `min_goodness`, `stability_range` | the same names in `settings` |
  | `event_planes(events, 200.0)` | `event_planes(events, max_separation=200.0)` |
  | `max_time_difference` | `max_time_separation` |
  | `min_planarity`, `min_plane_fraction`, `confidence_level` | the same names in `settings` |
  | `DEFAULTS` | the signatures and `SETTINGS` |
- `seis.catalog`: errors in place of empty results. A catalog in which no event has what the function needs (for planes, location errors too); no plane with a focal mechanism, in `compare_planes` without `stress`; a location error of 0 or less as an option (one of 0 in the catalog counts as none); fewer than 3 trials, whose spread says nothing; a setting that the `method` does not use. `event_planes` needs the times of the events only with a `max_time_separation`, and `fault_planes` not at all.
- `seis.catalog.fault_planes`: the `length` and `width` of a fault are those of a rectangle that its events fill evenly, √12 times their standard deviation along the strike and the dip, and its centre is their mean. They reached from the first event to the last, so one stray event or the location errors made the fault larger: in made-up catalogs of three faults by 7 % in width (median) and by more than 28 % in one of ten, now by 0 and 4 %. Where the events crowd in the middle of a fault the sizes are smaller than before ([numbers](../docs/about/catalog.qmd#known-faults)).
- `seis.source`: the functions for spectra and magnitudes have their defaults in the signature, and rarely used parameters in `settings={...}`, by SourceSpec's names; `source.SETTINGS` has their defaults ([table](../docs/user_guide/source.qmd#settings)). What to write:

  | Before | Now |
  |---|---|
  | `signal_pre_time`, `ml_window_length` | `pre`, `window_length` |
  | `motion="acceleration"` | `quantity="acceleration"` |
  | `noise_pre_time`, `taper_halfwidth`, `smooth_width` | `noise_pre_time`, `taper_halfwidth`, `spectral_smooth_width_decades` in `settings` |
  | `t_star_min=a, t_star_max=b`, `fc_min=a, fc_max=b` | `t_star=(a, b)`, `fc=(a, b)` |
  | `p_radiation`, `s_radiation` | `radiation`, for the phase of the spectra |
  | `geometric_spreading="boatwright"`, `spreading_cutoff`, `spreading_exponent` | `geom_spread_model`, `geom_spread_cutoff_distance`, `geom_spread_n_exponent` in `settings` |
  | `weighting="uniform"` | `settings={"weighting": "no_weight"}` |
  | `max_misfit=x` | select rows, `fits[fits["misfit"] <= x]` |
  | `energy_freqmin`, `energy_freqmax` | the band of the spectra |
  | the columns `<name>_lower`, `<name>_upper` | `<name>_lower_uncertainty`, `<name>_upper_uncertainty`: they are distances from the value |
  | the column `snr` of `source_parameters` | `fc_snr`: it speaks for fc, the radius and the stress drop, not for Mw |
  | the column `t_star_at_bound` | compare `fits["t_star"]` with the limits of `t_star`: at a bound it equals one |
  | the `status` 5 (above `max_misfit`), 6 (invalid distance, velocity or density) | none, 5 |
  | `averaged_fits(fits)` | the columns `<name>_count` of `source_parameters`, and the weights of the station magnitudes of `spectral_magnitudes` |
  | `DEFAULTS` | the signatures and `SETTINGS` |
- `seis.source.fit_spectra` takes the densities of a velocity model with a column `density`, which it ignored without a word. The option `density` is for a model without one, and an error with one.
- `seis.source.fit_spectra`: a parameter that is held (two equal bounds) has no uncertainty, nor has what follows from it alone, Q from t* and the radius from fc. It was 0. So in an average of `source_parameters` such a fit has no weight beside fits with that parameter free, where it had the weight of the surest of them. The energy of a fit is no longer a reason for a `FitFailedWarning`: `energy_status` says why it is missing.
- `seis.source.fit_spectra`, `source_parameters` and `horizontal_peaks`: errors in place of empty tables, where no spectrum is of an event of the catalog, no fit is good, or no instrument has two horizontal components.

### Removed

- `seis.catalog`: `COMPLETENESS_METHODS`, `LIMITS`, and the `_arrays` forms. For a table of events, write `{"events": events}` for the catalog.
- `seis.source`: `averaged_fits`, `LIMITS`, `PHASE`, `LOCAL_STATUS`, `SPECTRUM_STATUS`, and the `_arrays` forms. A bound for fc alone on one side is gone too: give both.
