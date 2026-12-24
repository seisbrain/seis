### Changed

- One thing has one name in every option and every column of a table. The two ends of a range or of an axis are `<name>_min` and `<name>_max`, as in DASCore; a limit on how many, how far or how large stays `min_<name>` or `max_<name>`. The old names are gone:

  | Was | Is | Where |
  |---|---|---|
  | `starttime`, `start_time`, `start_date` | `time_min` | every table; the coordinates of correlations and stacks |
  | `endtime`, `end_time`, `end_date` | `time_max` | the same |
  | `start`, `end` | `time_min`, `time_max` | `catalog.fit_etas`, `catalog.simulate_etas`; `start` of `examples.make_synthetic` |
  | `starttime=a, endtime=b`, `minlatitude=a, maxlatitude=b`, `minlongitude=a, maxlongitude=b` | `time=(a, b)`, `latitude=(a, b)`, `longitude=(a, b)`, None for an open end | `Inventory.select` |
  | `freqmin`, `freqmax` | `frequency_min`, `frequency_max` | everywhere but in `patch.tr` |
  | `max_frequency` | `frequency_max` | `seis.greens`, `Store.index`, `specfem2d.mesh` |
  | `min_depth`, `max_depth`, `depth_range=(a, b)` | `depth_min`, `depth_max` | everywhere |
  | `max_distance` | `distance_max` | every travel-time table and grid |
  | `max_magnitude` | `magnitude_max` | `catalog.simulate_etas` |
  | `min_slope`, `max_slope` | `slope_min`, `slope_max` | `waveform.local_slopes` |
  | `lag_window=(a, b)` | `lag_min=a, lag_max=b` | `seis.dvv` |
  | `x=(a, b)`, `Section.x` | `x_min=a, x_max=b` | `specfem2d.section` |
  | `velocities=(a, b)` | `velocity_min=a, velocity_max=b` | `surface.measure_dispersion` |
  | `wavelengths=(a, b)` | `wavelength_min=a, wavelength_max=b` | `surface.pick_dispersion` |
  | `fc=(a, b)`, `t_star=(a, b)` | `fc_min=a, fc_max=b`, `t_star_min=a, t_star_max=b` | `source.fit_spectra` |
  | `time_shift=(a, b)` | `time_shift_min=a, time_shift_max=b` | `isola.moment_tensors` |
  | `vp`, `vs` | `velocity_p`, `velocity_s` | `greens.wholespace.compute`, `specfem2d.body` |
  | `model` | `velocity_model` | `greens.Store` (its attribute too), `examples.make_synthetic`, `core.velocity.layered_to_grid`, `core.traveltime.first_arrival`, `io.write_velocity_model`, `hypoinverse.io.write_crt`, `isola.io.write_crustal` |
  | `top` | `depth` | the layers of `seis.greens` and `isola`; no program and no file takes `top` any more |
  | `spacing` | `grid_spacing` | `core.grid.make_grid`, `core.velocity.velocity_grid`, `core.velocity.layered_to_grid` |
  | `mag`, `mag_uncertainty`, ... | `magnitude`, `magnitude_uncertainty`, ... | the table `magnitudes` |
  | `time` | `travel_time` | `taup.travel_time_table`, `real.io.read_travel_time_table`, `core.grid.travel_time_and_angles` |
  | `dvv_error`; `distance` of `dvv.dtw` | `dvv_uncertainty`; `misfit` | the tables of `seis.dvv` |
  | `takeoff`, `takeoff_uncertainty` | `takeoff_angle`, `takeoff_angle_uncertainty` | `source.radiation_pattern`, `examples.radiation`, `hash.io.read_fpfit_phase` |
  | `tensor` | `moment_tensor` | `examples.radiation` |
  | `on`, `off` | `trigger_threshold`, `detrigger_threshold` | `pick.trigger` |
  | `pick_uncertainty` | `reading_error` | `hypoinverse.locate` |
  | `inventory` | `stations` | `waveform.rotate` |
  | `location` | `source_location` | `greens.basis_seismograms` |
  | `noise` | `noise_level` | `examples.make_source`, `examples.make_swarm`, `examples.make_dvv_pair` |
  | `Clusters.linkage` | `Clusters.tree` | `waveform.cluster` |
  | `dt` | `differential_times` | `locate.check_differential_times`, `hypodd.io.write_dt_ct`, `hypodd.io.write_dt_cc` |
  | `dt=0.01` | `sampling_rate=100.0` | `isola.io.write_raw` |
  | `events` | `catalog` | `hypodd.io.write_events` |
  | `wave` | `phase` | `core.traveltime.first_arrival`, `hypoinverse.io.write_crh` |
  | `source` | `path` | the readers of `seis.io` and `io.detect_format` |

  `Spool.get_gaps` gives the first and the last sample of an overlap, so `time_min` is never after `time_max`; `duration` is negative as before. A Green's-function store that was written before is not read any more: compute it again.
