### Changed

- One thing has one name in every option and every column of a table, and one name means one thing. The two ends of a range are `<name>_min` and `<name>_max`, as in DASCore; limits on a number or a size stay `min_<name>` and `max_<name>`. The old names are gone:

  | Was | Is | Where |
  |---|---|---|
  | `starttime=a, endtime=b` | `time=(a, b)`, None for an open end | `Inventory.select` |
  | `minlatitude=a, maxlatitude=b`, `minlongitude=a, maxlongitude=b` | `latitude=(a, b)`, `longitude=(a, b)` | `Inventory.select` |
  | `start_date`, `end_date` | `time_min`, `time_max` | columns of stations and channels |
  | `starttime`, `endtime` | `time_min`, `time_max` | columns of `get_channels`, `get_gaps`, `clipped_traces`, `peak_ground_motion`, `Clusters.traces` and dv/v |
  | `start_time`, `end_time` | `time_min`, `time_max` | columns of the pickers' tables and of SATSI's groups and FPFIT's reversals |
  | `start`, `end` | `time_min`, `time_max` | `catalog.fit_etas`, `catalog.simulate_etas`; `start` of `examples.make_synthetic` |
  | `max_magnitude` | `magnitude_max` | `catalog.simulate_etas` |
  | `freqmin`, `freqmax` | `frequency_min`, `frequency_max` | `dvv.stretching`, `dvv.mwcs`, `examples.make_dvv_pair`, `pick.ar_aic`, `source.spectra`, `source.isola.moment_tensors` and the columns of its `station_settings` |
  | `max_frequency` | `frequency_max` | `greens.hspec96.compute`, `greens.qseis.compute`, `greens.compute_for_pairs`, `Store.index`, `specfem2d.mesh` |
  | `min_depth`, `max_depth` | `depth_min`, `depth_max` | `octo`, `real`, `nonlinloc`, `taup`, `specfem2d.section`, columns of SATSI's groups |
  | `depth_range=(a, b)` | `depth_min=a, depth_max=b` | `examples.make_synthetic` |
  | `max_distance` | `distance_max` | `taup.travel_time_table`, `taup.travel_time_grids`, `nonlinloc.travel_time_grids` |
  | `velocities=(a, b)` | `velocity_min=a, velocity_max=b` | `surface.measure_dispersion` |
  | `wavelengths=(a, b)` | `wavelength_min=a, wavelength_max=b` | `surface.pick_dispersion` |
  | `fc=(a, b)`, `t_star=(a, b)` | `fc_min=a, fc_max=b`, `t_star_min=a, t_star_max=b` | `source.fit_spectra` |
  | `time_shift=(a, b)` | `time_shift_min=a, time_shift_max=b` | `source.isola.moment_tensors` |
  | `min_slope`, `max_slope` | `slope_min`, `slope_max` | `waveform.local_slopes` |
  | `vp`, `vs` | `velocity_p`, `velocity_s` | `greens.wholespace.compute`, `specfem2d.body` |
  | `on`, `off` | `trigger_threshold`, `detrigger_threshold` | `pick.trigger` |
  | `pick_uncertainty` | `reading_error` | `locate.hypoinverse.locate` |
  | `inventory` | `stations` | `waveform.rotate` |
  | `model` | `velocity_model` | `examples.make_synthetic`, `core.velocity.layered_to_grid`, `io.write_velocity_model`, `hypoinverse.io.write_crt`, `isola.io.write_crustal` |
  | `mag`, `mag_uncertainty`, ... | `magnitude`, `magnitude_uncertainty`, ... | the table `magnitudes` |
  | `time` | `travel_time` | `taup.travel_time_table`, `real.io.read_travel_time_table`, `core.grid.travel_time_and_angles` |
  | `top` | `depth` | the layers of `seis.greens` and `seis.source.isola`; no program and no file takes `top` any more |
  | `dvv_error` | `dvv_uncertainty` | the tables of `seis.dvv` |
  | `Clusters.linkage` | `Clusters.tree` | `waveform.cluster` |
  | `takeoff`, `takeoff_uncertainty` | `takeoff_angle`, `takeoff_angle_uncertainty` | `source.radiation_pattern`, `examples.radiation`, `hash.io.read_fpfit_phase` |
  | `tensor` | `moment_tensor` | `examples.radiation` |
  | `dt` | `differential_times` | `locate.check_differential_times`, `hypodd.io.write_dt_ct`, `hypodd.io.write_dt_cc` |
  | `wave` | `phase` | `hypoinverse.io.write_crh` |
  | `source` | `path` | the readers of `seis.io` and `io.detect_format` |
  | `lat`, `lon` | `latitude`, `longitude` | `core.geo.ecef`, `core.geo.wrap_longitude` |

  A Green's-function store that was written before has the old names and is not read.
