### Changed

- Octo and REAL are one function each, `octo.associate(picks, stations, velocity_model)` and `real.associate(picks, stations, velocity_model, search_radius=...)`, with the same names in both and the defaults in the signature: `max_depth`, `min_picks`, `min_p_picks`, `min_s_picks`; Octo's `margin`, `min_depth` and `max_residual`; REAL's `search_radius`, `horizontal_spacing`, `depth_spacing`, `max_station_distance` and `max_rms`. The programs' other parameters go in `settings={...}`, by their own names, lengths in m, velocities in m/s and times in s; `octo.SETTINGS` and `real.SETTINGS` have their defaults ([Octo's](../docs/user_guide/octo.qmd#settings), [REAL's](../docs/user_guide/real.qmd#settings)). What to write for Octo:

  | Before | Now |
  |---|---|
  | `depth_range=(a, b)` | `min_depth=a, max_depth=b` |
  | `pick_match_tolerance` | `max_residual` |
  | `max_station_distance`, `max_location_station_distance` | `association_cutoff_distance`, `location_cutoff_distance` in `settings` |
  | `grid_spacing` | `delta` in `settings` |
  | `min_p_and_s_picks`, `queue_memory_protection_dfs_size`, `xlim`, `ylim`, `projection`, `location_model` | none |
  | `octo.station_tables(..., max_distance=, depth_range=)` | `octo.station_tables(..., margin=, min_depth=, max_depth=)`, the values given to `associate`; `grid_spacing` stays |
  | `solver="fmm"`, of `octo.station_tables` too | none: always `"plfd"` |
  | `legacy_pyocto=True` | `octo.legacy.associate` |
  | all others | the same names in `settings` |

  And for REAL:

  | Before | Now |
  |---|---|
  | `std0` | `max_rms` |
  | `min_interevent_time`, `max_azimuthal_gap` | `tint`, `gap` in `settings` |
  | `search_center=(a, b)` | `latref0`, `lonref0` in `settings` |
  | `surface_p_velocity`, `surface_s_velocity`, `use_elevation` | `s_vp0`, `s_vs0`, `ielev` in `settings` |
  | `sacoef`, `sanum` | `SAcoef`, `SAnum` in `settings` |
  | `min_p_and_s_picks`, `latitude_center` | none |
  | a travel-time table as the model, with `vp0` and `vs0` | the layered model itself |
  | `legacy_real=True` | `real.legacy.associate` |
  | all others | the same names in `settings` |
- Octo and REAL find events from P picks alone: `min_s_picks` is 0 (it was 3 and 2), and there is no smallest number of stations with both phases any more (it was 3 and 2). On picks of PhaseNet at Ridgecrest and La Habra they find the same catalogued earthquakes as before, and at most 3 events in 166 more. Give `min_s_picks=3` for Octo's former minimum of S picks.
- REAL takes a layered velocity model, as every other program does, and makes the table of travel times and `vp0` and `vs0` from it ([how](../docs/about/real.qmd#travel-times)). `max_station_distance` may be any distance, and `inf` is no limit; before, one beyond the table was an error. In a layered model with a distance beyond the farthest stations, such as 300 km or `inf`, the weights of the picks differ a little from before, and so do some locations: in four such runs on two studies the events and their picks are the same, and 14 of 420 depths moved by more than 100 m. A fixed `latref0` and `lonref0` may be anywhere.
- Octo and REAL: a pick table needs `network`, `station`, `phase_hint` and `time` only.
- `octo.station_tables` keeps the search and the depths of the stations it was made for, and `associate` refuses others, for which the tables have no travel times or wrong ones. Stations without coordinates are an error.
- Octo and REAL refuse different picks with one `resource_id`, a `max_residual` or `max_rms` of 0, a `min_pick_fraction` above 1, a `probability` that is no number (a missing one counts as 1), and settings that have no effect in the run.
- A setting of Octo or REAL given as a keyword is an error that says that it goes in `settings`.

### Removed

- Octo: `associate_tables`, `associate_arrays`, `resolve_model`, `station_projection`, `travel_time_table`, `TravelTimeTable`, `TravelTimeModel`, `StationTables` and `DEFAULTS`. Station delays went with `associate_tables`. PyOcto's scripts run with `seis.associate.octo.compat`.
- REAL: `associate_tables`, `associate_arrays`, `travel_time_table`, `LIMITS` and `DEFAULTS`. The grid node that REAL refines is no longer given; `real.compat.run` writes it, in REAL's files.
