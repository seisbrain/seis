### Changed

- HypoDD is two functions, `hdd.ph2dt_differential_times(catalog, stations)` and `hdd.relocate(catalog, stations, velocity_model, differential_times=...)`, with their defaults in the signature. The first has four options (`max_separation`, `max_neighbors`, `min_obs`, `max_obs`), the second five (`max_station_distance`, `min_obs`, `schedule`, `solver`, `start_from`). The other parameters go in `settings={...}`, by the names of HypoDD's files, lengths in m; `hdd.SETTINGS` has their defaults ([table](../docs/user_guide/hypodd.qmd#settings)). Locations are the same. What to write:

  | Before | Now |
  |---|---|
  | `ph2dt_differential_times(min_links=, min_observations=)` | `min_obs` (`minlnk` in `settings`, where it is more than `min_obs`) |
  | `max_observations` | `max_obs` |
  | `min_weight`, `max_pair_station_distance` of `ph2dt_differential_times` | `minwght`, `maxdist` in `settings` |
  | `iterations=[[4, 0.01, ...], ...]` | `schedule`, a DataFrame with named columns: change `hdd.SCHEDULE`, as in `hdd.SCHEDULE.assign(damping=10.0)` |
  | `max_centroid_distance`, `min_pair_station_distance`, `max_azimuthal_gap`, `remove_airquakes` | `dist`, `minds`, `maxgap`, `iaq` in `settings` |
  | `max_pair_station_distance`, `start` of `relocate` | `max_station_distance`, `start_from` |
  | `phases="P"` | select the rows, `dt[dt["phase"] == "P"]` |
  | `relocate_tables(...)`, `.attrs["condition_number"]` | `relocate(...)`; the condition number and the RMS residuals are in the comment of each new origin |
  | `DEFAULTS`, `STATUS` | the signature, `SETTINGS` and `SCHEDULE`; the comment of an event says why it was not relocated |
- HypoDD: a limit of 0 or below is an error, in the options, the `settings` and the `schedule`; only `inf` is no limit. So is a `min_obs` of 0, which relocated groups that no time links as one cluster.
- HypoDD: no uncertainty where the weighted times are no more than the unknowns. It was exactly 0 m, as in the original.
- `hdd.io.read_inputs` gives the arguments of `hdd.relocate`, `hdd.relocate(**hdd.io.read_inputs("hypoDD.inp"))`, with the phases of hypoDD.inp selected. `hdd.io.read_hypodd_inp`, `read_ph2dt_inp` and their writers use the new names, and the iterations are a `schedule`.

### Removed

- HypoDD: `relocate_tables`, `relocate_arrays`, `ph2dt_differential_times_arrays`, `travel_times` (use `seis.taup` or `seis.core.traveltime`), `DEFAULTS`, `LIMITS`, `STATUS`, `CLUSTER_STATUS`, `PH2DT_STATUS`, `ORIGIN_COLUMNS` and `EVENT_RESULT_COLUMNS`, and in `hdd.io` the writers of hypoDD's results, `write_reloc`, `write_loc`, `write_res` and `write_sta`; their readers stay. The residuals and the counts of the data that a selection drops are not given any more.
- `seis.locate.events_table`, which only `relocate_tables` took: `core.to_tables({"events": events})` makes a catalog of a table of events.
