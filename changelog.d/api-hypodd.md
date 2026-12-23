### Changed

- HypoDD is two functions, `hdd.ph2dt_differential_times(catalog, stations)` and `hdd.relocate(catalog, stations, velocity_model, differential_times=...)`, with their defaults in the signature. The first has four options (`max_separation`, `max_neighbors`, `min_obs`, `max_obs`), the second five (`max_station_distance`, `min_obs`, `schedule`, `solver`, `start_from`). The other parameters go in `settings={...}`, by the names of HypoDD's files, lengths in m; `hdd.SETTINGS` has their defaults ([table](../docs/user_guide/hypodd.qmd#settings)). With the same options the locations are the same, except where `min_obs` is given without `minlnk` (below). What to write:

  | Before | Now |
  |---|---|
  | `ph2dt_differential_times(min_links=, min_observations=)` | `min_obs`; `minlnk` in `settings` where it is more. `min_obs=4` alone now also makes pairs of 4 times count as neighbors, which changes the pairs: `settings={"minlnk": 8}` with it gives the former ones |
  | `max_observations` | `max_obs` |
  | `min_weight`, `max_pair_station_distance` of `ph2dt_differential_times` | `minwght`, `maxdist` in `settings` |
  | `iterations=[[4, 0.01, ...], ...]` | `schedule`, a DataFrame with named columns: change `hdd.SCHEDULE`, as in `hdd.SCHEDULE.assign(weight_ct_s=0.5)` |
  | `max_centroid_distance`, `start` of `relocate` | `max_station_distance`, `start_from` |
  | `min_pair_station_distance`, `max_pair_station_distance`, `max_azimuthal_gap`, `remove_airquakes` of `relocate` | `minds`, `maxds`, `maxgap`, `iaq` in `settings` |
  | `phases="P"` | select the rows, `dt[dt["phase"] == "P"]` |
  | `relocate_tables(...)`, `.attrs["condition_number"]` | `relocate(...)`; the condition number and the RMS residuals are in the comment of each new origin |
  | `DEFAULTS`, `STATUS` | the signature, `SETTINGS` and `SCHEDULE`; the comment of an event says why it was not relocated |
- HypoDD: a limit of 0 or below is an error, in the options, the `settings` and the `schedule`; only `inf` is no limit. So is a `min_obs` of 0, which relocated groups that no time links as one cluster.
- HypoDD: no uncertainty where the weighted times are no more than the unknowns, or fit exactly. It was exactly 0 m, as in the original.
- HypoDD: a table without differential times, a schedule without a weight for any of the times given and an unknown column of a schedule are errors. The warning about an event that was not relocated says how far the rest of its cluster moved.
- HypoDD: the horizontal uncertainty is the ellipse alone (`max_horizontal_uncertainty`, `min_horizontal_uncertainty` and its azimuth); `horizontal_uncertainty`, which repeated the larger axis, is empty. A confidence level stands beside each uncertainty that is known.
- `hdd.io.read_inputs` gives the arguments of `hdd.relocate`, `hdd.relocate(**hdd.io.read_inputs("hypoDD.inp"))`, with the phases of hypoDD.inp selected and all clusters, whatever its CID. `hdd.io.read_hypodd_inp`, `read_ph2dt_inp` and their writers use the new names, with the iterations as a `schedule`, the layers as a `velocity_model` and the settings in `settings`.
- `hdd.io.write_events`, `write_stations`, `write_dt_ct` and `write_dt_cc` also take the catalog, the stations and the differential times of `hdd.relocate`; number the events first (`sio.number_events`), or give the differential times `id_1` and `id_2`. `write_hypodd_inp` takes a velocity model and the options of `hdd.relocate`.

### Removed

- HypoDD: `relocate_tables`, `relocate_arrays`, `ph2dt_differential_times_arrays`, `travel_times` (use `seis.taup` or `seis.core.traveltime`), `DEFAULTS`, `LIMITS`, `STATUS`, `CLUSTER_STATUS`, `PH2DT_STATUS`, `ORIGIN_COLUMNS` and `EVENT_RESULT_COLUMNS`, and in `hdd.io` the writers of hypoDD's results, `write_reloc`, `write_loc`, `write_res` and `write_sta`; their readers stay. The residuals and the counts of the data that a selection drops are not given any more.
- `seis.locate.events_table`, which only `relocate_tables` took: `core.to_tables({"events": events})` makes a catalog of a table of events.
