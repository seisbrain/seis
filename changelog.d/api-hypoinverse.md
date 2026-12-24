### Changed

- Hypoinverse is one function, `hypo.locate(catalog, stations, velocity_model)`, with its options' defaults in the signature. Hypoinverse's other parameters go in `settings={...}`, by its own names, lengths in m and times in s; `hypo.SETTINGS` has their defaults ([table](../docs/user_guide/hypoinverse.qmd#settings)). Locations are the same. What to write:

  | Before | Now |
  |---|---|
  | `trial_depth` | `trial_depths`, one or several |
  | `reading_error` | `pick_uncertainty`, as in the other programs |
  | `use_catalog_trial=False` | `start_from="station"` |
  | `distance_weighting=(4, 250000.0, 1.0, 3.0)` | `full_weight_distance=250000.0`; the other three are `itrdis`, `disw1`, `disw2` in `settings` |
  | `initial_distance_weighting` | `itrdi1`, `discu1`, `disw11`, `disw21` in `settings` |
  | `residual_weighting` | `itrres`, `rmscut`, `rmsw1`, `rmsw2` in `settings` |
  | `max_iterations`, `min_adjustment`, `min_rms_change` | `itrlim`, `dquit`, `drqt` in `settings` |
  | `code_weights`, `s_weight`, `s_offset`, `rms_error_factor`, `min_datum_elevation`, `keep_weak_events` | `wtvals`, `swt`, `posb`, `ercof`, `ielmin`, `ljunk` in `settings` |
  | `dxfix`, `dzmax`, `dzair`, `damp`, `eigtol`, `rback`, `bacfac`, `dxmax`, `d2far`, `weight_thresholds` | the same names in `settings` |
  | `legacy_hypoinverse141=True` | `hypo.legacy.locate(...)`, with the same options |
  | `**hypo.HYPOINVERSE_DEFAULTS` | `trial_depths=7000.0, pick_uncertainty=0.15` |
  | `DEFAULTS` | the signature and `SETTINGS` |
- A velocity table without the column `vs`, or a CSV or Parquet file of one, takes `vp_vs_ratio` in `hypo.locate`, and `sio.read_velocity_model("model.csv", vp_vs_ratio=1.75)` reads one.
- Hypoinverse: a `CrustModel` of the P velocities needs `vp_vs_ratio` or `s_velocity_model`, as a CRH file does. Without them the S times were 1.73 times those of P, whatever the rocks.
- Hypoinverse: `fix_depth=True` with `start_from="station"` needs `trial_depths`: it held every event at 5000 m. An event of a catalog without a depth is not located with `fix_depth=True`, for the same reason. An `itrlim` of 0 with it is an error: the depth moved. A latitude or longitude of exactly 0 is a position, and no longer counts as missing.
- `hypo.io.read_inputs` gives a catalog, a station table and a table of delays, which `hypo.locate` takes. The depths in the catalog are below sea level: those that a file gives below the top of the model are converted, for a model of layers and the default `ielmin`. The table's `delay` is that of P and, times the `vp_vs_ratio` of the call, of S, as before; `nll.locate` takes the table too. The trials of terminator lines go before those of the headers (the option `trials`). Several cards of a station count as one there, the first P and the first S. Picks of a channel of weight 0 are rejected. What a catalog cannot hold is an error that names the event or station: fix codes, a trial depth without an epicentre, used picks of a station with a weight between 0 and 1, and files of which one lacks network codes (the option `letters`).
- Hypoinverse: a comment of an event that was not located says why, in words that tell too few picks, too few channels and picks without weight apart. They were all "not enough usable readings".
- `hypo.io.write_stations`, `write_archive`, `write_crh` and `write_delays` take what `hypo.locate` takes, in place of columns of the files: `hypo.io.write_archive(catalog, stations, "my.phs")`. The guide runs Hypoinverse on them.
- `hypo.io.write_crh` writes three decimals where they fit, not two, and layers whose velocities are the same in the file as one layer, for which the original finds wrong travel times.
- Hypoinverse: of several `trial_depths`, a location that ends far from the stations (`d2far`) no longer hides a usable one with larger residuals. The event counted as not located.
- Hypoinverse: an `eigtol` of 0 and `wtvals` of zeros alone are errors. With the first an unresolved depth had an uncertainty of exactly 0 m.
- `hypo.io.read_crh` gives the `CrustModel` alone, for `hypo.locate(catalog, stations, model, vp_vs_ratio=1.75)`, without its name.
- `hypo.io.read_archive` has the column `header_depth_type`: `G` for depths below sea level (`GEO T`), `M` for those below the top of the model.

### Removed

- Hypoinverse: the `PoorFitWarning` for events that a start at another depth fits better, and the two more locations of each event that it took. On real data the other depth was mostly the worse one. Shallow events can stay kilometres too deep: try `trial_depths=500.0` ([how](../docs/user_guide/hypoinverse.qmd#shallow-events)).
- Hypoinverse: `locate_arrays`, `layered_model`, `weight_code`, `weight_codes`, `distance_azimuth`, `STATUS`, `REMARKS`. `locate` takes event tables, and its warnings and `origin_table` say in words what the codes mean.
- Hypoinverse: the `PickSkippedWarning` for picks with an uncertainty above the last of `weight_thresholds` (0.4 s). Nearly every real catalog has some; their arrivals have a `time_weight` of 0.
