### Changed

- Hypoinverse is one function, `hypo.locate(catalog, stations, velocity_model)`, with its options' defaults in the signature. Hypoinverse's other parameters go in `settings={...}`, by its own names, lengths in m and times in s; `hypo.SETTINGS` has their defaults ([table](../docs/user_guide/hypoinverse.qmd#settings)). Locations are the same. What to write:

  | Before | Now |
  |---|---|
  | `trial_depth` | `trial_depths`, one or several |
  | `use_catalog_trial=False` | `start_from="station"` |
  | `distance_weighting=(4, 250000.0, 1.0, 3.0)` | `full_weight_distance=250000.0`; the other three are `itrdis`, `disw1`, `disw2` in `settings` |
  | `initial_distance_weighting` | `itrdi1`, `discu1`, `disw11`, `disw21` in `settings` |
  | `residual_weighting` | `itrres`, `rmscut`, `rmsw1`, `rmsw2` in `settings` |
  | `max_iterations`, `min_adjustment`, `min_rms_change` | `itrlim`, `dquit`, `drqt` in `settings` |
  | `code_weights`, `s_weight`, `s_offset`, `rms_error_factor`, `min_datum_elevation`, `keep_weak_events` | `wtvals`, `swt`, `posb`, `ercof`, `ielmin`, `ljunk` in `settings` |
  | `dxfix`, `dzmax`, `dzair`, `damp`, `eigtol`, `rback`, `bacfac`, `dxmax`, `d2far`, `weight_thresholds` | the same names in `settings` |
  | `legacy_hypoinverse141=True` | `hypo.legacy.locate(...)`, with the same options |
  | `**hypo.HYPOINVERSE_DEFAULTS` | `trial_depths=7000.0, reading_error=0.15` |
  | `DEFAULTS` | the signature and `SETTINGS` |
- Hypoinverse: a `CrustModel` of the P velocities needs `vp_vs_ratio` or `s_velocity_model`, as a CRH file does. Without them the S times were 1.73 times those of P, whatever the rocks.
- Hypoinverse: `fix_depth=True` with `start_from="station"` needs `trial_depths`: it held every event at 5000 m. A latitude or longitude of exactly 0 is a position, and no longer counts as missing.
- `hypo.io.read_inputs` gives a catalog, a station table and a table of delays, which `hypo.locate` takes. Several cards of a station count as one there, the first P and the first S.

### Removed

- Hypoinverse: the `PoorFitWarning` for events that a start at another depth fits better, and the two more locations of each event that it took. On real data the other depth was mostly the worse one. Shallow events can stay kilometres too deep: try `trial_depths=500.0` ([how](../docs/user_guide/hypoinverse.qmd#shallow-events)).
- Hypoinverse: `locate_arrays`, `layered_model`, `weight_code`, `weight_codes`, `distance_azimuth`, `STATUS`, `REMARKS`. `locate` takes event tables, and its warnings and `origin_table` say in words what the codes mean.
