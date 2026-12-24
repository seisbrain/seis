### Changed

- HASH is one function, `hash.focal_mechanisms(catalog, stations, velocity_model, sp_ratios=...)`, with eight options whose defaults are in the signature. HASH's other parameters go in `settings={...}`, by its own names; `hash.SETTINGS` has their defaults ([table](../docs/user_guide/hash.qmd#settings)).

  | Before | Now |
  |---|---|
  | `velocity_models` | `velocity_model`, one or a list |
  | `min_observations` | `min_picks` |
  | `grid_spacing`, `max_mechanisms`, `cutoff_angle`, `min_multiple_probability` | `dang`, `nmax0`, `cangle`, `prob_max` in `settings` |
  | `sp_noise`, `azimuth_uncertainty`, `takeoff_uncertainty`, `max_depth` | `qbadfac`, `sazi`, `sthe`, `dep2` in `settings` |
  | `legacy_hash_v12=True` | `hash.legacy.focal_mechanisms` |
  | `focal_mechanism_inputs`, `focal_mechanisms_arrays` | the columns of `focal_mechanisms` |
- SATSI: `stress_tensor` and `stress_field` have their defaults in the signature. `choose_planes=True` lets the stress choose between the nodal planes, as `max_iterations=10` did. `instability_weight` and `friction` go in `settings={...}` of `stress_tensor`, and `satsi.SETTINGS` has their defaults.
- `stress_field` refuses a `damping` where no two groups with mechanisms are connected, as it has no effect there, and a label in `neighbors` that is none of `groups` and connects nothing. Neighbours that connect no two groups with mechanisms no longer have a part in the choice of the damping, its `trade_off` and the uncertainties.
- `stress_tensor` and `stress_field` refuse `choose_planes=True` with a `fault_plane_probability` of 0 or 1: it changed planes that are known. They say whether the choice `converged`, and mechanisms whose group has no stress no longer count toward that.
- HASH: a comment of an event without a mechanism says why, and takes the place of the one of an earlier run. The warning of events without a mechanism comes only if no event has one. That the rays leave in a narrow ring, or that the depth was fixed, is in the comment of the mechanism instead of a warning. SATSI's warning of groups that determine no stress comes only if none does.
- HASH: an event without usable S/P ratios gets the mechanism and grade it has without `sp_ratios`. Before, the ratios of other events changed them.
- HASH: a takeoff angle outside 0 to 180 degrees and a negative or infinite uncertainty in the catalog are errors that name the observation, whether it is used or not; before, the event failed, or the value was used.

### Fixed

- HASH: shallow events in a model in which no layer is faster than the top, such as a half-space, lost their observations.
- HASH: with `min_picks=0`, an event without any observation got a mechanism.
- HASH: an infinite S/P ratio is left out, as 0 and missing ones are; it failed the event.

### Removed

- HASH: `focal_mechanism_inputs`, `focal_mechanisms_arrays`, `takeoff_table`, `TakeoffTable`, `kernel`, `DEFAULTS`, `LIMITS` and `STATUS`, and the warning of polarities of one sign: they only bound one axis, as the guide says.
- SATSI: `stress_tensor_arrays`, `DEFAULTS`, `LIMITS` and `MAX_CONDITION_NUMBER`. A table of mechanisms goes to `stress_tensor` as `{"focal_mechanisms": table}`. The bootstrap samples and a probability for each mechanism are no longer offered.
- SATSI: `stress_field(damp_time=True)`. Leave out `time_breaks` for a stress that is steady.
- SATSI: the warning of mechanisms that are too alike. Look at `plane_spread` and `condition_number` ([how](../docs/user_guide/satsi.qmd#check)).
