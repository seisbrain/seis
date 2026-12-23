### Changed

- TauP has five functions, `travel_times`, `ray_paths`, `pierce_points`, `travel_time_table` and `travel_time_grids`, with their defaults in the signatures. The numbers are the same for the same phases. What to write:

  | Before | Now |
  |---|---|
  | `travel_times_arrays`, `ray_paths_arrays`, `pierce_points_arrays` | `seis.taup.compat.TauPyModel` for a depth (km) and a distance (degrees), `travel_time_table` for the first arrivals at many |
  | `grid_phases={"P": ["ttp"], "S": ["tts"]}` | `phases=("P", "S")`, as in `seis.locate.nonlinloc.travel_time_grids`: the first arrival of each. Other phases have no table or grid |
  | `DEFAULTS` | the signatures |
- `taup.travel_times`, `ray_paths` and `pierce_points` give by default the phases that can be the first P or S, `phases=("ttp", "tts")`, and no longer every phase, so fewer rows. `phases="ttall"` gives every phase, and `seis.taup.compat` still does by default, as ObsPy.
- `taup.travel_time_grids` gives the grids by phase and then by station, as NonLinLoc's does.
- `taup.travel_times`, `ray_paths` and `pierce_points` without any station are an error; they gave an empty table.
- `taup.ray_paths` and `taup.pierce_points` warn of the pairs of an event and a station without an arrival, as `travel_times` does.

### Removed

- TauP: `is_profile`, `LIMITS` and `MODELS` (the models are `"iasp91"`, `"ak135"` and `"prem"`).
