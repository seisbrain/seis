### Added

- `seis.locate.invert_velocity_model` finds a layered P and S velocity model from the arrival times of local earthquakes, with a delay for each station and phase and the hypocentres (the "minimum 1D model" that VELEST finds). State how wrong the start model may be (`vp_uncertainty`, `vs_uncertainty`) instead of a damping; the velocities, delays and hypocentres come with uncertainties, and the search is repeated from random start models, with other tops of the layers if you say how wrong these may be (`top_uncertainty`); the uncertainties of the velocities then hold that too. The defaults and the largest inputs are in `seis.locate.VELOCITY_DEFAULTS` and `VELOCITY_LIMITS`.

### Changed

- The `delays=` of `seis.locate.hypoinverse.locate` and `seis.locate.nonlinloc.locate` also take a table with the columns `station`, `p_delay` and `s_delay` (and `network`), as `invert_velocity_model` returns it.
