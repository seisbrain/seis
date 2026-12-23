### Added

- `seis.surface.invert_dispersion` finds the S velocities of the layers of a model, with their uncertainties and resolution, from measured phase and group velocities of Rayleigh and Love waves, of any mode. State how wrong the start model may be (`vs_uncertainty`) and over what depth (`smoothing_length`) instead of a damping. The model has the uncertainties as columns, as that of `seis.locate.invert_velocity_model`, and its `attrs` say how well it fits.
- `seis.core.velocity.vp_from_vs` and `seis.core.velocity.density_from_vp` give the P velocity and density that rocks have on average (Brocher, 2005), for a start model.
