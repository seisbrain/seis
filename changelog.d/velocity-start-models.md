### Fixed

- `seis.locate.invert_velocity_model` could end in a poorer model where the start model was too fast in all layers and the earthquakes shallow under a dense network, or where it had one velocity at all depths: velocities 10 to 30 % too high and depths some hundred metres too shallow, mostly without a warning. Its `n_trials` other start models are now slower or faster than yours in all layers together, by up to twice the uncertainties, instead of drawn for each layer by itself, and in every second one the velocities also rise more steeply with depth. `seed` only matters with `top_uncertainty`.

### Changed

- `seis.locate.invert_velocity_model`: in `vp_spread` and `vs_spread` the other start models that fit worse count less, so a `PoorFitWarning` now says that several models fit about as well. With `top_uncertainty` the velocities are the same as without it.
