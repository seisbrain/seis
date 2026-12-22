### Changed

- `seis.source.decompose_moment_tensor`, and the moment tensors of `seis.source.isola` with it, give the nodal plane that dips less first. Which one came first had no rule before, so about a third of all tensors have their planes 1 and 2 exchanged. A plane that is horizontal to within 0.026° is given as `seis.source.hash` gives it: dip 0 and rake -90, with the strike 90° from the slip.

### Fixed

- A vertical T, P or N axis has an azimuth of 0. It was the direction of the rounding errors.
