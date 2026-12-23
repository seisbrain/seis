### Changed

- A velocity model whose P velocities are all below 50 m/s, one in km/s, is a `ValueError` in every program that takes a 1D or 3D model ("velocity_model.vp: must be in m/s, got at most 8 (km/s?)"). It was taken as it was, and gave locations that were wrong without a warning.
