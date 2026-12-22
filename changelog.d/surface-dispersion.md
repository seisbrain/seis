### Added

- `seis.surface.dispersion` computes the phase and group velocities of the modes of Rayleigh and Love waves in a layered model, flat or spherical, with water on top if wanted. `seis.surface.sensitivity` adds their partial derivatives to the velocities, density and thickness of each layer. They follow `srfdis96`, `srfdrr96` and `srfdrl96` of Computer Programs in Seismology, but count the modes, so none is skipped where two are close.
