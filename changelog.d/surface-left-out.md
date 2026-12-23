### Changed

- `surface.measure_dispersion` and `surface.pick_dispersion` warn of periods without a velocity only where no period has one. The other periods have no row, as before.

### Fixed

- `surface.measure_dispersion` with `min_wavelengths=0` gave a velocity of 0 m/s, or an error, for a channel with itself. It has none now.
