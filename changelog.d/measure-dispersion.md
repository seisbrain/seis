### Added

- `seis.surface.measure_dispersion` measures the group velocity of Rayleigh and Love waves on the records of earthquakes, and group and phase velocities on correlations of noise, with an uncertainty for each. The whole curve tells how many cycles a phase velocity has, and a `CycleSkippingWarning` and the column `cycles_settled` say where the velocity model does not settle it. The table goes straight into `seis.surface.invert_dispersion`.
- `seis.surface.dispersion_energy` gives the energy of each record over period and group velocity as a patch, to see which wave was followed.

### Changed

- The codes of the channels are read from `seed_id` in a patch that has no `network`, `station`, `location` or `channel`. Such a patch, usually made by hand, counted as one without codes: its ids were missing in tables and in ObsPy streams, and `spool.chunk()` did not join its channels by them. `write()` still needs the codes themselves.
