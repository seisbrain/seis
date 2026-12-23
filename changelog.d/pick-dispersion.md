### Added

- `seis.surface.pick_dispersion` picks the dispersion curve on an image of velocity against frequency or period, with an uncertainty, for `invert_dispersion`. `guide` picks the curve through given points, as a higher mode, and `mode` names it.
- `Patch.dispersion_phase_shift` and `Spool.dispersion_phase_shift` image the dispersion of surface waves along a line of sensors, as shots on geophones or traffic beside a fibre (Park and others 1998).
- `seis.surface.measure_dispersion(source_phase=)`: 0 for the correlation of an earthquake at two stations in line with it. The default, π/4, is what it took before, for noise from all around.
