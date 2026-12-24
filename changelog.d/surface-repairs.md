### Added

- `seis.surface.measure_dispersion` gives a `PoorFitWarning` that names the records in which one wave was measured for more than one event, as when an aftershock follows within minutes. The velocities of one of the events are then wrong, by 20 to 30 % for events 30 s apart at 400 km.

### Fixed

- `seis.surface.measure_dispersion`: where a curve bends, the filter's width moves the maximum of the envelope. Half of that was taken out of the arrival time, now all of it is. In a crustal model without noise, the largest error of the group velocities falls from 0.25 to 0.13 %. On records of two earthquakes they change by 0.06 % in the median and by 1.3 % at most.
- `seis.surface.measure_dispersion`: phase velocities of Love waves from correlations of noise were too low, by 0.3 % where the stations are 3 wavelengths apart and by 0.1 % at 5. The phase of Love waves on transverse channels is now that of J0 - J2, not that of J0.
- The docs of `seis.surface.measure_dispersion` say what its column `n_wavelengths` and the setting `min_wavelengths` count: the arrival time in periods, in the crust some 10 % more than the distance in wavelengths. The values are as before.
- The guide to `seis.surface.invert_dispersion` says that start models that agree prove nothing next to a sharp boundary, and to put a boundary that you know of into the start model.
