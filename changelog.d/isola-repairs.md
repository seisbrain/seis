### Added

- `isola.moment_tensors` warns (`RiskySettingWarning`) of an event whose best time is so early that the window begins after the first P wave at the nearest station: its depth, moment and mechanism are then wrong, and an earlier origin time makes them right.

### Changed

- `isola.moment_tensors` states no uncertainties with the default `covariance="none"` unless the setting `data_variance` gives the variance of the noise. Before, it took the squared peak of the farthest station for it, and the uncertainties were the same whatever the noise. The tensors are unchanged. `covariance="noise"` measures the noise in the records.
