### Added

- `seis.catalog.b_value` and `fit_etas` give a `RiskySettingWarning` for a catalog that was cut at its completeness magnitude and has finer magnitudes than `magnitude_bin`, such as a download with `minmagnitude=2.5` and two decimals. Half of its lowest bin is missing, which makes b 10 % too small and the branching ratio too large (0.68 in place of 0.57). The message says what to give: a completeness magnitude one bin higher, or the rounding of the magnitudes as `magnitude_bin`. No result changes.

### Fixed

- The example of `seis.catalog.b_positive` runs: its table lacked `latitude` and `longitude`, without which an event has no origin time. The docstring and the guide name the columns it needs.
- The docstring of `seis.catalog.b_value` and the guide give the number of events of magnitude `m` or larger, `10 ** (a_value - b_value * (m - magnitude_bin / 2))`. Read at `m` itself, the law gives 11 % too few (b = 1, bins of 0.1).
