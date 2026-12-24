### Changed

- `grow.relocate` takes a pair of events in either order and in both, as `hdd.relocate` does: the times of `hdd.ph2dt_differential_times` and `wf.correlation_differential_times` go to both programs in one table. Locations stay the same; where a table has pairs with the later event first, clusters of equal size can get each other's number.
- `wf.correlation_differential_times` warns (`RiskySettingWarning`) of P windows that reach the S pick of the same event and station: they can measure S. A smaller `post` ends them before it.
- The GrowClust guide says how far to trust depths without a near station.

### Fixed

- `grow.relocate` relocates a swarm that lies on the date line. It ended with an error on the size of the travel-time table.
