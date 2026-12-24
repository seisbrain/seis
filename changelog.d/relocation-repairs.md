### Changed

- `grow.relocate` takes a pair of events in either order and in both, as `hdd.relocate` does: the times of `hdd.ph2dt_differential_times` and `wf.correlation_differential_times` go to both programs in one table. Locations stay the same; where a table has pairs with the later event first, clusters of equal size can get each other's number.
