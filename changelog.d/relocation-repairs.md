### Changed

- `grow.relocate` takes a pair of events in either order and in both, as `hdd.relocate` does: the times of `hdd.ph2dt_differential_times` and `wf.correlation_differential_times` go to both programs in one table. Locations stay the same; where a table has pairs with the later event first, clusters of equal size can get each other's number.
- `wf.correlation_differential_times` warns (`RiskySettingWarning`) of P windows that reach the S pick of the same event and station: they can measure S. A smaller `post` ends them before it.
- The GrowClust guide says how far to trust depths without a near station.
- The HypoDD guide says what the 95% of SVD hold where errors are independent, and in a catalog that is off as a whole.
- The GrowClust guide says that correlations with two or three decimals tie.
- `max_lag` of `wf.correlation_differential_times` is an error where it is longer than the window, `pre` + `post`, as given in samples or ms.
- The docstring of `wf.cluster` says that it compares every trace with every other, whatever their station and channel.
- Where GrowClust links an event to no other, its warning and comment give the limits with their values and units (`distmax=8000 m`).

### Fixed

- `grow.relocate` relocates a swarm that lies on the date line. It ended with an error on the size of the travel-time table.
- `hdd.SCHEDULE` is a new table each time: `mine = hdd.SCHEDULE`, then changed, no longer changes the default schedule of the session.
