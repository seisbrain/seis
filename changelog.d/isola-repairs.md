### Added

- `isola.moment_tensors` warns (`RiskySettingWarning`) of an event whose best time is so early that the window begins after the first P wave at the nearest station: its depth, moment and mechanism are then wrong, and an earlier origin time makes them right.

### Changed

- `isola.moment_tensors` states no uncertainties with the default `covariance="none"` unless the setting `data_variance` gives the variance of the noise. Before, it took the squared peak of the farthest station for it, and the uncertainties were the same whatever the noise. The tensors are unchanged. `covariance="noise"` measures the noise in the records.
- The ISOLA guide says what the stated uncertainties hold: those of the tensor and Mw are about 2 times too small for a well-recorded event whose source is between the trial depths and times. Its table on wrong models is of random mechanisms: a model 10 % too slow puts the event 4 km too deep.
- The ISOLA guide joins the mechanisms, centroids and magnitudes of a result by their event, so that the lines hold for a catalog of many events.
