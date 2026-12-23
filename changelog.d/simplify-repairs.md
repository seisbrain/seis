### Fixed

- `seis.locate.nonlinloc.travel_time_grids` does without stations that have no latitude or longitude, as `locate` does. One of them stopped the grids of all.
- `seis.source.local_magnitudes` names the channels without a magnitude, and why, in a `MissingWaveformWarning`: a record that ends in the window, or has missing samples there, was left out without a word.
- `seis.source.fit_spectra` with both `fc_min` and `fc_max` no longer needs a maximum of the noise weights to start from; without one the fit failed.
- `seis.pick.polarity` and `refine` leave a pick without a channel code as it is where several channels hold it, also where one of them has no location code. That one was taken.

### Changed

- `Inventory.select(starttime=...)` leaves out an epoch that ends at that time, as an epoch does not hold its end. A station that was moved then came with its old place too.
- `max_frequency` of `seis.greens.seismograms`, and `freqmax` of `seis.source.isola.moment_tensors` with a `store`, are errors above the frequencies that the store holds.
- A table of differential times without the column `kind` is told what to add.
