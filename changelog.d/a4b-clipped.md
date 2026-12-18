### Fixed

- `seis.source.clipped_traces` detects saturated records with noise on the plateau (#34). Runs at the record's largest or smallest value count, as before, and so do runs within 2 % of it (measured from the record's median) of at least 3 samples, when they last at least a quarter of their half cycle. A smooth peak never lasts that long. `seis.source.spectra` and `seis.source.wood_anderson` apply the same test, so they now leave such records out with a `ClippedWarning`. Plateaus with noise above about 0.5 % of their level are still missed.

### Changed

- Samples at a record's extreme count as flat only in runs that last at least a quarter of their half cycle. A slow, noise-free record whose peak spans a dozen samples of the same value is no longer flagged as clipped.
