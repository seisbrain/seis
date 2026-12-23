### Added

- `seis.source.spectra` gives an `EventSkippedWarning` for events without a pick of `phase`. With P picks only, it returned no spectra without a word.
- `remove_response` states its `pre_filt` in the attrs of the patches it gives, and `seis.source.spectra` gives a `ResponseWarning` where these corners leave less than the band of the spectra. A fit took the filter for the source: with the corners of the guide's example for magnitudes, stress drops came out 18 to 700 times too large.
- `seis.source.source_parameters` gives a `PoorFitWarning` for events whose fits have a median `snr` below 5. Noise lowers the stress drop there, to about half at 3, and the intervals don't show it.

### Changed

- `seis.source.local_magnitudes` leaves out channels whose peak is less than `min_snr` (default 2) times that of the noise before P, with a `ChannelSkippedWarning`. Pure noise had a magnitude: with it at three of eight stations an ML of 3.41 came out as 1.55 ± 2.36. `min_snr=0` gives the former magnitudes.
- A fit with t* at a bound of its search has a status of its own, 7, in `seis.source.STATUS`: `fit_spectra` names it in its `FitFailedWarning`, and the averages leave it out. It had status 0. With noise at 10 % of the peak that held for 149 of 155 fits, which gave a stress drop of a quarter of the true one. A fixed t* (equal bounds) is not at a bound.
- An average of one station has no uncertainty: `source_parameters` gives NaN for `<name>_lower` and `<name>_upper`, and the `Mw`, `Me` and `ML` magnitudes in the catalog have none. It was 0, which says that the value is exact.
