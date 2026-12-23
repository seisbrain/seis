### Added

- `seis.source.spectra` gives an `EventSkippedWarning` for events without a pick of `phase`. With P picks only, it returned no spectra without a word.
- `remove_response` states its `pre_filt` in the attrs of the patches it gives, and `seis.source.spectra` gives a `ResponseWarning` where these corners leave less than the band of the spectra. A fit took the filter for the source: with the corners of the guide's example for magnitudes, stress drops came out 18 to 700 times too large.
- `seis.source.source_parameters` gives a `PoorFitWarning` for events whose fits have a median `snr` below 5. Noise lowers the stress drop there, to about half at 3, and the intervals don't show it.
- `seis.source.fit_spectra` has a column `t_star_at_bound`, True where t* is at a bound of its search and fc and the stress drop make up for it. Such fits count in the averages, as before. A fixed t* (equal bounds) is not at a bound.

### Changed

- `seis.source.local_magnitudes` leaves out channels whose peak is less than `min_snr` (default 2) times that of the noise before P, with a `ChannelSkippedWarning`. Pure noise had a magnitude: with it at three of eight stations an ML of 3.41 came out as 1.55 ± 2.36. `min_snr=0` gives the former magnitudes. Of several records of a channel that hold the window, the one with the most of the noise is read, whatever their order. A `FewStationsWarning` names the events that lost whole stations to this and have an ML of fewer than three, which carries the sites of these.
- An average of one station has no uncertainty: `source_parameters` gives NaN for `<name>_lower` and `<name>_upper`, and the `Mw`, `Me` and `ML` magnitudes in the catalog have none. It was 0, which says that the value is exact.
