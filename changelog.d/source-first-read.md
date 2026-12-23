### Added

- `seis.source.spectra` gives an `EventSkippedWarning` for events without a pick of `phase`. With P picks only, it returned no spectra without a word.
- `remove_response` states its `pre_filt` in the attrs of the patches it gives, and `seis.source.spectra` gives a `ResponseWarning` where these corners leave less than the band of the spectra. A fit took the filter for the source: with the corners of the guide's example for magnitudes, stress drops came out 18 to 700 times too large.

### Changed

- An average of one station has no uncertainty: `source_parameters` gives NaN for `<name>_lower` and `<name>_upper`, and the `Mw`, `Me` and `ML` magnitudes in the catalog have none. It was 0, which says that the value is exact.
