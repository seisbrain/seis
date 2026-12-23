### Changed

- `seis.source.clipped_traces` has one rule: a record is clipped if at least `clip_samples` samples are at the largest or smallest value of its channel, or at or beyond ±`full_scale`, a new option (counts, default None: not checked). Clipping with noise on top (analog telemetry) and channels stuck near full scale are only found with it: give a value a little below the level where the records flatten.
- `seis.source.local_magnitudes` writes the signal-to-noise ratio of each channel, its peak over that of the noise before P, into the `snr` of its `AML` amplitude, also with `min_snr=0`.
- `seis.source.source_parameters` has a column `fc_snr` in place of its `PoorFitWarning` about noisy events: use the fc, radius and stress drop of `params[params.fc_snr >= 5]`.
- `seis.source.spectral_magnitudes(catalog, fits, *, n_iqr=1.5)` averages the fits itself: write it without the table of `source_parameters`, and give `n_iqr` again if you gave it there. To leave out events, leave out their fits.
- `seis.source.fit_spectra` no longer holds Mw within 10 % of the values at the low frequencies. That held back the fits of events near Mw 0, and of large events whose corner lies below the band.

### Removed

- The option `mw_variability` of `seis.source.fit_spectra`.
- The column `n_iqr` of `seis.source.source_parameters`.
- `FewStationsWarning` is gone. To leave out local magnitudes of few stations, write `ml[ml.station_count >= 3]`.
- `seis.source.spectra` and `seis.source.wood_anderson` no longer look for clipped records: the option `clip_samples` of both and the class `ClippedWarning` are gone. Removing the response hides clipping, so the check found next to nothing in the usual order. Run `seis.source.clipped_traces` on the raw counts and leave out what it marks, before you remove the response.
