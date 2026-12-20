### Fixed

- `seis.waveform.correlation_differential_times`: where two records have different sampling rates, the mean of the faster one is taken out before it is resampled. Its offset leaked into the result, by 1e-5 of it and by up to 14 % of it in the last samples of the record.
