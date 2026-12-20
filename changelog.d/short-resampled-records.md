### Fixed

- `seis.waveform.correlation_differential_times`: a record of 27 samples or fewer at a faster rate than its partner's no longer stops the whole table; its pairs are counted as windows outside their trace.
