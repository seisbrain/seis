### Added

- `Patch.interpolate` and `Spool.interpolate` take `method="lanczos"`, which keeps the amplitudes (to 1 % up to 0.45 of the sampling rate). The default, `"linear"`, takes up to 19 % off at a fifth of the sampling rate and 41 % at three tenths: a corner frequency of 15 Hz, fitted after it at 100 Hz, came out as 11 to 12 Hz.
- `remove_response` and `remove_sensitivity` give a `ResponseWarning` where another response begins before a record ends, with a new epoch of the channel, its station or its network, and name the channel and the time. The one at the start of the record is used to its end, as before: across a change of the sensor, amplitudes came out 4 times too large without a word.

### Changed

- `seis.waveform.correlation_differential_times` compares records of one instrument only (location, band and instrument code; two bands of one sensor, as BH and HH, still pair). At a station with a seismometer and an accelerometer, or with two sensors, picks without a channel code could take one at the first event and the other at the second: about half of the pairs were off by 30 to 45 ms. So were picks that named HNZ for a large event and HHZ for a small one: they are now measured on an instrument that recorded both. Of several, a high-gain seismometer comes first, then the one with the fastest records of the two events; components count that hold both windows without missing samples, also after a record was resampled to the rate of the other. Pairs without a common instrument are counted in the `MissingWaveformWarning`. `location` and `channel` of the table say which records were used, and HypoDD takes the position of that sensor. Matching the picks with many event records is also faster (2,000 events at 6 stations: 1 s, not 82 s).
- `dvv_error` of `seis.waveform.dtw` is at least one sample over the lags of the window, as its shifts are whole samples. It was 0 where no shift left zero, and mostly far below the real error.
- A band that reaches the Nyquist frequency is refused with that frequency, the channel and the ways out, and a filter of an empty patch says that it is empty.

### Fixed

- `remove_response` and `remove_sensitivity` of a record that starts at the instant where the epoch of a station or network ends in one inventory and begins in another took the response of the inventory given first. The one that begins there is used, whatever their order. An epoch of the channel itself was right.
- The documentation sent for a PGA to `differentiate`, whose central differences make it 13 to 25 % low for a local event at 100 Hz. It names `remove_response(inventory, "ACC")` only, and `differentiate` states its loss.
