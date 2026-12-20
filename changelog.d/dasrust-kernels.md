### Changed

- The filter inside `seis.greens` and `seis.source.isola`, the sums of travel times, the lines taken out of dv/v windows and AR-AIC records, and the FFT lengths of cross-correlations and instrument responses are dasrust's, where seis had its own. Results move by rounding at most.

### Fixed

- The classic STA/LTA of `seis.pick.characteristic` and `seis.pick.trigger` is right after a strong event. Its running sums, as ObsPy's, kept the rounding of the event to the end of the data. Picks after an event some million times stronger than the noise that follows can change: where an event of a 24-bit record's full scale is followed by noise of a tenth of a count, the ratios were off by up to 2.8, and two small arrivals 15 and 32 minutes after it are now picked 30 and 20 ms earlier. In zeros that follow data, such as a filled gap, the ratio is 0 and no longer the rounding of one sum over that of the other (from -1.6 to 1.8 in six records of noise). Ratios of records with neither are the same to 1e-9. The function takes 1.5 times as long as before: 0.05 s for a day at 100 Hz.
- `seis.pick.ar_aic` finds no pick in a record that is a straight line, such as an interpolated gap, where it could pick the rounding left of it.
