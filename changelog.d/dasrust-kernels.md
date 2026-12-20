### Changed

- The filter inside `seis.greens` and `seis.source.isola`, the sums of travel times, the lines taken out of dv/v windows and AR-AIC records, and the FFT lengths of cross-correlations and instrument responses are dasrust's, where seis had its own. Results move by rounding at most.

### Fixed

- The classic STA/LTA of `seis.pick.characteristic` and `seis.pick.trigger` is right after a strong event. Its running sums, as ObsPy's, kept the rounding of the event to the end of the data. Picks after an event some million times stronger than the noise that follows can change: where an event of a 24-bit record's full scale is followed by noise of a tenth of a count, the ratios were off by up to 2.8, and two small arrivals 15 and 32 minutes after it are now picked 30 and 20 ms earlier. In zeros that follow data, such as a filled gap, the ratio is 0 and no longer the rounding of one sum over that of the other (from -1.6 to 1.8 in six records of noise). Ratios of records with neither are the same to 1e-9. The sums take 2.5 to 3 times as long as before at windows of half a second and more, some 40 ms for a day at 100 Hz; a call at the default windows takes 1.5 times as long, 0.05 s.
- `seis.pick.ar_aic` finds no pick in a straight line of float64 samples, where it could pick the rounding left of it. A line rounded to whole counts or to float32 is not one, and can have picks as before.
