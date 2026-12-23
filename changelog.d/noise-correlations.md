### Added

- Correlations of ambient noise, step by step:
    - `chunk(time=3600, align=True)` cuts windows that start at whole multiples of their distance, alike for every record, and `seis.Spool.concatenate(seed_id=None)` puts the channels of a window into one patch. Channels whose samples lie at other times are named in a `ChannelSkippedWarning`.
    - `seis.waveform.reject_windows` leaves channels out of windows with earthquakes, glitches or too few samples.
    - `seis.Patch.whiten` and `seis.Spool.whiten` flatten the amplitude spectrum in a band.
    - `correlate(..., max_lag=60.0)` computes the lags up to 60 s only.
    - `seis.waveform.stack` averages the correlations pair by pair, over all windows or for each period (`length`, `step`). Labels that do not tell the channels apart, as two of the code `HHZ`, are refused.

### Changed

- Correlations keep the times of their first and last sample as `starttime` and `endtime`, so the tables of `stretching`, `mwcs`, `wcc` and `dtw` have a `starttime` for them, which was NaT.
