### Changed

- The guide to dv/v says what shows a record of noise, which mostly has `status` 0 too, and when to measure one side of zero lag alone.
- The guide to dv/v says that `dvv.dtw` gives too small a value for a change beyond `max_dvv`.
- `dvv.dtw`: `b` is 10 by default; it was 1. In noise, dv/v came out too high: by 0.0013 for noise of a fifth of the record's strength, and by 0.025 for half of it. `settings={"b": 1}` gives the former values. It takes 3 to 5 times as long with 10.
- `dvv.dtw`: a `max_dvv` above `1 / b` is refused. Such a call gave far too small a value for changes above `1 / b`, with status 0. A `max_dvv` above 0.1 needs a smaller `b` than the default, such as 5 for 0.2.
- The reference of `dvv.stretching` says that it does not filter, and what `freqmin` and `freqmax` are for.
- dv/v: a current waveform of other stations than the reference is an error in all four functions, where it was measured. For correlations by `seed_id` that is the pair with its source, A with B not being B with A. Stations that either side doesn't name are not checked.

### Fixed

- `dvv.stretching`: small changes are right. Those that move the largest lag by less than half a sample (below 4e-4 for lags to 60 s at 20 Hz) came out too large in noise, by a quarter for 5e-5 at 0.5 to 2 Hz and more at higher frequencies, or as 0. Larger changes move by much less than their error.
- `dvv_error` of `dvv.stretching` is about the scatter of the values, as it should be. It took the coda to be equally strong at all lags, and was a quarter too small for a coda that decays over lags of 10 to 60 s, and nearly half too small for 5 to 75 s. `dvv` and `cc` don't depend on it; a mean weighted by the errors does.
- dv/v of waveforms with `zero_lag`: the default `side` takes the lags after the origin, as documented. Of a record that began long before it, `dvv.mwcs`, `wcc` and `dtw` took the noise before the origin for a second side, and dv/v came out a quarter to a half too small; one that began a little before it was refused.
