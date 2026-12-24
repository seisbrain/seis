### Changed

### Fixed

- `dvv.stretching`: small changes are right. Those that move the largest lag by less than half a sample (below 4e-4 for lags to 60 s at 20 Hz) came out too large in noise, by a quarter for 5e-5 at 0.5 to 2 Hz and more at higher frequencies, or as 0. Larger changes move by much less than their error.
