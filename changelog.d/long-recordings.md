### Added

- `seis.pick.model_pick` and `model_detection` pick recordings and archives of any length: they read about 4 million samples at a time and let them go, instead of holding all waveforms and probabilities. The picks are the same; the [note on the pickers](https://seisbrain.github.io/seis/about/model_pick.html#long-recordings) gives the rounding where a model filters or resamples its data.

### Changed

- The deep-learning pickers take the sampling rate of a clock that drifts (99.99998 Hz) as the whole one, instead of resampling it, and give the times of that clock.
