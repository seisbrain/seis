### Added

- `seis.pick.model_pick` and `model_detection` pick recordings and archives of any length: they read about 4 million samples at a time and let them go, instead of holding all waveforms and probabilities. The picks are the same; the [note on the pickers](https://seisbrain.github.io/seis/about/model_pick.html#long-recordings) gives the rounding where a model filters or resamples its data.

### Changed

- The deep-learning pickers cut a record that has to be resampled by other than a whole factor (40 or 125 Hz for a model at 100 Hz) to a whole number of samples at the model's rate. Before, as in SeisBench, one sample more or less at its end changed picks hours away ([#114](https://github.com/seisbrain/seis/issues/114)).
- The deep-learning pickers take a sampling rate less than 1e-4 off the model's (99.9991 Hz) as that of a clock that drifts, instead of resampling it, which changed picks more. Its files are one recording, and the times of the picks are put right for the drift.
