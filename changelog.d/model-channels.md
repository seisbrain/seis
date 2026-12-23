### Changed

- `model_pick`, `model_detection` and `model_characteristic` leave out channels sampled at 2 Hz or less, with a warning, and channels of components that the model does not read (`LOG`, `LDO`) before anything else. Such a channel at 1 Hz stopped EQTransformer.
- The warning on overlapping records that disagree names the channels and the seconds left out.

### Fixed

- The deep-learning pickers plan many short records faster: for a station with 4,000 triggers of 60 s, the first samples are read after 0.1 s, not 10 s.
- A few kilobytes of samples at a rate near 0 are no longer resampled to gigabytes ([#128](https://github.com/seisbrain/seis/issues/128)).
