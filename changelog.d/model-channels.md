### Changed

- The deep-learning pickers read one instrument of a station at a time. Where `HH*` has records beside `BH*`, `HN*` or `LH*`, the channels no longer overwrite each other by code, as in SeisBench, where `LH*` beside `HH*` leaves no picks. A warning names these stations and the seconds in which none can be read; the [note on the pickers](https://seisbrain.github.io/seis/about/model_pick.html#several-instruments) gives the order. `seis.pick.seisbench` warns and leaves them to SeisBench.
- `model_pick`, `model_detection` and `model_characteristic` leave out channels sampled at 2 Hz or less, with a warning, and channels of components that the model does not read (`LOG`, `LDO`) before anything else. Such a channel at 1 Hz stopped EQTransformer.
- The warning on overlapping records that disagree names the channels and the seconds left out.

### Fixed

- The deep-learning pickers plan many short records faster: for a station with 4,000 triggers of 60 s, the first samples are read after 0.1 s, not 10 s.
- A few kilobytes of samples at a rate near 0 are no longer resampled to gigabytes ([#128](https://github.com/seisbrain/seis/issues/128)).
