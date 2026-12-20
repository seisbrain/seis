### Added

- Processing on `seis.Patch`, with DASCore's names and results: `pass_filter`, `notch_filter`, `detrend`, `demean`, `standardize`, `normalize`, `taper`, `differentiate` and `integrate`. `patch.tr` has ObsPy's names for those that work as ObsPy's do, such as `patch.tr.filter("bandpass", freqmin=1.0, freqmax=10.0)`. `patch.remove_response(inventory)` removes the response of every channel, as ObsPy's `Stream.remove_response` does.
