### Fixed

- `seis.source.spectra` and `seis.source.local_magnitudes` leave out a channel of which no record holds the pick, and name it in the `MissingWaveformWarning`. They measured its first record with samples, whatever its time: after a clipped record the coda could give the local magnitude, and a record of another event with a lower sampling rate shortened the windows of the whole instrument (#108).
