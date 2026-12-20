### Fixed

- `seis.source.spectra` and `seis.source.local_magnitudes` leave out a channel of which no record holds the pick, and name it in the `MissingWaveformWarning`. They measured its first record with samples, whatever its time: after a clipped record the coda could give the local magnitude, and a record of another event with a lower sampling rate shortened the windows of the whole instrument (#108).
- Of several records of a channel that hold the pick, `seis.source.spectra` and `seis.source.local_magnitudes` measure the one that holds the most of the window. They measured the first, so a record that ended just after the pick could hide the whole one.
