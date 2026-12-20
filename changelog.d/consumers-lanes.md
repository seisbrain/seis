### Added

- `seis.source.peak_ground_motion` and `seis.source.clipped_traces` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same values for the same records. The records of a file with several channels can come in another order than ObsPy's traces. The times of a SAC file differ where ObsPy rounds its sampling rate (at 1024 Hz, 2.2 ms after 5 s).
- `to_obspy()` of a patch gives integer station numbers along the channels as codes, and one label along no dimension to every trace. A code that is neither text nor an integer is refused by name. It dropped the first two, and wrote `10.0` for the network `10.0`.

### Changed

- `seis.source.clipped_traces` gives a row for each contiguous stretch of a trace with gaps, as `seis.source.peak_ground_motion` does. It gave one row per trace.
- `seis.source.clipped_traces` judges each record at the extremes of all the records of its channel in the stream, so streams with several traces of one channel change too: quiet noise of a few counts beside a loud record is no longer clipped, and the samples of a flat top that a gap divides count on both sides of the gap.

### Fixed

- A pick on the last sample of a record is found where the time of that sample was rounded up to a nanosecond (6 Hz data, for example). `seis.waveform.correlation_differential_times`, `seis.pick.refine` and `seis.pick.polarity` reported such picks as outside every trace.
