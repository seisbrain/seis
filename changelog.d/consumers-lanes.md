### Added

- `seis.source.peak_ground_motion` and `seis.source.clipped_traces` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same result for the same records.

### Changed

- `seis.source.clipped_traces` gives a row for each contiguous stretch of a trace with gaps, each judged as a record of its own, as `seis.source.peak_ground_motion` does. It gave one row per trace.

### Fixed

- A pick on the last sample of a record is found where the time of that sample was rounded up to a nanosecond (6 Hz data, for example). `seis.waveform.correlation_differential_times`, `seis.pick.refine` and `seis.pick.polarity` reported such picks as outside every trace.
