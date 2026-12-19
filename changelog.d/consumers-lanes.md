### Added

- `seis.source.peak_ground_motion` and `seis.source.clipped_traces` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same result for the same records.

### Changed

- `seis.source.clipped_traces` gives a row for each contiguous stretch of a trace with gaps, each judged as a record of its own, as `seis.source.peak_ground_motion` does. It gave one row per trace.
