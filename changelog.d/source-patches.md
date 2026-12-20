### Added

- `seis.source.spectra`, `horizontal_peaks`, `wood_anderson` and `local_magnitudes` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same values for the same records. `wood_anderson` gives a patch for a patch and a spool for the rest, in metres (`data_units`).

### Changed

- `seis.source.spectra`, `wood_anderson`, `local_magnitudes`, `horizontal_peaks` and `peak_ground_motion` refuse patches that state other units (`data_units`) than the function reads, such as `m/s^2` without `motion="acceleration"`, or the result of `wood_anderson` given to it again. Nothing is converted, and patches and ObsPy traces that state no units are taken as before.
- `seis.source.wood_anderson` leaves out the records that `seis.source.clipped_traces` finds clipped: each is judged at the extremes of all the records of its channel in the stream, not at its own. Quiet noise of a few counts beside a loud record of the channel stays, and a flat top that a gap divides counts on both sides of the gap. A record that saturates at a lower level than another of its channel is no longer found.

### Fixed

- `seis.source.spectra` and `seis.source.local_magnitudes` measure the record with samples where a channel also has one without any. They could choose the empty one and leave the channel out.
