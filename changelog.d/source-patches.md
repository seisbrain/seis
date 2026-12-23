### Added

- `seis.source.spectra`, `horizontal_peaks`, `wood_anderson` and `local_magnitudes` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same values for the same records. `wood_anderson` gives a patch for a patch and a spool for the rest, in metres (`data_units`).

### Changed

- `seis.source.spectra`, `wood_anderson`, `local_magnitudes`, `horizontal_peaks` and `peak_ground_motion` refuse patches that state other units (`data_units`) than the function reads, such as `m/s^2` without `quantity="acceleration"`, or the result of `wood_anderson` given to it again. Nothing is converted, and patches and ObsPy traces that state no units are taken as before.

### Fixed

- `seis.source.spectra` and `seis.source.local_magnitudes` measure the record with samples where a channel also has one without any. They could choose the empty one and leave the channel out.
