### Added

- `seis.pick.trigger`, `filterpicker`, `baer`, `ar_aic`, `refine`, `polarity` and `characteristic` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same picks for the same records.

### Changed

- `seis.pick.characteristic` gives waveforms of the kind it is given: a patch for a patch and a spool for a spool. A trace with gaps gives a trace for each part between them, not one trace with masked samples.
- The times of picks are the sample times of their record. At rates whose sample spacing is not a whole number of nanoseconds (1024 Hz, for example) some are 1 ns later than before.
