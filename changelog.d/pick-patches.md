### Added

- `seis.pick.trigger`, `filterpicker`, `baer`, `ar_aic`, `refine`, `polarity` and `characteristic` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same picks for the same records. Picks of one time can come in another order from a file than from ObsPy's traces, and the times of a SAC file differ where ObsPy rounds its sampling rate.
- `seis.warnings.ChannelSkippedWarning`: `trigger`, `filterpicker` and `baer` left out channels without a channel code, which have no component to choose them by. Streams with such traces gave no picks and no word; `phases={"": "P"}` picks them.

### Changed

- `seis.pick.characteristic` gives waveforms of the kind it is given: a patch for a patch and a spool for a spool. A trace with gaps gives a trace for each part between them, not one trace with masked samples, so a single `Trace` that gaps divide gives a `Stream` (an empty one if every sample is masked).
- The times of picks are the sample times of their record. At rates whose sample spacing is not a whole number of nanoseconds (1024 or 33.3 Hz, for example) some differ by 1 ns from before.
- A trace that cannot be used (complex samples, a rate of 0 Hz) is named in the error. `trigger`, `filterpicker` and `baer` read only the traces of the components they pick.

### Fixed

- `seis.pick.ar_aic` picks stations with gaps at rates such as 93 and 99.98 Hz. It left them out for "different sampling rates", since ObsPy's `split()` changes the last digit of the rate of some parts.
- `seis.pick.ar_aic` leaves out a station whose components share no time with a `StationSkippedWarning`. It stopped with ObsPy's "startime is larger than endtime".
