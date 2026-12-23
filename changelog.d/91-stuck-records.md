### Fixed

- `seis.source.clipped_traces` finds records of raw counts that are stuck at the full scale of a 24-bit digitizer, with noise on them or constant (#91): their median lies within 5 % of ±8,388,608 counts, and no sample of the channel is beyond that. `wood_anderson` leaves such records out, and `spectra` the instruments with a signal window in one, with a `ClippedWarning`.
