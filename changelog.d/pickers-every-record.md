### Changed

- Where a station has several instruments, the deep-learning pickers pick each by itself and keep the picks of one at each time. The others are now picked in every gap of the first, however short, where one of its components is missing, and where its records disagree ([#146](https://github.com/seisbrain/seis/issues/146)). In 30 minutes in which `HH*` lacks 20 s of every two minutes beside a complete `BH*`, PhaseNet finds 71 picks instead of 60, and 73 without the gaps. The warning names the instruments, and no longer the seconds in which nothing is picked, as another is picked there.

### Fixed

- The deep-learning pickers join overlapping records sampled above some 20 kHz. Rounded times made them look misaligned, and both were left out as records that disagree ([#191](https://github.com/seisbrain/seis/issues/191)).
- The clock of one instrument of a station no longer puts records of another that share samples at odds, which left all of them out ([#146](https://github.com/seisbrain/seis/issues/146)).
- `model_pick` and its siblings no longer fail on recordings of one drifting rate near a whole number other than the model's (39.9999999 Hz).
- The note on the pickers says where picks of a recording read in pieces can differ: beside a gap in one component of a recording that is resampled by Fourier transform ([#155](https://github.com/seisbrain/seis/issues/155)).
