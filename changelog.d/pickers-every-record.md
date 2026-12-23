### Fixed

- The deep-learning pickers join overlapping records sampled above some 20 kHz. Rounded times made them look misaligned, and both were left out as records that disagree ([#191](https://github.com/seisbrain/seis/issues/191)).
- The clock of one instrument of a station no longer puts records of another that share samples at odds, which left all of them out ([#146](https://github.com/seisbrain/seis/issues/146)).
- `model_pick` and its siblings no longer fail on recordings of one drifting rate near a whole number other than the model's (39.9999992 Hz).
- The note on the pickers says where picks of a recording read in pieces can differ: beside a gap in one component of a recording that is resampled by Fourier transform ([#155](https://github.com/seisbrain/seis/issues/155)).
