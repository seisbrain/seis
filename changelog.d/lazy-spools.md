### Added

- `seis.spool("archive")` opens a directory: every file under it that seis reads, from an index that it keeps in the directory, so that a later call reads the first file of each set of channels and no other before its samples are used. Selecting, joining and processing go by the index, `spool.update()` takes in new, changed and removed files, and a `FileSkippedWarning` lists the files that hold no waveforms.
- The processing steps of a `seis.Spool` wait: each checks its arguments and returns at once, and the samples of a patch are read and computed when they are used, so a spool can hold more files than the memory does. `spool.backend` says so (`"lazy"`), and `spool.set_backend("numpy")` computes each step at its call, as a `seis.Patch` does unless it comes from a spool or is set to `"lazy"`.
- `seis.Spool.chunk` cuts patches to a length (`chunk(time=3600, overlap=60, keep_partial=True)`), and `conflict=` says what becomes of attrs in which the parts differ: `"raise"`, `"drop"` or `"keep_first"`.
- `select` of a patch takes an array of labels, a mask or, with `samples=True`, an array of positions. Text in an array is taken as it stands, also in a spool's `select`; text in a list can be a pattern.

### Changed

- A processing step of a `seis.Spool` computes when its samples are used, not at its call: an array changed after the call gives the changed samples, and a file that was removed or replaced after it is refused. `spool.load()` computes at once what waits, and `spool.set_backend("numpy")` every step at its call.
- `seis.Spool.write()` to a path without an extension that is not there makes a folder with a file for each patch, as it did with `name=`. It made one file of that name ([#141](https://github.com/seisbrain/seis/issues/141)). One file of every patch needs an extension, as in `"days.mseed"`, or a file that is there.
