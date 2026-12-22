### Fixed

- `select` on a spool of a directory goes by the patches that the spool holds (#170). It read the directory's index as it was at that moment. After another spool's `update()`, or where several processes opened a new directory at once, it could leave patches out or give some that the spool did not hold, without a warning. Opening a directory of very many files takes longer for it (some seconds for a million), and a selection from it mostly less.
- Detecting the format of a damaged HDF5 file whose group holds a name with a slash in it no longer panics (a fix of dasrust).
