### Added

- `seis.Spool` has the processing methods of `seis.Patch`, `tr` and `remove_response` among them: each is applied to every patch, several at once.
- `seis.Spool.write()` to a folder writes a file for each patch, a few at a time within the free memory, under names of your own (`name="{station}/{time_min:%Y.%j}.mseed"`). What cannot be read or processed is left out and listed in one `PatchSkippedWarning`.
- `seis.Spool.load()` holds the samples of every patch in memory, and `load()` of a patch or a spool is refused where they take more than the free memory.
