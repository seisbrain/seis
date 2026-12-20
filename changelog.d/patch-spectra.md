### Added

- `seis.Patch` has more of DASCore's processing, with its names and results: `decimate`, `resample` and `interpolate`; `dft`, `idft`, `stft` and `istft`; `hilbert`, `envelope`, `stalta` and `correlate`. Patches hold complex samples too.
- `seis.Patch.write()` and `seis.Spool.write()` write miniSEED and SAC files, which need neither ObsPy nor DASCore: `patch.write("day.mseed", "MSEED")`.
