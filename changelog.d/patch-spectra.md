### Added

- `seis.Patch` has more of DASCore's processing, under its names: `decimate`, `resample` and `interpolate`; `dft`, `idft`, `stft` and `istft`; `hilbert`, `envelope`, `stalta` and `correlate`. Patches hold complex samples too.
- `seis.Patch.write()` and `seis.Spool.write()` write miniSEED and SAC files, which need neither ObsPy nor DASCore: `patch.write("day.mseed", "MSEED")`.

### Fixed

- `seis.Spool.chunk(time=None)` joins patches of the same station codes only. Records of several stations with one channel code were taken for overlapping pieces of one recording, which lost samples or raised an error. Files of many stations now join in one call.
