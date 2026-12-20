### Added

- `seis.Patch` has more of DASCore's processing, under its names: `decimate`, `resample` and `interpolate`; `dft`, `idft`, `stft` and `istft`; `hilbert`, `envelope`, `stalta` and `correlate`. Patches hold complex samples too.
- `seis.Patch.write()` and `seis.Spool.write()` write miniSEED and SAC files, which need neither ObsPy nor DASCore: `patch.write("day.mseed", "MSEED")`.

### Fixed

- `seis.Spool.chunk(time=None)` joins each channel, told by its station codes, with its own next piece of the same sampling rate. Records of several stations with one channel code were taken for overlapping pieces of one recording, which lost samples or raised an error, and patches whose rates differ by less than 5 % were joined on one grid, which moved samples by seconds. Files of many stations now join in one call, also where they hold different ones.
