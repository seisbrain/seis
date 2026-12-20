### Added

- `seis.waveform.stretching`, `mwcs`, `wcc` and `dtw` take patches of lags: what `seis.Patch.correlate` returns for one source, or a patch with a `time` of seconds or time differences. Zero lag is where the label is 0, and `zero_lag` is refused beside them. Their tables have a column `patch`, the place of each row's patch in `seis.spool(current)`, at dates too.
