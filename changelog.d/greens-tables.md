### Added

- `seis.greens.seismograms` and `seis.greens.basis_seismograms` take events as every program does: event tables (`seis.core.EventTables` or a mapping of DataFrames) and pydantic catalogs, as well as ObsPy's. A list may mix them with `seis.greens.source()`.

### Changed

- The `time` of a `seis.greens.Source` is a `datetime64[ns]` (UTC); it was an ObsPy `UTCDateTime`. `greens.source(time=...)` takes a time as every other function does: text, `datetime64`, `datetime`, seconds since 1970 or a `UTCDateTime`. The `origin_time` of `seis.greens.basis_seismograms` is that time as text, in nanoseconds and without a `Z`. `seis.greens` needs no ObsPy any more, and `seis.test` loads without it.
- `seis.greens.basis_seismograms` takes one event as its `location`; a catalog of several is refused with a `ValueError`.

### Removed

- `seis.test.epicentral_distance`: use `seis.core.geo.gps2dist_azimuth`.
