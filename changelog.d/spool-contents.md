### Added

- `seis.Spool.get_channels()` lists the channels of a spool (codes, sampling rate, first and last sample, how many records and samples) and `seis.Spool.get_gaps()` the gaps and overlaps between the records of each, as tables and without reading samples. What `chunk(time=None)` joins is no gap.
