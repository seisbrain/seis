### Added

- `seis.source.isola.moment_tensors` takes a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, and a mapping of event ids to any of these, with the same results for the same records.

### Changed

- `seis.greens.seismograms` gives a `seis.Spool` with a patch per station, its channels the three components, in place of a stream. The samples and start times are the same. `spool.to_obspy()` gives an ObsPy stream.
- `seis.greens.Store.traces` gives a `seis.Patch` with a channel per basis component (`patch.select(channel="ZSS")`), in place of a stream.
- `seis.source.isola.moment_tensors` splits a trace with gaps (masked samples) at them, and leaves the station out where no part covers the window. It used the values under the mask.
