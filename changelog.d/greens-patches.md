### Added

- `seis.source.isola.moment_tensors` takes a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, and a mapping of event ids to any of these, with the same results for the same records. The records of a file with several channels can come in another order than ObsPy's traces; with several sampling rates that can change which stations are used.

### Changed

- `seis.greens.seismograms` gives a `seis.Spool` with a patch per station, its channels the three components, in place of a stream. The samples and start times are the same. `spool.to_obspy()` gives an ObsPy stream.
- `seis.greens.Store.traces` gives a `seis.Patch` with a channel per basis component (`patch.select(channel="ZSS")`), in place of a stream.
- `seis.source.isola.moment_tensors` splits a trace with gaps (masked samples) at them, and leaves the station out where no part covers the window. It used the values under the mask.
- `seis.source.isola.moment_tensors` refuses patches that state other units (`data_units`) than those of `motion`, and patches of which a channel it takes has the codes of another channel.
