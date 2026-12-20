### Changed

- `seis.examples.make_source()` gives its records as a spool, `data.waveforms`, with a patch of three channels for every event at every station; `data.stream` is gone (`data.waveforms.to_obspy()` gives an ObsPy stream). `seis.examples.make_dvv_pair()` gives a patch and a spool. The samples and times are the same.
- `seis benchmark` times the methods of `seis.Spool` instead of `seis.Stream`'s for waveform processing and response removal. It no longer times trimming with padding, which spools do not have.
