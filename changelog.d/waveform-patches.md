### Added

- `seis.waveform.correlation_differential_times`, `cluster`, `trim_to`, `stretching`, `mwcs`, `wcc` and `dtw` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same results for the same records.

### Changed

- `seis.waveform.trim_to` returns a `seis.Spool`, a patch for each window. What was in `stats.window` is in the coordinates `reference_time`, `offset`, `event_id`, `pick_id` and `cluster`, so that `windows.select(event_id=...)` chooses windows. The windows keep no `pre`, `post`, `shift` or processing history. Filter the waveforms before cutting them; `windows.to_obspy()` gives ObsPy traces.
- `seis.waveform.cluster` and the dv/v functions split a trace with gaps at them. A trace with masked samples was an error in `cluster` and a failed row in the tables of dv/v.
- `seis.waveform.correlation_differential_times` refuses a patch in which several channels have the codes of a pick.
