### Added

- `seis.waveform.correlation_differential_times`, `cluster`, `trim_to`, `stretching`, `mwcs`, `wcc` and `dtw` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same results for the same records.

### Changed

- `seis.waveform.trim_to` returns a `seis.Spool`, a patch for each window. What was in `stats.window` is in the coordinates `reference_time`, `offset`, `event_id`, `pick_id` and `cluster`, so that `windows.select(event_id=...)` chooses windows. The windows do not keep `pre`, `post` and `shift`, nor an entry for the cut in a processing history. Filter the waveforms before cutting them; `windows.to_obspy()` gives ObsPy traces.
- `seis.waveform.trim_to`, `cluster` and the dv/v functions split a trace with gaps at them, and each part is a trace: it takes its own pick, and counts by itself in warnings. A trace with masked samples was an error in `cluster`, a failed row in the tables of dv/v, and one trace in `trim_to`, whose windows could hold masked samples.
- `seis.waveform.trim_to` counts samples with the rate that is meant, 1/3 or 33.3 Hz, not the float next to it. A window whose start falls midway between two samples starts at the later one at every rate.
- `seis.waveform.correlation_differential_times` refuses a patch in which several channels have the codes of a pick.
