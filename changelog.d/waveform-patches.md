### Added

- `seis.waveform.correlation_differential_times`, `cluster`, `trim_to`, `stretching`, `mwcs`, `wcc` and `dtw` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same results for the same records. The times of a SAC file differ where ObsPy rounds its sampling rate.

### Changed

- `seis.waveform.trim_to` returns a `seis.Spool`, a patch for each window. What was in `stats.window` is in the coordinates `reference_time`, `offset`, `event_id`, `pick_id` and `cluster`, so that `windows.select(event_id=...)` chooses windows. The windows do not keep `pre`, `post` and `shift`, nor an entry for the cut in a processing history. Filter the waveforms before cutting them; `windows.to_obspy()` gives ObsPy traces, with the labels in `stats.window`, which `cluster` and `trim_to` read.
- `seis.waveform.trim_to`, `cluster` and the dv/v functions split a trace with gaps at them, and each part is a trace: it takes its own pick, and counts by itself in warnings. A trace with masked samples was an error in `cluster`, a failed row in the tables of dv/v, and one trace in `trim_to`, whose windows could hold masked samples.
- `seis.waveform.trim_to` counts samples with the rate that is meant, 1/3 or 33.3 Hz, not the float next to it. A window whose start falls midway between two samples starts at the later one at every rate.
- Windows can start 1 ns from before at sampling rates whose sample spacing is not a whole number of nanoseconds (1024 or 99.98 Hz, for example), and the `lag` of `cluster` differs by as much there.
- `seis.waveform.correlation_differential_times` and `trim_to` at picks refuse a patch in which several channels have the codes of a pick.
- `seis.waveform.cluster`, `trim_to` and the dv/v functions leave out the text records of log channels, so that their rows can have other positions than the traces of the stream.
- Sampling rates that are the same to 1 part in 100,000, as those of one SAC file read by ObsPy and by seis, or those that a digitizer states record by record, are one rate in the dv/v functions and in `seis.waveform.correlation_differential_times`: such traces are neither refused nor resampled.
