### Added

- The tables of `seis.source.clipped_traces` and `peak_ground_motion` have a column `patch`, and `seis.waveform.cluster` a coordinate `patch`: the place of each row's patch or trace in the waveforms given.
- `patch.tr.sampling_rate`: samples per second (Hz) of a patch.
- `seis citations` finds what processing with `seis.spool`, `seis.Patch` and `seis.Spool` should cite.
