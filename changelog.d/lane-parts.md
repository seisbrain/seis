### Changed

- `seis.pick.trigger`, `filterpicker`, `baer`, `refine`, `polarity` and `seis.source.peak_ground_motion` work through waveforms in parts of at most 32 million samples, or of 8 channels with at most 128 million (a longer channel is a part), instead of copying all of them at once. The results are the same. Triggers on 16 files of 5 million samples need 1.4 GB instead of 2.0 GB. An error about one trace names it by its codes.
