### Changed

- `seis.spool()` keeps the recorded times of a miniSEED recording whose clock drifts: where its last record ends more than a fifth of a sample off the rate that the file states, the patch has the even step from the start of the first record to the end of the last one. The last labels were off by the drift, as ObsPy's are. After a jump of the clock, labels in between can be off by part of a sample. `patch.attrs["sample_rate"]` is the rate that the file states: channels, gaps, `chunk`, filters, windows and pickers go by it, and by the recorded times only for times. `decimate`, `resample` and `interpolate` state the rate of their result.
- `Spool.chunk(time=None)` moves no sample by more than one interval. Files of one channel whose steps differ slightly, as a drifting clock gives them, join where one step holds them to that, and patches without codes no longer join where their steps differ by up to 5 %.
- Windows of one recording that overlap in a miniSEED file are a patch each, where records that start together used to stay patches of their own. `mseed_record_length` is that of the longest record where it changes within a recording, instead of being left out.
- A miniSEED file with records at 0 Hz, as a digitizer's log beside its waveforms, is read without them. The whole file was refused.
- `write()` writes a sample within a hundredth of a sampling interval of its time, or a microsecond where that is more. So a recording whose clock drifted can be written again: read back, its times are within a fifth of a sample (miniSEED 2) or closer (miniSEED 3). SAC 6 holds steps such as 1/30 s up to some 80,000 samples, and version 7 any number.
- `seis.Spool.write()` to one miniSEED file refuses records that touch to less than half a sample but more than a hundredth, as they would be read back as one recording, the later one off its times. It took them before; `round_times=True` still does.
- `stretching`, `mwcs`, `wcc` and `dtw` correct dv/v for a clock that drifted, where the times of the samples show it: a recorder 100 parts in a million slow gave a dv/v of 1e-4.
- `pick.seisbench` gives SeisBench the recorded samples at the rate that the file states and puts its picks and probabilities back on the recorded times. Clocks that drift by up to 1e-4 are no longer resampled, as in `pick.model_pick`.

### Fixed

- `correlation_differential_times`: pairs of records at two sampling rates, of which the faster one states a measured rate (20.00003 Hz among records at 20 Hz), were off by the part of a sample that the rates differ by for each sample since the record began: 0.1 s in a day.
- `cluster` takes records whose rates differ by a few parts in a million, or refuses them, in any order.
