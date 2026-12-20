### Changed

- `seis.spool()` keeps the recorded times of a miniSEED recording whose clock drifts: where its last record ends more than a fifth of a sample off the rate that the file states, the patch has the even step from the start of the first record to the end of the last one. The last labels were off by the drift, as ObsPy's are. `patch.attrs["sample_rate"]` is the rate that the file states.
- Windows of one recording that overlap in a miniSEED file are a patch each, where records that start together used to stay patches of their own. `mseed_record_length` is that of the longest record where it changes within a recording, instead of being left out.
