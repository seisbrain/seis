### Added

- `wf.stack` says in one warning in how many periods all windows of a pair were left out, as `wf.reject_windows` leaves out those of a stormy day, and names the first. Their stacks are NaN with `n_windows` 0, as before.

### Changed

- Text labels of a patch are a numpy array of `str`, as in DASCore, so `patch.get_array("station")[0] == "ANMO"` is true. They were a pyarrow array, whose labels equal no text. Write `.tolist()` for `.to_pylist()`, and leave out `.as_py()`.
- `seis.spool()` of a folder, and every function given its path, sees files that are new, changed or gone since the folder was opened first. They were seen only after `update()`. The look at 10,000 files takes 0.1 s.
- `wf.local_slopes` gives NaN in both results where the best slope is the first or the last one tried, as the end of a range is no measurement. An arrival steeper than the range had the slope of its end, with a semblance above 0.9 at some samples. Slopes within the range keep every digit.
- `remove_response` and `remove_sensitivity` refuse a patch whose `data_units` are m, m/s or m/s²: a second removal gave samples some 1e9 times too small. A negative `water_level` is refused too: -60 gave samples 1000 times too small.
- `resample` refuses an interval that leaves no sample of the record, as `resample(time=50)` for 50 Hz does, and says how a rate is written. It gave a patch without samples or "division by zero".

### Fixed

- Guide on waveforms: `resample` is exact only where the new interval divides the length of the record. The table for ObsPy's users said that high frequencies keep their amplitude: of a minute cut with `select` from 100 Hz (6001 samples), a sinusoid of 10 Hz comes out of `resample(time=1 / 50)` up to 18 % low. `decimate(time=2)` keeps it within 1 %.
- `output="DEF"` of `remove_response` and `Response.spectrum`: ground motion is in m, m/s or m/s², also where the response is for nm/s. The docstrings said "the response's own units"; the results were right.
- Guide on waveforms: `chunk` also leaves out a last window that isn't full, unless `keep_partial=True`.
- Guide on waveforms: `whiten` needs four frequencies for a band; with two it keeps what is above the second.
- `wf.reject_windows`: its page and the guide say that steady noise some 2.1 to 2.5 times as loud as usual is left out too, and what to do for storms and work hours.
- Docs of ambient noise: records of one network start microseconds apart only where the digitizers are alike, and `wf.stack` makes periods of 30 days, not of a month.
