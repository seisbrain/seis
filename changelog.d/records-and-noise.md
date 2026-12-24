### Fixed

- Guide on waveforms: `resample` is exact only where the new interval divides the length of the record. The table for ObsPy's users said that high frequencies keep their amplitude: of a minute cut with `select` from 100 Hz (6001 samples), a sinusoid of 10 Hz comes out of `resample(time=1 / 50)` up to 18 % low. `decimate(time=2)` keeps it within 1 %.
- `output="DEF"` of `remove_response` and `Response.spectrum`: ground motion is in m, m/s or m/s², also where the response is for nm/s. The docstrings said "the response's own units"; the results were right.
