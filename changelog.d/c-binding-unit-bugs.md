### Fixed

- `waveform.cluster` lags have xcorr's sign: `lag` of `wf.cluster` and `wf.cluster_arrays` is the delay of the second trace behind the first, positive when it arrives later, as in `wf.correlation_differential_times` (it had the opposite sign).
- GrowClust mean residuals are observed minus predicted: `mean_res_p` and `mean_res_s` in the `summary` of `grow.relocate_arrays` are the mean observed less predicted `dt` (they had the opposite sign).
