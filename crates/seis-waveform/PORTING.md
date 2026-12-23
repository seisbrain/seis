# Porting notes: ObsPy trace processing to Rust

The originals are methods of ObsPy 1.5.2's traces and streams (`obspy/core/trace.py`, `obspy/core/stream.py`, `obspy/signal/filter.py`, `obspy/signal/invsim.py`; LGPL-3.0) and the SciPy and NumPy functions they call (`scipy.signal.windows.hann`, `np.sum`; BSD-3-Clause). `butterworth::Filter`, the Butterworth filter that programs run inside (Green's functions, ISOLA, the pickers), takes its design and recursion from dasrust. From ObsPy it has the zero-phase pass (forward, then backward, each from rest) and the high-pass for a band that reaches Nyquist.

Patches process with the crate `dasrust`. This crate keeps what programs need: which traces are one, the times that decide it, the Hann window and the sums (`seis-ml`), `butterworth::Filter` (`seis-greens`, `seis-isola`, `seis-ml`), the line taken out of a window (`level`, with dasrust's kernel; `seis-dvv`, `seis-pick`), the cosine taper and the FFT length (`seis-response`, `seis-source`), and the interpolation (`seis-greens`, `wf.correlation_differential_times`, `Patch.interpolate`).

## What is ported

| Original | Rust |
|---|---|
| `scipy.signal.windows.hann` (`sym=False`), `obspy.signal.invsim.cosine_taper` (`halfcosine`, `sactaper`) | `window::hann`, `window::cosine_taper_apply` |
| `Trace.filter` with `bandpass`, `lowpass`, `highpass` (`corners`, `zerophase`) | `butterworth::Filter` |
| `Trace.slice` (`_ltrim`, `_rtrim`, to the nearest sample); `UTCDateTime` nanosecond arithmetic and comparisons | `trim::slice_range`, `time` |
| `Stream._cleanup` (`misalignment_threshold`): whether two traces follow each other, share samples or lie apart; `seis-ml` joins them | `merge::step` |
| `np.sum`/`np.mean` (pairwise summation) | `sum` |

## Deviations

1. **`Filter` input checks.** Corner frequencies that are not finite or at or above the Nyquist frequency (but the upper one of a band, which makes it a high-pass, as in ObsPy), a sampling rate of 0 and more than 1000 corners are errors that name the problem.
2. **Interpolation** (`resample::lanczos_at`, and `lanczos_resample` for a slower rate). The kernel and the sums of ObsPy's `lanczos_interpolation` with `a=20`, which refuses a last sample that rounding puts beyond the end of the trace (31 samples at 100 Hz taken at 80 Hz); seis returns it. `lanczos_at` takes any places, not evenly spaced ones only. Test: `test_waveform_bindings.py::test_lanczos_resample_is_obspys`.

## Tolerances

The windows equal SciPy's and ObsPy's to 1e-12. The comparisons with ObsPy and SciPy in Python went with the bindings they ran through; they are in the history, at commit 00faaa93 (`tests/waveform/test_waveform_reference.py`). What stays of them are values computed with ObsPy and SciPy in the tests of the crate.
