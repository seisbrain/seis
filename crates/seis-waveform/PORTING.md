# Porting notes: ObsPy trace processing to Rust

The originals are methods of ObsPy 1.5.2's traces and streams (`obspy/core/trace.py`, `obspy/core/stream.py`, `obspy/signal/filter.py`, `obspy/signal/invsim.py`; LGPL-3.0) and the SciPy and NumPy functions they call (`scipy.signal` filter design, `sosfilt` and windows; BSD-3-Clause). `butterworth::Filter`, the Butterworth filter that programs run inside (Green's functions, ISOLA), takes its design and recursion from dasrust. From ObsPy it has the zero-phase pass (forward, then backward, each from rest) and the high-pass for a band that reaches Nyquist.

Patches process with the crate `dasrust`. This crate keeps what programs need: the merge, its times, the filter, the windows and the sums (`seis-ml`), `butterworth::Filter` (`seis-greens`, `seis-isola`), the line taken out of a window (`level`, with dasrust's kernel; `seis-dvv`, `seis-pick`), the cosine taper and the FFT length (`seis-response`, `seis-source`), and the interpolation (`seis-greens`, `wf.correlation_differential_times`).

## What is ported

| Original | Rust |
|---|---|
| `scipy.signal.windows` (barthann, bartlett, blackman, blackmanharris, bohman, boxcar, flattop, gaussian, general_gaussian, hamming, hann, kaiser, nuttall, parzen, triang; `sym`), `obspy.signal.invsim.cosine_taper` (`halfcosine`, `sactaper`) | `window::Window`, `window::cosine_taper_apply` |
| `Trace.filter` with `bandpass`, `bandstop`, `lowpass`, `highpass` (`obspy.signal.filter`, `corners`, `zerophase`); `scipy.signal.iirfilter` for Butterworth (`buttap`, `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk`, `bilinear_zpk`, `zpk2sos` with `_cplxreal` and nearest pairing); `sosfilt` | `filter::design`, `filter::sosfilt`, `filter::filter` |
| `Trace.slice` (`_ltrim`, `_rtrim`, to the nearest sample); `UTCDateTime` nanosecond arithmetic and comparisons | `trim::slice_range`, `time` |
| `Stream.merge` with `Stream._cleanup` (`misalignment_threshold`), `Trace.__add__` (methods -1, 0, 1; fills `None`, number, `latest`, `interpolate`; `interpolation_samples`; masked arrays), `create_empty_data_chunk` | `merge::merge` |
| `np.sum`/`np.mean` (pairwise summation) | `sum` |

The merge groups traces by id and merges the groups in parallel (rayon, in the caller's pool); its results do not depend on the number of threads.

## Deviations

1. **`filter` input checks.** Non-finite frequencies, a sampling rate of 0, corner frequencies at or above the Nyquist frequency (but the upper one of a band-pass, which makes it a high-pass, as in ObsPy) and more than 1000 corners raise `ValueError` naming the problem.
2. **`merge` orders its output.** ObsPy restores the input order of merged traces with `id()` of the input traces, and CPython reuses the ids of traces freed while merging, so their place varies from run to run; seis puts traces joined by the merge first, in id order, then the others, as ObsPy's comment intends.
3. **Interpolation to a slower rate** (`resample::lanczos_resample`). The kernel and the sums of ObsPy's `lanczos_interpolation` with `a=20`, which refuses a last sample that rounding puts beyond the end of the trace (31 samples at 100 Hz taken at 80 Hz); seis returns it. Test: `test_waveform_bindings.py::test_lanczos_resample_is_obspys`.

## Tolerances

The filter sections equal SciPy's to 4e-15 and the windows to 1e-13. The comparisons with ObsPy and SciPy in Python went with the bindings they ran through; they are in the history, at commit 00faaa93 (`tests/waveform/test_waveform_reference.py`). What stays of them are values computed with ObsPy and SciPy in the tests of the crate.
