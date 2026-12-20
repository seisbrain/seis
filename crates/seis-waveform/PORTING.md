# Porting notes: ObsPy trace processing to Rust

The originals are the trace and stream methods of ObsPy 1.5.2 (`obspy/core/trace.py`, `obspy/core/stream.py`, `obspy/signal/filter.py`, `obspy/signal/detrend.py`, `obspy/signal/invsim.py`; LGPL-3.0) and the SciPy and NumPy functions they call (`scipy.signal` filter design, `sosfilt`, `detrend` and windows, `scipy.integrate.cumulative_trapezoid`, `numpy.gradient`, `numpy.polyfit`; BSD-3-Clause). There is no compiled oracle: the differential tests run ObsPy itself on a copy of the same data. `butterworth::Filter`, the Butterworth filter that programs run inside (Green's functions, ISOLA), takes its design and recursion from dasrust. From ObsPy it has the zero-phase pass (forward, then backward, each from rest) and the high-pass for a band that reaches Nyquist.

Patches replaced the streams that called these kernels, and process with the crate `dasrust`. Other crates use the filter, the windows, merging and the time arithmetic (`seis-ml`, `seis-isola`, `seis-greens`, `seis-source`, `seis-response`), and `wf.correlation_differential_times` uses `resample::lanczos_resample`. `detrend`, `taper`, `calculus` and `normalize` are kept, and tested through `seis._seis.waveform`, until they are removed.

## What is ported

| Original | Rust |
|---|---|
| `Trace.detrend` `simple` (`obspy.signal.detrend.simple`), `linear`/`constant`/`demean` (`scipy.signal.detrend` with `bp`), `polynomial` (`np.polyfit`/`np.polyval`) | `detrend::detrend` |
| `Trace.taper` (half-lengths, sides, the warning), `scipy.signal.windows` (barthann, bartlett, blackman, blackmanharris, bohman, boxcar, flattop, gaussian, general_gaussian, hamming, hann, kaiser, nuttall, parzen, triang; `sym`), `obspy.signal.invsim.cosine_taper` (`halfcosine`, `sactaper`) | `taper::taper`, `window::Window` |
| `Trace.filter` with `bandpass`, `bandstop`, `lowpass`, `highpass` (`obspy.signal.filter`, `corners`, `zerophase`); `scipy.signal.iirfilter` for Butterworth (`buttap`, `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk`, `bilinear_zpk`, `zpk2sos` with `_cplxreal` and nearest pairing); `sosfilt` | `filter::design`, `filter::sosfilt`, `filter::filter` |
| `Trace.differentiate` (`np.gradient`), `Trace.integrate` (`cumulative_trapezoid`, `initial=0`) | `calculus::differentiate`, `calculus::integrate` |
| `Trace.normalize`, `Stream.normalize(global_max)`, `Trace.max` | `normalize::normalize`, `normalize::trace_max` |
| `Trace.trim` (`_ltrim`, `_rtrim`: `nearest_sample`, `pad`, `fill_value`, float offsets), `Trace.slice`, `Stream.trim`, `Stream.slice`; `UTCDateTime` nanosecond arithmetic and comparisons | `trim::trim_plan`, `trim::slice_range`, `time` |
| `Stream.merge` with `Stream._cleanup` (`misalignment_threshold`), `Trace.__add__` (methods -1, 0, 1; fills `None`, number, `latest`, `interpolate`; `interpolation_samples`; masked arrays), `create_empty_data_chunk` | `merge::merge` |
| `np.sum`/`np.mean` (pairwise summation, so `demean` is bit-identical) | `sum` |

Arrays are processed by one Rust call, in parallel (`for_each`, rayon on seis's pool), with the GIL released. Merge groups traces by id and merges the groups in parallel. Results do not depend on the number of threads (`tests/waveform/test_waveform_bindings.py::test_thread_count_does_not_change_results`). The kernels read their inputs without copying them and write into new arrays, moved into numpy.

## Deviations

1. **`detrend("simple")` of one sample (bug fix).** `obspy/signal/detrend.py` `simple` divides by `ndat - 1` = 0 and returns NaN. The line through one sample is the sample, so seis returns 0.
2. **`integrate` of integer data does not overflow (bug fix).** For int32 data ObsPy's cumulative trapezoid accumulates in the integer type and wraps around; seis integrates in float64.
3. **`filter` input checks.** Non-finite frequencies, a sampling rate of 0, corners at or above the Nyquist frequency and more than 1000 corners raise `ValueError` naming the problem.
4. **`merge` orders its output.** ObsPy restores the input order of merged traces with `id()` of the input traces, and CPython reuses the ids of traces freed while merging, so their place varies from run to run; seis puts traces joined by the merge first, in id order, then the others, as ObsPy's comment intends.
5. **Numerics.** `detrend("polynomial")` projects onto orthonormal discrete polynomials (three-term recurrence) instead of solving numpy's scaled Vandermonde least-squares problem, which loses accuracy as `n**order` grows. `detrend("linear")` uses the closed-form least-squares line per segment instead of LAPACK's `gelsd`. float32 data is processed in float64 and rounded once.
6. **Interpolation to a slower rate** (`resample::lanczos_resample`). The kernel and the sums of ObsPy's `lanczos_interpolation` with `a=20`, which refuses a last sample that rounding puts beyond the end of the trace (31 samples at 100 Hz taken at 80 Hz); seis returns it. Test: `test_waveform_bindings.py::test_lanczos_resample_is_obspys`.

## Tolerances

The filter sections equal SciPy's to 4e-15 and the windows to 1e-13 (`tests/waveform/test_waveform_bindings.py`). The comparison of every method with ObsPy's, and the tests of deviations 1 to 5, are in the history, at commit 00faaa93 (`tests/waveform/test_waveform_reference.py`): the methods went from Python with `seis.Stream`.
