# Porting notes: ObsPy trace processing to Rust

The originals are the trace and stream methods of ObsPy 1.5.2 (`obspy/core/trace.py`, `obspy/core/stream.py`, `obspy/signal/filter.py`, `obspy/signal/detrend.py`, `obspy/signal/invsim.py`; LGPL-3.0) and the SciPy and NumPy functions they call (`scipy.signal` filter design, `sosfilt`, `detrend` and windows, `scipy.integrate.cumulative_trapezoid`, `numpy.gradient`, `numpy.polyfit`; BSD-3-Clause). There is no compiled oracle: the differential tests run ObsPy itself on a copy of the same data.

`seis.Trace` and `seis.Stream` subclass ObsPy's classes. The methods below are overridden; every other method is ObsPy's.

## What is ported

| Original | Rust | Python |
|---|---|---|
| `Trace.detrend` `simple` (`obspy.signal.detrend.simple`), `linear`/`constant`/`demean` (`scipy.signal.detrend` with `bp`), `polynomial` (`np.polyfit`/`np.polyval`) | `detrend::detrend` | `Trace.detrend`, `Stream.detrend` |
| `Trace.taper` (half-lengths, sides, the warning), `scipy.signal.windows` (barthann, bartlett, blackman, blackmanharris, bohman, boxcar, flattop, gaussian, general_gaussian, hamming, hann, kaiser, nuttall, parzen, triang; `sym`), `obspy.signal.invsim.cosine_taper` (`halfcosine`, `sactaper`) | `taper::taper`, `window::Window` | `Trace.taper`, `Stream.taper` |
| `Trace.filter` with `bandpass`, `bandstop`, `lowpass`, `highpass` (`obspy.signal.filter`, `corners`, `zerophase`); `scipy.signal.iirfilter` for Butterworth (`buttap`, `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk`, `bilinear_zpk`, `zpk2sos` with `_cplxreal` and nearest pairing); `sosfilt` | `filter::design`, `filter::sosfilt`, `filter::filter` | `Trace.filter`, `Stream.filter` |
| `Trace.differentiate` (`np.gradient`), `Trace.integrate` (`cumulative_trapezoid`, `initial=0`) | `calculus::differentiate`, `calculus::integrate` | `Trace.differentiate`, `Trace.integrate`, Stream versions |
| `Trace.normalize`, `Stream.normalize(global_max)`, `Trace.max` | `normalize::normalize`, `normalize::trace_max` | `Trace.normalize`, `Stream.normalize` |
| `Trace.trim` (`_ltrim`, `_rtrim`: `nearest_sample`, `pad`, `fill_value`, float offsets), `Trace.slice`, `Stream.trim`, `Stream.slice`; `UTCDateTime` nanosecond arithmetic and comparisons | `trim::trim_plan`, `trim::slice_range`, `time` | `Trace.trim`, `Trace.slice`, `Stream.trim`, `Stream.slice` |
| `Stream.merge` with `Stream._cleanup` (`misalignment_threshold`), `Trace.__add__` (methods -1, 0, 1; fills `None`, number, `latest`, `interpolate`; `interpolation_samples`; masked arrays), `create_empty_data_chunk` | `merge::merge` | `Stream.merge` |
| `np.sum`/`np.mean` (pairwise summation, so `demean` is bit-identical) | `sum` | |

A stream's traces are processed by one Rust call, in parallel (`for_each`, rayon on seis's pool), with the GIL released. Merge groups traces by id and merges the groups in parallel. Results do not depend on the number of threads (`tests/waveform/test_waveform_bindings.py::test_thread_count_does_not_change_results`).

## Not yet in Rust

`remove_response` and `remove_sensitivity` are in Rust too; see `crates/seis-response/PORTING.md`. These methods are ObsPy's, unchanged (inherited): `simulate`, `resample`, `decimate`, `interpolate`, `max`, `std`, `split`, `rotate`, `trigger`, `spectrogram`, `attach_response`, `times`, `plot`, `write`, `__add__` (`+` of traces), and the rest of the long tail. `seis.read` is `obspy.read`.

Options of the overridden methods that run ObsPy's code (on a copy, unless `inplace=True`):

- `detrend("spline")`, `detrend` with non-integer `order` or breakpoints, `detrend("polynomial", plot=True)`;
- `filter` types `lowpass_cheby_2`, `lowpass_fir`, `remez_fir`, `highpass` etc. with `ftype` other than `butter` (or Chebyshev `rp`/`rs`), and non-numeric frequencies or corners;
- `taper` with `chebwin`, `dpss` or other windows not listed above, or with missing or non-numeric window parameters;
- `integrate("spline")`; `differentiate` with another method (ObsPy raises);
- `detrend`, `differentiate` and `integrate` on masked arrays (ObsPy raises for masked samples in `detrend`; its masked results of `differentiate` and `integrate` come from its code);
- data of other dtypes than float64, float32, int64, int32 and int16 in native byte order (for example uint8, bool, float16, big-endian, complex);
- `merge` with fills other than `None`, a number, `latest` and `interpolate`, a non-integer method, other dtypes, or `method=-1` on traces whose sampling rates or dtypes differ (ObsPy's clean-up does not check them);
- `normalize` of masked arrays where numpy's masked division would mask samples (an infinite sample, or `|sample| * tiny >= |norm|`);
- `trim` and `slice` with a `UTCDateTime` bound whose `precision` is not the default 6 (ObsPy rounds time differences to it);
- `trim` padding of object, string or other non-numeric data, and of non-native byte order (numpy assembles those, as in ObsPy).

## Deviations

`legacy_obspy=True` (every overridden method) runs ObsPy's own code, reproducing ObsPy exactly, including deviations 2 to 4.

1. **No in-place processing unless asked (design).** ObsPy's processing methods modify the trace and return it. The seis methods return a new `Trace` or `Stream` whose data is a new array allocated by Rust and moved into numpy, and leave the input (data, stats and `stats.processing`) unchanged. `inplace=True` modifies the input and returns it; float64 data is then processed in its own memory without a copy (other dtypes get a new array, as ObsPy converts them). Calls from ObsPy's own code (inherited methods such as `resample`, `decimate`, `Stream.cutout`, `obspy.signal` helpers and clients, which call `trim`, `filter` and the others for their effect) get `inplace=True`, so ObsPy keeps working on seis objects. Empty traces: ObsPy's `detrend`, `taper`, `differentiate` and `integrate` return `None` for them; seis returns the (empty) trace. `trim` with `inplace=False` copies the data; `slice` returns views, as in ObsPy. Tests: `tests/waveform/test_waveform_api.py::test_input_unchanged_by_default`, `test_inplace_float64_is_zero_copy`, `test_obspy_internals_still_work_in_place`, `test_empty_traces`.

2. **`detrend("simple")` of one sample (bug fix).** `obspy/signal/detrend.py` `simple` divides by `ndat - 1` = 0 and returns NaN. The line through one sample is the sample, so seis returns 0. Test: `tests/waveform/test_waveform_reference.py::test_detrend_simple_single_sample`.

3. **`integrate` of integer data does not overflow (bug fix).** For int32 data ObsPy's cumulative trapezoid accumulates in the integer type and wraps around; seis integrates in float64. Test: `test_waveform_reference.py::test_integrate_integers_do_not_overflow`.

4. **`filter` input checks.** `obspy/signal/filter.py`: non-finite frequencies give SciPy's "attempt to get argmin of an empty sequence" and a sampling rate of 0 a `ZeroDivisionError`; seis raises `ValueError` naming the problem. Low-pass and band-stop corners at or above Nyquist raise `ValueError` as in ObsPy (SciPy's message), without ObsPy's preceding warning that it will use Nyquist. More than 1000 corners raise `ValueError`. An empty trace is returned unchanged (SciPy's `sosfilt` fails inside ObsPy). Tests: `test_waveform_api.py::test_filter_errors`, `test_waveform_reference.py::test_filter_invalid_corners_raise_like_obspy`, `test_filter_empty_trace`.

5. **`merge` checks its parameters and orders its output.** A method other than -1, 0 and 1, or `interpolation_samples` below -1, raises `ValueError` before merging; ObsPy only fails (or silently does something else) when an overlap needs the method. ObsPy restores the input order of merged traces with `id()` of the input traces, and CPython reuses the ids of traces freed while merging, so the place of merged traces in ObsPy's output varies from run to run; seis puts traces joined by the merge first, in id order, then the others, as ObsPy's comment intends. Tests: `test_waveform_api.py::test_merge_errors`, `test_waveform_reference.py::test_merge_order`, `merged` in the same file (comparisons with ObsPy sort by id and start).

6. **Batches are atomic.** A stream method validates every trace before changing any (filter designs, taper lengths, detrend breakpoints, differentiate lengths), so an error (named with the trace index) leaves an `inplace=True` stream unchanged; ObsPy stops part way. Tests: `test_waveform_api.py::test_stream_error_names_the_trace`, `test_failing_batch_changes_nothing_in_place`.

7. **Numerics.** `detrend("polynomial")` projects onto orthonormal discrete polynomials (three-term recurrence) instead of solving numpy's scaled Vandermonde least-squares problem, which loses accuracy as `n**order` grows; the results agree within the tolerances below and seis's are closer to exact. `detrend("linear")` uses the closed-form least-squares line per segment instead of LAPACK's `gelsd`. float32 data is processed in float64 and rounded once (ObsPy computes some steps in float32). Int64 values beyond 2^53 are rounded to float64, as numpy does.

## Tolerances

From `tests/waveform/test_waveform_reference.py`, relative to the largest absolute reference sample (and, for detrending, also to the largest input sample):

| Method | Tolerance | Why |
|---|---|---|
| `detrend` simple/constant/demean, `differentiate`, `integrate`, `normalize`, `trim`, `slice`, `merge` | exact | same operations in the same order (pairwise sums as numpy) |
| `taper` with hann, hamming, boxcar, triang, bartlett and cosine windows | 1e-15 | numpy's SIMD `cos` can differ from the C library's by one ulp |
| `filter` (Butterworth) | 1e-11 | numpy's SIMD `tan` (pre-warping) can differ from the C library's by one ulp; sections then agree to 4e-15 (`test_butterworth_sections_match_scipy`) and the recursive filter carries this to at most 1.5e-13 measured for orders up to 10 |
| `detrend` linear | 1e-12 | closed form versus `gelsd`; measured 2e-16 |
| `detrend` polynomial (order up to 5) | 1e-9 | conditioning of `np.polyfit` (deviation 7); measured up to 1e-11 |
| `taper` with exp/sin/pow/Bessel windows | 1e-13 | libm versus numpy, power series versus Cephes `i0` |
| float32 data | 8 float32 ulps of the largest input | ObsPy computes parts in float32 |

## Speed

Measured with `crates/seis-waveform/benches/bench_vs_obspy.py` (ObsPy 1.5.2, numpy 2.5.5, 16 CPUs; best of 5, wall clock, seconds). Four columns compare like with like:

- **ObsPy in place**: ObsPy's method on a fresh copy of the stream, the copy not timed. This is how ObsPy works.
- **ObsPy copy+op**: `st.copy().method(...)`, the copy timed too. This gives what seis's default gives: a new stream, the input unchanged.
- **seis default** (`inplace=False`): compare with ObsPy copy+op.
- **seis in place** (`inplace=True`, on a fresh copy not timed): compare with ObsPy in place.

The seis columns are given on one thread and on all threads (`RAYON_NUM_THREADS`).

| shape | method | ObsPy in place | ObsPy copy+op | seis default, 1 thread | seis default, all threads | seis in place, 1 thread | seis in place, all threads |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 x 1e6 | detrend linear | 0.0430 | 0.0447 | 0.0021 | 0.0021 | 0.0018 | 0.0018 |
| 1 x 1e6 | detrend demean | 0.0014 | 0.0019 | 0.0009 | 0.0009 | 0.0006 | 0.0006 |
| 1 x 1e6 | taper 5% hann | 0.0041 | 0.0046 | 0.0012 | 0.0012 | 0.0009 | 0.0009 |
| 1 x 1e6 | filter bandpass zerophase | 0.0131 | 0.0138 | 0.0108 | 0.0108 | 0.0105 | 0.0105 |
| 1 x 1e6 | differentiate | 0.0021 | 0.0030 | 0.0009 | 0.0009 | 0.0006 | 0.0006 |
| 1 x 1e6 | integrate | 0.0043 | 0.0050 | 0.0013 | 0.0013 | 0.0010 | 0.0010 |
| 1 x 1e6 | normalize | 0.0009 | 0.0011 | 0.0008 | 0.0005 | 0.0010 | 0.0003 |
| 1 x 1e6 | trim with padding | 0.0007 | 0.0011 | 0.0004 | 0.0005 | 0.0007 | 0.0008 |
| 1 x 1e6 | merge (gaps, overlaps) | 0.0017 | 0.0023 | 0.0005 | 0.0005 | 0.0008 | 0.0008 |
| 500 x 1e5 | detrend linear | 1.1013 | 1.2922 | 0.2306 | 0.0693 | 0.1045 | 0.0292 |
| 500 x 1e5 | detrend demean | 0.2344 | 0.4247 | 0.1736 | 0.0688 | 0.0466 | 0.0325 |
| 500 x 1e5 | taper 5% hann | 0.2285 | 0.3914 | 0.1979 | 0.0482 | 0.0442 | 0.0070 |
| 500 x 1e5 | filter bandpass zerophase | 1.1209 | 1.3045 | 0.6714 | 0.0933 | 0.5405 | 0.0654 |
| 500 x 1e5 | differentiate | 0.1839 | 0.3363 | 0.1731 | 0.0702 | 0.0364 | 0.0311 |
| 500 x 1e5 | integrate | 0.3122 | 0.4644 | 0.1968 | 0.0671 | 0.0561 | 0.0314 |
| 500 x 1e5 | normalize | 0.0732 | 0.2245 | 0.1694 | 0.0548 | 0.0587 | 0.0315 |
| 500 x 1e5 | trim with padding | 0.0743 | 0.2465 | 0.1710 | 0.0620 | 0.0524 | 0.0402 |
| 500 x 1e5 | merge (gaps, overlaps) | 0.2455 | 0.2877 | 0.1497 | 0.0583 | 0.1330 | 0.0446 |

How the work is scheduled:

- Traces run in parallel.
- A default call writes each output in one pass from the input into a new, uninitialised array: `normalize` divides into it and `taper` copies the middle and multiplies the ends (both for unmasked, contiguous float64 data; other inputs are converted to float64 first), and trim/slice copy runs and write the fill.
- Within a pool, the element-wise work (`normalize`, `taper` and its cosine windows, and the conversion of a copy to float64) also splits a long trace (from 2 x 65,536 samples) across threads; each sample is computed as it is without splitting, so results do not depend on the thread count.
- Calls with fewer than 65,536 samples in all and calls on a one-thread pool run on the calling thread, and so do single-trace calls other than `normalize` and `Stream.normalize(global_max=True)`: in the benchmark, sending one trace to the pool for `taper` or `detrend` cost more than splitting it saved. Handing these to the pool would only move the data to another core.
- Stats are copied by a deep copy that shares strings and numbers, about four times faster than `copy.deepcopy`. On 500 short traces, copying stats was more than half the Python overhead.

Where seis is not faster:

- `normalize` of one trace in place, on one thread, ties with ObsPy (0.9 to 1.0 ms against 0.9 ms across runs). Both are bound by the division of every sample (wider SIMD does not help: measured 0.47 ms with SSE2, AVX2 or AVX-512 for 10^6 samples), and finding the peak takes one pass.
- `trim` with padding of one trace in place ties with ObsPy (0.5 to 0.7 ms each across runs): both make one copy.

An in-place `trim` of a stream of at least 4 MiB runs in batches (`seis.waveform._core._batch_sizes`): each batch holds at least one trace per thread of the pool and 4 MiB of data per thread, and the last one the rest. The new data of a batch are made after the old data of the batches before it are released, as ObsPy does trace by trace, so the allocator can reuse that memory (where nothing else holds the old data). Before, seis built every padded trace before releasing any input: the 400 MB of output was fresh memory, and touching it cost about 100,000 page faults (about 1 µs each; counted with `getrusage`), which made the in-place trim of 500 traces slower than ObsPy on one thread (0.14 s against 0.07 s). Only streams for which no error can come after the first batch are trimmed in batches: every new array is assembled in Rust from aligned data, no trace is in the stream twice, and the gap samples are made first. Any other stream is trimmed in one batch, as before, so an error leaves an in-place trim undone. The outputs are allocated on the calling thread, not in the pool's threads. A trim without padding, in place, makes no copy at all: the data are views, as in ObsPy.
