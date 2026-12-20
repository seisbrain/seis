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

`butterworth::Filter` is no method of `Trace`: the Butterworth filter that programs run inside (Green's functions, ISOLA), with dasrust's design and recursion, and ObsPy's zero-phase pass (forward, then backward, each from rest) and its high-pass for a band that reaches Nyquist.

A stream's traces are processed by one Rust call, in parallel (`for_each`, rayon on seis's pool), with the GIL released. Merge groups traces by id and merges the groups in parallel. Results do not depend on the number of threads (`tests/waveform/test_waveform_bindings.py::test_thread_count_does_not_change_results`).

## Not yet in Rust

`remove_response` and `remove_sensitivity` are in Rust too; see `crates/seis-response/PORTING.md`. These methods run ObsPy's code on a copy with writable data and return the copy (deviation 1): `simulate`, `resample`, `decimate`, `interpolate`, `rotate`, `trigger`, `stack`, `attach_response`, `newbyteorder`, `split` of masked data, `__add__` (`+` of traces), and the list methods. `max`, `std`, `spectrogram`, `times`, `plot` and `write` are ObsPy's, unchanged (inherited); they do not change the trace. `seis.read` is `obspy.read`.

Options of the overridden methods that run ObsPy's code (on a copy with writable data):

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

1. **Immutable objects (design).** ObsPy's methods modify the trace or stream and return it. Every seis method returns a new `Trace` or `Stream` and leaves the input (data, mask, stats and `stats.processing`, the list of traces) unchanged, and trace data is read-only: `Trace.data` holds a read-only view and cannot be assigned or deleted (`TypeError`); new data makes a new trace, `Trace(data=x, header=tr.stats)`, which stores a read-only view of `x` (`x` keeps its own flag) and sets `npts` to its length. The Rust kernels read the input without copying it and write into a new array allocated by Rust and moved into numpy. ObsPy methods that change their object (`resample`, `decimate`, `simulate`, `rotate`, `sort`, `append`, ...) are overridden to run ObsPy's code on a copy with writable data; `pop`, `st[i] = tr` and `del st[i]` raise `TypeError`, as for a tuple (ObsPy's own code still edits the list). Read-only data makes sharing safe: `copy()` shares the samples (`copy.deepcopy` copies them), `trim` without padding and `slice` return views, and `merge` shares the data of traces it leaves as they are. Calls from ObsPy's own code (`Stream.get_gaps`, plotting, `obspy.signal` helpers and clients, which call `trim`, `sort` and the others for their effect) still get that effect: the object they hold takes the new data and stats, as writable copies, and no array is written to. Empty traces: ObsPy's `detrend`, `taper`, `differentiate` and `integrate` return `None` for them; seis returns the (empty) trace. Tests: `tests/waveform/test_waveform_immutable.py` (every public method, found by introspection), `test_waveform_api.py::test_input_unchanged`, `test_data_is_read_only`, `test_waveform_immutable.py::test_data_cannot_be_assigned_or_deleted`, `test_new_data_makes_a_new_trace`, `test_obspy_internals_still_work_in_place`, `test_empty_traces`.

2. **`detrend("simple")` of one sample (bug fix).** `obspy/signal/detrend.py` `simple` divides by `ndat - 1` = 0 and returns NaN. The line through one sample is the sample, so seis returns 0. Test: `tests/waveform/test_waveform_reference.py::test_detrend_simple_single_sample`.

3. **`integrate` of integer data does not overflow (bug fix).** For int32 data ObsPy's cumulative trapezoid accumulates in the integer type and wraps around; seis integrates in float64. Test: `test_waveform_reference.py::test_integrate_integers_do_not_overflow`.

4. **`filter` input checks.** `obspy/signal/filter.py`: non-finite frequencies give SciPy's "attempt to get argmin of an empty sequence" and a sampling rate of 0 a `ZeroDivisionError`; seis raises `ValueError` naming the problem. Low-pass and band-stop corners at or above Nyquist raise `ValueError` as in ObsPy (SciPy's message), without ObsPy's preceding warning that it will use Nyquist. More than 1000 corners raise `ValueError`. An empty trace is returned unchanged (SciPy's `sosfilt` fails inside ObsPy). Tests: `test_waveform_api.py::test_filter_errors`, `test_waveform_reference.py::test_filter_invalid_corners_raise_like_obspy`, `test_filter_empty_trace`.

5. **`merge` checks its parameters and orders its output.** A method other than -1, 0 and 1, or `interpolation_samples` below -1, raises `ValueError` before merging; ObsPy only fails (or silently does something else) when an overlap needs the method. ObsPy restores the input order of merged traces with `id()` of the input traces, and CPython reuses the ids of traces freed while merging, so the place of merged traces in ObsPy's output varies from run to run; seis puts traces joined by the merge first, in id order, then the others, as ObsPy's comment intends. Tests: `test_waveform_api.py::test_merge_errors`, `test_waveform_reference.py::test_merge_order`, `merged` in the same file (comparisons with ObsPy sort by id and start).

6. **Batches are atomic.** A stream method validates every trace before changing any (filter designs, taper lengths, detrend breakpoints, differentiate lengths), so an error is named with the trace index before any work is done; ObsPy stops part way, with some traces changed. Tests: `test_waveform_api.py::test_stream_error_names_the_trace`, `test_failing_batch_changes_nothing`.

7. **Numerics.** `detrend("polynomial")` projects onto orthonormal discrete polynomials (three-term recurrence) instead of solving numpy's scaled Vandermonde least-squares problem, which loses accuracy as `n**order` grows; the results agree within the tolerances below and seis's are closer to exact. `detrend("linear")` uses the closed-form least-squares line per segment instead of LAPACK's `gelsd`. float32 data is processed in float64 and rounded once (ObsPy computes some steps in float32). Int64 values beyond 2^53 are rounded to float64, as numpy does.

8. **Interpolation to a slower rate** (`wf.correlation_differential_times` of traces of different sampling rates; `resample::lanczos_resample`). The kernel and the sums of ObsPy's `lanczos_interpolation` with `a=20`, which refuses a last sample that rounding puts beyond the end of the trace (31 samples at 100 Hz taken at 80 Hz); seis returns it. Test: `test_waveform_bindings.py::test_lanczos_resample_is_obspys`.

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

Measured with `crates/seis-waveform/benches/bench_vs_obspy.py` (ObsPy 1.5.2, numpy 2.5.5, 16 CPUs; best of 5, wall clock, seconds). The columns:

- **ObsPy in place**: ObsPy's method on a fresh copy of the stream, the copy not timed. This is how ObsPy is usually used.
- **ObsPy copy+op**: `st.copy().method(...)`, the copy timed too. This gives what seis gives: a new stream, the input unchanged. Compare seis with this column.
- **seis**, on one thread and on all threads (`RAYON_NUM_THREADS`).

| shape | method | ObsPy in place | ObsPy copy+op | seis, 1 thread | seis, all threads |
|---|---|---:|---:|---:|---:|
| 1 x 1e6 | detrend linear | 0.0455 | 0.0509 | 0.0021 | 0.0021 |
| 1 x 1e6 | detrend demean | 0.0014 | 0.0019 | 0.0011 | 0.0009 |
| 1 x 1e6 | taper 5% hann | 0.0041 | 0.0046 | 0.0020 | 0.0012 |
| 1 x 1e6 | filter bandpass zerophase | 0.0133 | 0.0139 | 0.0112 | 0.0112 |
| 1 x 1e6 | differentiate | 0.0021 | 0.0030 | 0.0009 | 0.0009 |
| 1 x 1e6 | integrate | 0.0045 | 0.0052 | 0.0013 | 0.0013 |
| 1 x 1e6 | normalize | 0.0009 | 0.0011 | 0.0008 | 0.0004 |
| 1 x 1e6 | trim with padding | 0.0006 | 0.0009 | 0.0004 | 0.0004 |
| 1 x 1e6 | merge (gaps, overlaps) | 0.0016 | 0.0021 | 0.0006 | 0.0006 |
| 500 x 1e5 | detrend linear | 1.1250 | 1.3276 | 0.2411 | 0.0680 |
| 500 x 1e5 | detrend demean | 0.2495 | 0.4454 | 0.1802 | 0.0651 |
| 500 x 1e5 | taper 5% hann | 0.2313 | 0.3998 | 0.2051 | 0.0524 |
| 500 x 1e5 | filter bandpass zerophase | 1.1354 | 1.3322 | 0.6772 | 0.0968 |
| 500 x 1e5 | differentiate | 0.1871 | 0.3629 | 0.1775 | 0.0671 |
| 500 x 1e5 | integrate | 0.3185 | 0.4855 | 0.2007 | 0.0683 |
| 500 x 1e5 | normalize | 0.0727 | 0.2409 | 0.1813 | 0.0568 |
| 500 x 1e5 | trim with padding | 0.0728 | 0.2480 | 0.1691 | 0.0539 |
| 500 x 1e5 | merge (gaps, overlaps) | 0.2503 | 0.2975 | 0.1339 | 0.0631 |

How the work is scheduled:

- Traces run in parallel.
- Every call writes its output in one pass from the input into a new, uninitialised array: `normalize` divides into it and `taper` copies the middle and multiplies the ends (both for unmasked, contiguous float64 data; other inputs are converted to float64 first), and trim/slice copy runs and write the fill.
- Within a pool, the element-wise work (`normalize`, `taper` and its cosine windows, and the conversion of a copy to float64) also splits a long trace (from 2 x 65,536 samples) across threads; each sample is computed as it is without splitting, so results do not depend on the thread count.
- Calls with fewer than 65,536 samples in all and calls on a one-thread pool run on the calling thread, and so do single-trace calls other than `normalize` and `Stream.normalize(global_max=True)`: in the benchmark, sending one trace to the pool for `taper` or `detrend` cost more than splitting it saved. Handing these to the pool would only move the data to another core.
- Stats are copied by a deep copy that shares strings and numbers, about four times faster than `copy.deepcopy`. On 500 short traces, copying stats was more than half the Python overhead.

Where seis is not faster:

- Against ObsPy in place, on one thread, seis is slower for `normalize` and `trim` with padding of 500 traces (0.18 and 0.17 s against 0.07 s) and ties for `taper`, `differentiate` and `detrend("demean")`. ObsPy writes into memory it already holds; seis writes every result into new memory (the input is read-only), and the 400 MB of output is fresh pages: touching them costs about 100,000 page faults (about 1 µs each; counted with `getrusage`). The kernels themselves are as fast as in place: with glibc's allocator told to keep freed memory (`GLIBC_TUNABLES=glibc.malloc.mmap_threshold=4294967295:glibc.malloc.trim_threshold=4294967295`), 100 traces of 10^5 samples on one thread take 15 ms for `taper` (38 ms by default) and 8 ms for `trim` with padding (31 ms). With all threads seis is faster. A trim without padding makes no copy: the data are views.
