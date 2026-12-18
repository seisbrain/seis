# Porting notes: seis-ml

`seis-ml` ports the inference path of SeisBench 0.13.0 (GPL-3.0; Woollam et al., 2022) for PhaseNet and EQTransformer. The networks run through ONNX in tract, so PyTorch is not needed. The parts of ObsPy 1.5.2 (LGPL-3.0) and numpy 2.5 that the path relies on are ported too:

- **SeisBench, `seisbench/models/base.py`**: `WaveformModel.annotate` and `classify` (`annotate_stream_pre`, `_build_comp_dict`, `sanitize_mismatching_overlapping_records`, `GroupingHelper` with `_group_instrument`, `_group_full`, `_merge_intervals` and `_align_fractional_samples`, `stream_to_array`, `_cut_fragments_array`, `_predictions_to_stream`), `WaveformModel.picks_from_annotations` and `detections_from_annotations`.
- **SeisBench, other files**: `phasenet.py` and `eqtransformer.py` (`annotate_batch_pre`, `annotate_batch_post`, `classify_aggregate`), `ext/utils.c` (`stack_windows`), and `util/trace_ops.py` (`stream_slice`).
- **ObsPy**: `Stream.merge(-1)` (`Stream._cleanup`), `Trace.resample(no_filter=True)`, `Trace.decimate(no_filter=True)`, the `lowpass` and `bandpass` filters (from `seis-waveform`), `trigger_onset` (from `seis-pick`), and the `UTCDateTime` arithmetic and comparisons.
- **numpy**: `np.unique` of an object array of `UTCDateTime` (its introsort, `src/npsort.rs`) and `np.interp`.

The networks themselves are graph templates exported from SeisBench's model classes (`templates/make_templates.py`). They carry no weights.

SeisBench is the differential oracle. `tests/seisbench.rs` compares the whole pipeline with SeisBench on messy synthetic streams, using a stand-in network. `network::tests::templates_run_as_in_pytorch` compares each template, filled with synthetic weights, with PyTorch. `annotate::tests::sums_as_pytorch` compares the float32 sums of the normalisation with PyTorch's. The fixtures are written by `tests/data/make_fixtures.py`. The tolerances are stated in each test. The trained weights are compared with SeisBench end to end by the oracle tests of the Python API (`seis.pick.model_pick`), which come with the module that downloads them.

Times are integer nanoseconds and follow `UTCDateTime`'s rules. Adding seconds rounds to the nanosecond. Differences round to microseconds. Comparisons use nanoseconds rounded to microseconds, ties to even. The model's arithmetic is float32 where SeisBench's is (`torch` and the stacking extension). The stream handling is float64, as in ObsPy.

The window normalisation is PyTorch's float32 arithmetic bit for bit. The mean is PyTorch's float32 sum over the count: `annotate::torch_sum` ports the cascade of ATen's `SumKernel.cpp` (8-lane vectors, four accumulators of four levels each), which PyTorch 2.16 runs alike with its AVX2, AVX-512 and default kernels (checked on x86-64, 200 random sums each; ARM's NEON kernel was not checked). The standard deviation accumulates in float64, as PyTorch's does. A constant window therefore normalises as in PyTorch, to its rounding residual over 1e-10 (a constant 0.1 becomes about -74.5), and so does a large DC offset with small fluctuations (`tests/seisbench.rs`, cases `dc_offset` and `dc_offset_eqt`).

## Differences

| # | Original location | Difference | Reason | Test |
|---|---|---|---|---|
| 1 | `base.py`, `stream_to_array` and `GroupingHelper` | An instrument with traces but none of the model's components (only `HHX` traces for a `ZNE` model) gives no annotation. | SeisBench fails there with a NaN mean or an `IndexError`. | `annotate::tests::arrays_from_groups` |
| 2 | ObsPy `Trace.resample`, `scipy.fftpack.rfft` | The Fourier resampling of float32 data runs in float64. | SciPy keeps float32 data in float32. One precision is simpler, and the difference (about 1e-7 relative) is below the float32 rounding the model applies next. Data that were filtered first (EQTransformer's original weights) are float64 in both. | `resample::tests::obspy_doc_example`, `tests/seisbench.rs` (cases `rates`, `rates_f32`) |
| 3 | `base.py`, `GroupingHelper._merge_intervals` | Where SeisBench's interval merge would index past the end of its arrays, the merge returns a typed error. | SeisBench raises an `IndexError` there. | `group::tests::interval_index_errors_are_typed` |
| 4 | `base.py`, `stream_to_array` | A trace that its group's extent cuts (the extent is a difference of times, rounded to microseconds, so this happens at rates of megahertz) gives a typed error. | numpy fails to broadcast it into the array. | `annotate::tests::cut_traces_are_refused` |
| 5 | ObsPy `Stream._cleanup` | Traces of one id that touch but differ in sampling rate, data type or calibration factor give a typed error. The error names the id and the field that differs. | ObsPy raises a `TypeError` from `Trace.__add__`. It never skips the merge, because `_cleanup` catches a message that `_merge_checks` no longer raises. | `stream::tests::cleanup_of_unlike_traces_sorts_and_fails_where_they_touch` |
| 6 | `base.py`, `picks_from_annotations` and `detections_from_annotations` | A negative or non-finite threshold is refused. Thresholds compare with the float32 probabilities in float32, as numpy compares a float32 array with a Python float (the defaults, and any `float` given); a numpy `float64` threshold would compare in float64 in SeisBench. | With a negative threshold every sample triggers. A NaN threshold never triggers. Neither is a choice anyone means. seis takes thresholds as `float`. | `classify::tests::triggers_in_float32` |
| 7 | `base.py`, `classify` | Picks and detections come by rule, then annotation trace, then time. | SeisBench sorts its picks with a comparison that is no strict order (start time, or end time, or id), so its order is an artifact of the sort; seis's tables sort by time, id and phase. | `classify::tests::triggers_in_float32` |
| 8 | (none) | Traces of more than `MAX_SAMPLES` samples, Fourier resampling of all traces to more than that together, sampling rates whose frequency step overflows, windows of more than `MAX_WINDOW` samples, and times outside the `i64` nanosecond range are refused. | These are memory and overflow guards; SeisBench has no limits. | `resample::tests::decimates_and_keeps_rates`, `refuses_rates_without_a_frequency_step`, `annotate::tests::checks_traces` |
| 9 | `base.py`, `annotate` (`batch_size`, the asyncio queues) | Windows run in parallel on rayon's threads, one window per tract run. Stacking takes them in order of offset. `batch_size` only bounds the windows held in memory at once. | Parallel windows are what pays on a CPU. Accumulating in a fixed order makes the float32 sums identical for any number of threads and any `batch_size`. SeisBench's results do not depend on `batch_size` either. | `tests/seisbench.rs::any_number_of_threads_gives_the_same`, `batched_engines_match_too` |

One difference is not chosen. `sanitize_mismatching_overlapping_records` keeps overlapping traces of one channel only where their samples are equal, and traces of one channel at two rates are compared after resampling. Resampled samples equal the other trace's only by an accident of rounding (a constant at 40 Hz and at 100 Hz, say), and the FFTs of RustFFT and SciPy round differently, so such an accident can go the other way and drop both traces. Recorded data never resample to equal samples, and zeros stay zeros in both (case `mixed_rate_records`).

## Networks

The weights of a template are filled by name from a state dict (`template::fill`). No graph from elsewhere is run.

- **PhaseNet** (`phasenet`) is SeisBench's `PhaseNet(in_channels=3, classes=3)`.
- **EQTransformer** (`eqtransformer`) is `EQTransformer(lstm_blocks=3)`. Its LSTMs are ONNX `LSTM` nodes with sigmoid gates, as in `torch.nn.LSTM`.
- **`eqtransformer_conservative`** is for the `original` weights (`original_compatible="conservative"`). SeisBench's `CustomLSTM` has hard-sigmoid gates. Each direction is an ONNX `Scan` whose body is that cell, in the cell's order of operations. An ONNX `LSTM` node cannot carry the hard sigmoid in tract, because tract ignores the `activations` attribute. `template::check_supported` refuses such a node. Tests: `template::tests::conservative_eqtransformer_uses_scan_with_hard_sigmoid` and `refuses_lstm_activations`.
- **`eqtransformer_nonconservative`** is the same `Scan` with sigmoid gates, for `original_nonconservative` (`lstm_blocks=2`).

Tract differs from PyTorch by at most 5e-5 on these networks (`network::tests::templates_run_as_in_pytorch`), because float32 sums run in another order. onnxruntime differs from PyTorch by about as much (`templates/make_templates.py`).

A window with a NaN gives NaN everywhere (`TractNetwork::run`). PyTorch carries a NaN through every layer of these networks, while tract's ReLU and max-pooling drop it. Normalisation spreads a NaN over its component, which every filter of the first layer reads, so PyTorch predicts NaN everywhere in such a window (the third window of `network::tests::templates_run_as_in_pytorch`).
