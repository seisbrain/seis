# Porting notes: clustering, alignment by similarity and subspace detection (Detex)

`seis_xcorr::align` clusters waveforms by their pairwise correlations (`cluster`) and lines them up by walking the dendrogram with the stored pair lags (`align`), the method of Detex (Derrick Chambers, <https://github.com/d-chambers/Detex>, BSD-3-Clause). It was written from the method as Detex implements it, not translated; the routines read are named below. Detex was read, not run: it is Python 2-era code (`xrange`, `pd.rolling_mean`, Basemap) that modern pandas and Python no longer import, so the oracles are SciPy (the linkage) and ObsPy (the pairwise lags), in `tests/waveform/test_waveform_window_api.py`. In Python, `seis.waveform.cluster` returns both steps' results as an `xarray.Dataset` and `seis.waveform.trim_to` cuts the lined-up windows.

## The method in Detex

- `detex/construct.py`, `createCluster` and `_makeDFcclags`/`_CCX2`: the normalized cross-correlation maximum and its lag for every pair of events at a station; `linkage(1.0000001 - cc)` with SciPy's default, single linkage.
- `detex/subspace.py`, `Cluster.updateReqCC`: groups are the subtrees joined at a dissimilarity up to `1 - ccReq` (default `ccReq` 0.5); the rest are singletons.
- `detex/construct.py`, `createSubSpace`, `_getDelays` and `_traceEventDendro`: within each group, the merges are walked from the leaves; each merge takes the pair of events whose dissimilarity is the merge height (single linkage: the most correlated pair across the two clusters), and shifts every event of the cluster not holding the pair's first event by that pair's lag, the lags of later pairs updated for the shifts already made (`_updateLags`, after Harris, 2006, appendix B).
- `_alignTD`: the delays are offset so the smallest is 0 and the waveforms trimmed to a common length.

## Deviations

| # | Detex (file, routine) | seis | Reason | Test |
|---|---|---|---|---|
| 1 | Whole equal-length multiplexed traces correlated with zero padding, lags up to about half the trace (`construct.py`, `_CCX2`) | The part of the shorter trace that stays inside the other at every lag up to `max_lag` is correlated with each equally long piece of the other (`correlate::normalized`, shared with the differential times), for two traces of one length both ways, the two coefficients at each lag averaged; lags are measured on the traces' start times; lengths may differ | Every lag compares equally long real data, no padding; the order of the traces does not matter; unequal lengths and streams already aligned (e.g. on picks) work | `align::tests::start_times_count_and_the_template_is_the_shorter_trace`, `the_order_of_equally_long_traces_does_not_matter`; `test_pair_lags_match_obspy` |
| 2 | Lags rounded to whole samples for the alignment (`_traceEventDendro`, `int(np.round(...))`); the cosine subsample fit (`_subSamp`) only for the HypoDD file | Subsample lags (the cosine fit of `measure`), applied to start times, which needs no resampling | Sub-sample alignment at no cost | `align::tests::recovers_known_shifts` (within 2 ms at 100 Hz) |
| 3 | The merge's pair found by matching its height to a coefficient, which must be unique: duplicates perturbed at random (`_getDelays`, `_ensureUnique`) | The most correlated measured pair across the two clusters, the first in member order on ties | Deterministic; the same pair for single linkage, and defined for the other linkages | `align::tests::shifted_noisy_copies_are_aligned` |
| 4 | Single linkage only (`linkage(cx)`) | `linkage`: single (default), complete, average or weighted, in SciPy's format | A choice Detex did not expose | `linkage::tests`; `test_linkage_matches_scipy` |
| 5 | Dissimilarity `1.0000001 - cc` | `1 - cc`; a pair not measured at 2 | No offset needed; unmeasured pairs never join below the cut | `align::tests::pairs_that_are_not_measured` |
| 6 | Each group re-linked on its own before the walk (`createSubSpace`) | One walk of the whole dendrogram, aligning merges up to `1 - min_cc` | The same for these linkages: a group is a subtree, and re-linking its members alone gives that subtree | `align::tests::clusters_split_at_min_cc`; `test_linkage_matches_scipy` (`fcluster`) |
| 7 | The peak taken anywhere in the lag range, the edge included | A peak at `max_lag` or no positive peak leaves the pair unmeasured | An edge peak is a bound, not a lag (as in the differential times) | `align::tests::pairs_that_are_not_measured` |
| 8 | Delays offset to start at 0 and the waveforms trimmed to a common length (`_alignTD`) | The shifts of a cluster average zero; the clustering trims nothing, and `trim_to` cuts windows of a fixed sample count around each trace's reference time (its origin less its shift), at the nearest samples, keeping the true times | The windows stay at their true times; the cut is explicit | `align::tests::recovers_known_shifts`; `test_cluster_then_trim_to_lines_the_windows_up` |
| 9 | A station's channels multiplexed and aligned together | Each trace aligned on its own | Streams in, streams out; select one channel per station to align stations | |
| 10 | No correlation with a stack (`validateClusters` checks pairwise coefficients) | `stack_cc`: each trace's correlation with the mean of the other aligned traces of its cluster, each at its nearest whole sample (interpolation would smooth the noise and raise it) | A per-trace quality measure | `align::tests::recovers_known_shifts`, `clusters_split_at_min_cc` |

Comparing traces of one length both ways changed no result for others: `test_same_bits_for_different_lengths` compares with values taken before.

## Tolerances

- The linkage equals SciPy's on the same distances: merges and counts exactly, distances to 1e-12 (the same Lance-Williams updates; SciPy's order of floating-point operations differs at most in the last bits).
- Pair lags and coefficients equal ObsPy's `correlate_template(normalize="full")`, both ways and averaged for traces of one length, refined by the same cosine to 1e-9, and `xcorr_max` of `correlate(a, b)` gives the same whole-sample lag with the opposite sign (ObsPy's shift is that of `a` behind `b`).

## Speed

Pairs run in parallel (rayon), each thread with its own FFT plans; the linkage and the walk are `O(n^2)`. 500 traces of 2000 samples at 100 Hz, `max_lag` 1 s (124,750 pairs): 0.63 s on 16 threads and 4.9 s on one, against 24 s for a Python loop of ObsPy's `correlate` and `xcorr_max` over the pairs and SciPy's `linkage` (best of 3; the machine was shared). Traces of one length are compared both ways since, which takes twice as long. Each comparison computes three FFTs; caching each trace's spectrum would save two where the traces share one geometry.

Short windows (fewer than 2^15 template samples times lags, `correlate::FFT_WORK`) are correlated directly. The direct method computes 16 lags at a time, then 4, then one, keeping each lag's sums in a vector lane, instead of one long chain of dependent additions per lag. Each sum is still added in the same order, so the results are identical bit for bit (`correlate::tests::grouped_lags_add_up_exactly_as_one_by_one`). This made the pairs of 300 traces of 400 samples at 100 Hz, `max_lag` 0.5 s (44,850 pairs, the benchmark's `wf.cluster` case), 5.5 times faster: 0.58 s instead of 3.15 s on one thread.

# Subspace detection

`seis_xcorr::subspace` is the statistic of a subspace detector over a record, its peaks and its largest values in bins; `seis.detect` has the rest (`src/seis/detect`), in numpy. Both were written from the method of Detex and of Harris (2006), not translated. Read were `detex/construct.py`, `subspace.py`, `detect.py`, `fas.py` and `results.py`, and the tutorial; `streamPick.py` (of another project) and `pandas_dbms.py` were not opened. Detex's own numbers can't be had, as above: `tests/detect/test_detect_detex.py` writes its formulas out and compares. The notice is in `LICENSE-DETEX`, without the e-mail address of the author.

## Deviations

| # | Detex (file, routine) | seis | Reason | Test (`tests/detect`) |
|---|---|---|---|---|
| D1 | The mean over all multiplexed channels is taken off the window, and the energy is of `n - 1` samples (`detect.py`, `_MPXDS`) | Each channel without its own mean, and all `n` | An offset of one channel is no signal; the statistic of a window in the subspace is 1 | `test_detect_detex.py::test_statistic` |
| D2 | The threshold is the level that one sample in 1e12 exceeds by a beta distribution fitted to all samples of random blocks of data (`fas.py`; `subspace.py`, `_setThresholds`), or a grid search where SciPy fails (`_approxThld`) | The level with so many peaks a day, by the law of the level crossings of the same distribution, fitted to the 300 largest of a day's 5 s bins, a tenth of them censored | A probability of one sample is no number of false alarms, and one of 1e-12 asks a tail that the fit has not seen | `::test_threshold`; `test_detect_truth.py::test_false_alarms` |
| D3 | Events in the noise make a block with a large statistic be left out by a STA/LTA test (`fas.py`) | The windows of the known events are left out, and the largest tenth of the peaks counts only by its number; the user gives records that are mostly noise | No second detector with thresholds of its own | `test_detect_truth.py::test_events_of_a_swarm` |
| D4 | Two magnitudes, `_estPEMag` and `_estSTDMag` (`detect.py`), medians over stations (`results.py`, `_getMagnitudes`); for a single event the first adds the ratio of the amplitudes, not its logarithm | One, of the energy of the window without that of the noise, but at least that in the subspace; the noise is the median of the ten windows before, and is taken off the known events too; the mean over stations weighted by the uncertainties | The first is too small for events unlike the known ones, the second too large for small ones | `::test_magnitudes_are_between_the_two_of_detex` |
| D5 | Of the detections of a station closer than a buffer the one with the largest statistic stays (`results.py`, `_deleteDetDups`) | The one that noise gives least often, which is then subtracted from the record; the others are judged by what is left | A window on the S wave of an event looks like the P wave of a smaller one | `test_detect_truth.py::test_overlapping_events` |
| D6 | Origin times from the median offset of a detector's events, with their range (`results.py`, `_associateDetections`) | From the offset of the most similar event | Events of one detector may be at other distances | `test_detect_truth.py::test_events_of_a_swarm` |
| D7 | A block of data with a gap or a missing channel is skipped (`detect.py`, `_getRA`) | Windows on either side of a gap of any channel; with a `fill_value` only a gap of all channels is one | An archive always has some | `test_detect_api.py::test_detectors_need_all_their_channels`, `test_detect_truth.py::test_false_alarms_with_a_channel_filled` |
| D8 | Events are normalized before the decomposition if asked for (`subspace.py`, `SVD`, `normalize`) | They are not | Detex's default; on made-up records it made no difference to the sizes of the events found | |

## Tolerances

- The statistic equals Detex's formula to 1e-12 for one channel, times `n / (n - 1)`; for three channels in a band without low frequencies to 2e-3.
- It equals that of EQcorrscan 0.5.2's subspace detector to 5e-5 and the square of its correlation coefficients to 1e-6 (single precision; `tests/oracle_tests/test_detect.py`).

## Speed

The record is transformed in blocks of 8 windows, once for all detectors, and each detector takes one product and one inverse transform for each of its waveforms and blocks, in parallel over detectors and blocks: 3.5 to 4.5 ns for each sample and waveform (of three channels) on one thread of a Core Ultra 9 290HX that was shared with other work.
