# Porting notes: clustering and alignment by similarity (Detex)

`seis_xcorr::align` clusters waveforms by their pairwise correlations (`cluster`) and lines them up by walking the dendrogram with the stored pair lags (`align`), the method of Detex (Derrick Chambers, <https://github.com/d-chambers/Detex>, BSD-3-Clause). It was written from the method as Detex implements it, not translated; the routines read are named below. Detex was read, not run: it is Python 2-era code (`xrange`, `pd.rolling_mean`, Basemap) that modern pandas and Python no longer import, so the oracles are SciPy (the linkage) and ObsPy (the pairwise lags), in `tests/waveform/test_waveform_window_api.py`. In Python, `seis.waveform.cluster` returns both steps' results as an `xarray.Dataset` and `seis.waveform.trim_to` cuts the lined-up windows.

## The method in Detex

- `detex/construct.py`, `createCluster` and `_makeDFcclags`/`_CCX2`: the normalized cross-correlation maximum and its lag for every pair of events at a station; `linkage(1.0000001 - cc)` with SciPy's default, single linkage.
- `detex/subspace.py`, `Cluster.updateReqCC`: groups are the subtrees joined at a dissimilarity up to `1 - ccReq` (default `ccReq` 0.5); the rest are singletons.
- `detex/construct.py`, `createSubSpace`, `_getDelays` and `_traceEventDendro`: within each group, the merges are walked from the leaves; each merge takes the pair of events whose dissimilarity is the merge height (single linkage: the most correlated pair across the two clusters), and shifts every event of the cluster not holding the pair's first event by that pair's lag, the lags of later pairs updated for the shifts already made (`_updateLags`, after Harris, 2006, appendix B).
- `_alignTD`: the delays are offset so the smallest is 0 and the waveforms trimmed to a common length.

## Deviations

| # | Detex (file, routine) | seis | Reason | Test |
|---|---|---|---|---|
| 1 | Whole equal-length multiplexed traces correlated with zero padding, lags up to about half the trace (`construct.py`, `_CCX2`) | The part of the shorter trace that stays inside the other at every lag up to `max_lag` is correlated with each equally long piece of the other (`correlate::normalized`, shared with the differential times); lags are measured on the traces' start times; lengths may differ | Every lag compares equally long real data, no padding; unequal lengths and streams already aligned (e.g. on picks) work | `align::tests::start_times_count_and_the_template_is_the_shorter_trace`; `test_pair_lags_match_obspy` |
| 2 | Lags rounded to whole samples for the alignment (`_traceEventDendro`, `int(np.round(...))`); the cosine subsample fit (`_subSamp`) only for the HypoDD file | Subsample lags (the cosine fit of `measure`), applied to start times, which needs no resampling | Sub-sample alignment at no cost | `align::tests::recovers_known_shifts` (within 2 ms at 100 Hz) |
| 3 | The merge's pair found by matching its height to a coefficient, which must be unique: duplicates perturbed at random (`_getDelays`, `_ensureUnique`) | The most correlated measured pair across the two clusters, the first in member order on ties | Deterministic; the same pair for single linkage, and defined for the other linkages | `align::tests::shifted_noisy_copies_are_aligned` |
| 4 | Single linkage only (`linkage(cx)`) | `linkage`: single (default), complete, average or weighted, in SciPy's format | A choice Detex did not expose | `linkage::tests`; `test_linkage_matches_scipy` |
| 5 | Dissimilarity `1.0000001 - cc` | `1 - cc`; a pair not measured at 2 | No offset needed; unmeasured pairs never join below the cut | `align::tests::pair_statuses` |
| 6 | Each group re-linked on its own before the walk (`createSubSpace`) | One walk of the whole dendrogram, aligning merges up to `1 - min_cc` | The same for these linkages: a group is a subtree, and re-linking its members alone gives that subtree | `align::tests::clusters_split_at_min_cc`; `test_linkage_matches_scipy` (`fcluster`) |
| 7 | The peak taken anywhere in the lag range, the edge included | A peak at `max_lag` or no positive peak leaves the pair unmeasured | An edge peak is a bound, not a lag (as in the differential times) | `align::tests::pair_statuses` |
| 8 | Delays offset to start at 0 and the waveforms trimmed to a common length (`_alignTD`) | The shifts of a cluster average zero; the clustering trims nothing, and `trim_to` cuts windows of a fixed sample count around each trace's reference time (its origin less its shift), at the nearest samples, keeping the true times | The windows stay at their true times; the cut is explicit | `align::tests::recovers_known_shifts`; `test_cluster_then_trim_to_lines_the_windows_up` |
| 9 | A station's channels multiplexed and aligned together | Each trace aligned on its own | Streams in, streams out; select one channel per station to align stations | |
| 10 | No correlation with a stack (`validateClusters` checks pairwise coefficients) | `stack_cc`: each trace's correlation with the mean of the other aligned traces of its cluster, each at its nearest whole sample (interpolation would smooth the noise and raise it) | A per-trace quality measure | `align::tests::recovers_known_shifts`, `clusters_split_at_min_cc` |

Splitting the one function into `cluster` and `align` (the walk, which reads the stored lags) changed no result: `align::tests::same_bits_as_before_the_split` and `test_same_bits_as_align_similarity` compare digests and values taken before the split, bit for bit.

## Tolerances

- The linkage equals SciPy's on the same distances: merges and counts exactly, distances to 1e-12 (the same Lance-Williams updates; SciPy's order of floating-point operations differs at most in the last bits).
- Pair lags and coefficients equal ObsPy's `correlate_template(normalize="full")` refined by the same cosine to 1e-9, and `xcorr_max` of `correlate(a, b)` gives the same whole-sample lag with the opposite sign (ObsPy's shift is that of `a` behind `b`).

## Speed

Pairs run in parallel (rayon), each thread with its own FFT plans; the linkage and the walk are `O(n^2)`. 500 traces of 2000 samples at 100 Hz, `max_lag` 1 s (124,750 pairs): 0.63 s on 16 threads and 4.9 s on one, against 24 s for a Python loop of ObsPy's `correlate` and `xcorr_max` over the pairs and SciPy's `linkage` (best of 3; the machine was shared). Each pair computes three FFTs; caching each trace's spectrum would save two where the traces share one geometry.

Short windows (fewer than 2^15 template samples times lags, `correlate::FFT_WORK`) are correlated directly. The direct method computes 16 lags at a time, then 4, then one, keeping each lag's sums in a vector lane, instead of one long chain of dependent additions per lag. Each sum is still added in the same order, so the results are identical bit for bit (`correlate::tests::grouped_lags_add_up_exactly_as_one_by_one`). This made the pairs of 300 traces of 400 samples at 100 Hz, `max_lag` 0.5 s (44,850 pairs, the benchmark's `wf.cluster` case), 5.5 times faster: 0.58 s instead of 3.15 s on one thread.
