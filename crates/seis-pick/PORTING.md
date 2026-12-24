# Porting notes: seis-pick

`seis-pick` ports two originals:

- **FilterPicker** from M. Bagagli's NumPy implementation, PyPI `filterpicker==1.1.0` (MIT; `filterpicker/filterpicker.py`, class `FilterPicker`). That implementation follows Lomax, Satriano & Vassallo (2012), SRL 83(3), and the published erratum to eq. 5. The algorithm was checked against the paper and Earthworm's `pick_FP` documentation. Lomax's own C and Java code was not used for the port.
- **ObsPy's triggers and pickers**, from `obspy.signal.trigger` 1.5.2 (LGPL-3.0). The Python functions are in `obspy/signal/trigger.py`. The C functions are in `obspy/signal/src/` (`stalta.c`, `recstalta.c`, `pk_mbaer.c`, `arpicker.c`, `aic_simple.c`, and `filt_util.c` via `arpicker.c`).

Everything runs in f64. Windows given in seconds become samples by rounding (as every length of time in the options). There are two exceptions:

- AR-AIC truncates, as `arpicker.c` does.
- FilterPicker uses `round_ties_even(t / Δt + 0.00111)`, as `FilterPicker._sec2sample` does.

The originals are the differential oracles: ObsPy in `tests/pick/test_pick_reference.py`, which always runs, and FilterPicker 1.1.0 in `tests/oracle_tests/test_pick.py`, which runs with `pytest --oracle`. Tolerances are stated at the top of each file.

`seis.pick.legacy.filterpicker()` reproduces FilterPicker 1.1.0 and `seis.pick.legacy.ar_aic()` ObsPy's AR-AIC (`legacy_filterpicker110` and `legacy_obspy` of the crate). The other ObsPy deviations below only fix crashes, NaN or undefined behaviour, or change a convention, so they have no switch.

## FilterPicker

The differences below are justified by the paper, filterpicker 1.1.0's code and Earthworm's `pick_FP` documentation. Lomax's own code was not read for the port.

| # | Original location | Difference | Reason | Test |
|---|---|---|---|---|
| 1 | `_loopOverBands`, `for n in range(1, self.numBnd)` | Band 0 (`T_0 = Δt`) is included. | The paper's bands start at `n = 0`. Its figures show picks triggered on band 0 (`T_0 = ΔT`). The plot labels `base**(kk-1)` and `run()`'s `pickFRQ+1` suggest a 1-based slip in 1.1.0. | `filterpicker::tests::band_counts` |
| 2 | `_setup`, `numBnd = ceil(log(base**ceil(log(tf)/log(base)))/log(base))` | `N` is the smallest integer with `r^N ≥ T_filter/Δt`, computed in integers. The bands are `0 ..= N`, which is `N + 1` bands. | The paper contradicts itself. Table 1 gives `N_band = ceiling[log2(T_filter/ΔT)]`, while its worked example uses `ceiling[log2(1/0.01)] + 1 = 8` bands, `n = 0 .. 7`. Earthworm's `pick_FP` also uses `N + 1` bands, `n = 0 .. N`. The port follows the text and Earthworm, so the longest band, at or above `T_filter`, is not dropped. 1.1.0 runs bands `1 .. N-1`. Its floating-point formula also gives one more `N` for some ratios other than 2: base 5 with 26 samples gives 4, not 3. With base 2 the formulas agree below 200000 samples. Legacy mode keeps 1.1.0's bands and formula. | `filterpicker::tests::band_counts` |
| 3 | `_loopOverBands`, `convVec = [0, ones(Tup-2), 0] / Tup` | A trigger at `t` is confirmed when `sum(F[t .. t+Tup-1]) > S2 · Tup`. | The paper integrates over `t_trig .. t_trig + T_up`. 1.1.0's kernel averages `Tup - 2` samples over `Tup`, so `Tup = 2` never picks and `Tup = 1` raises in NumPy. | `filterpicker::tests::legacy_window_and_blocking` |
| 3a | `_analyzeTrigger`, triggers after `numSMP - Tup` dropped | Triggers in the last `Tup` samples are confirmed by the samples that exist. | 1.1.0's exclusion is conservative, not a bug. Because `F ≥ 0`, a partial sum that already exceeds `S2 · Tup` guarantees confirmation; the paper confirms "if and when" the integral exceeds it. | `filterpicker::tests::legacy_window_and_blocking` |
| 4 | `_analyzeTrigger`, `limT = base**bandTrg / 20` | The uncertainty `σ = t_trig − t_pick` has a floor of `T_k / 40` and of one sample. Only the uncertainty grows: the reported trigger, strength and polarity stay at the first sample above `S1`. | The paper delays `t_trig` so that `σ ≥ T_k/40`, which is `/20` on the full width `2σ`. 1.1.0 applies `/20` to `σ` itself, doubling the floor. The one-sample floor is already implied, since the pick precedes the trigger; it is kept explicit so that no uncertainty is smaller than a sample. The trigger is not moved, because the polarity window would then need filtered values beyond it. | `filterpicker::tests::uncertainty_floor_and_polarity` |
| 5 | `_analyzeTrigger`, `if idxDrop:` after `np.where(FnS[tmpTrg:] < 2)` | When the summary function never drops below 2 after a pick, the rest of the trace is blocked. 1.1.0 blocks nothing then and picks again at every later confirmed trigger. | The paper allows no new pick until the function drops below 2. | `filterpicker::tests::legacy_window_and_blocking` |
| 6 | (not computed) | Picks carry a polarity and a strength in both modes. | Polarity is the sign of the summed first differences of the trigger band's filtered signal between pick and trigger, when that sum exceeds 66% of the absolute sum; otherwise it is undecidable. Strength is the summary function at the trigger. Both are from the paper. | `filterpicker::tests::uncertainty_floor_and_polarity`, `picks_an_impulsive_onset_with_its_polarity` |
| 7 | (none) | Data whose max \|y\| is outside `[2^-60, 2^60]` are first scaled by a power of two. | `E_n = Y_n²` and its variance overflow or underflow otherwise. The scaling is exact and the function is scale-invariant, so data in range are processed bit-identically. | `filterpicker::tests::scale_does_not_change_the_result` |
| 8 | `__init__` / `run` on empty data | Empty data give no picks. | 1.1.0 raises an IndexError. | `filterpicker::tests::noise_and_short_data_give_no_picks` |
| 9 | `get_evaluation_function` | The returned characteristic function is 0 over the first `T_long` samples, where no trigger counts. Legacy mode returns 1.1.0's values. | The function is that on which the picker triggers. The STA/LTA functions are likewise 0 before their long window. | `filterpicker::tests::picks_an_impulsive_onset_with_its_polarity` |

1.1.0 is followed where it might look like a departure from the paper:

- **Differencing.** The data are differenced once, inside the first high-pass, with `y(-1)` the mean over the first `T_long` (eq. 2). Read literally, eqs. 2 and 3 difference twice. The paper's prose says band 0 is "similar to the raw signal twice differentiated", which is one explicit difference plus band 0's filter. The port briefly used the literal reading. On 80 synthetic onsets, it missed 19 on white noise, against 10 for 1.1.0's reading (see the sensitivity check below).
- **Pick sample.** The pick is the last sample where the trigger band's function was below its running level. That is "near the last point with CF within the pre-phase signal or noise", one sample before the first signal sample. A step at sample 1500 is picked at 1499 and triggers at 1500 (`filterpicker::tests::a_step_is_picked_at_the_last_noise_sample`).

**Sensitivity check:** 80 synthetic onsets at 100 Hz, frequencies 1–20 Hz, amplitudes 3–100 times the noise.

| Noise | Port, missed | 1.1.0, missed | Port, mean error | 1.1.0, mean error |
|---|---|---|---|---|
| White | 7 | 10 | 1.23 samples | 1.26 samples |
| Red (AR(1), 0.95) | 0 | 2 | 1.73 samples | 1.28 samples |

Neither mode had false picks. Errors are measured against the first nonzero signal sample, so a perfect last-noise-sample pick scores 1.

The following are kept from 1.1.0:

- `F_n` and `E_n` are clipped at `5·S1`.
- `F_n < 1` is set to 0.
- The running level `<F_n>` is clamped to `[0.5, S1/2]`.
- Triggers in the first `T_long` are excluded.
- Comparisons are strict (`>`).

In legacy mode the picks, uncertainties and bands equal the original's on random synthetics and on the original's own test data. The characteristic function agrees to 1e-12 relative (`test_filterpicker_original_test_data`, which needs `SEIS_FILTERPICKER_TESTS` pointing at a copy of the original repository's `tests` directory).

## ObsPy

| Function | Original location | Difference | Reason | Test |
|---|---|---|---|---|
| classic | `stalta.c`, `stalta` | 0 where the LTA is 0. All zeros for data shorter than `nlta`. | Zero data give 0/0 = NaN; ObsPy's own `classic_sta_lta_py` guards against this and returns 0. On short data the original raises a deliberate error (`len(data) < nlta`); returning zeros is a behaviour choice, matching the recursive function. | `test_obspy_nan_for_zero_data_ours_zero`; `sta_lta::tests::classic_is_a_ratio_of_window_means` |
| classic | `stalta.c`, `stalta` | Each window is summed from its own samples (`Stalta::of_squares` of dasrust). The original adds the sample that enters a running sum and subtracts the one that leaves it. | A strong event leaves its rounding in the running sums, and the ratios stay wrong until the data end. Measured on an hour at 100 Hz of noise, an event of 8e6 times it (a 24-bit record's full scale) at 600 s and noise ten times lower from 900 s on: the original's ratios are off by up to 2.8, and two arrivals of ten times that noise, at 1500 and 2500 s, trigger 3 and 2 samples late, with a ratio of 8.1 where 10.7 is right. In zeros after data, such as a filled gap, the original divides one rounding by the other; the ratio is 0. On records with neither, the two agree to 1e-9 (`test_characteristic_matches_obspy`). The sums take 2.5 to 3 times as long as the original's (14 ms for a day at 100 Hz) at windows of 0.5 s and more, and 6.5 times at windows of 1 and 10 samples; a call from Python at the default windows takes 1.5 times as long. | `test_ratios_are_right_after_a_strong_event`; `sta_lta::tests::ratios_are_those_of_their_windows_whatever_came_before` |
| recursive | `recstalta.c`, `recstalta` | `charfct[0]` is 0, and so is the ratio where the LTA is 0. The first `min(nlta, n)` samples are zeroed even when `nlta ≥ n`. | The loop starts at 1 and `if (nlta < ndat)` skips the zeroing, so `charfct[0]` (from `np.empty`) is uninitialised only for data no longer than `nlta`. Zero data give NaN; `recursive_sta_lta_py` returns 0. | `sta_lta::tests::recursive_matches_its_recursion`; `test_obspy_nan_for_zero_data_ours_zero` |
| delayed | `trigger.py`, `delayed_sta_lta` | Not ObsPy's ratios but the method's (Withers et al., 1998): the mean square of the `nsta` samples ending at `i` over that of the `nlta` samples ending at `i − nsta − 1`. Each window is summed from its own samples (`Stalta::of_squares_apart` of dasrust). `nsta` must not exceed `nlta`. | ObsPy has a sign error: it adds the sample that leaves a window, where the method subtracts it, so its windows never end and the ratio tends to `nlta/nsta`. Negative indices also wrap around to the end of the trace. Both are reported in [obspy#3823](https://github.com/obspy/obspy/issues/3823). With the sign right, such running sums still keep the rounding of a strong event, as the classic ones do: on the record described there, ratios down to −1.4, 259,643 of the 260,000 from 1000 s on negative, and the two arrivals 8 and 4 samples late. | `test_delayed_matches_its_definition_and_fixes_obspy`; `test_ratios_are_right_after_a_strong_event`; `sta_lta::tests::ratios_are_those_of_their_windows_whatever_came_before` |
| carl | `trigger.py`, `carl_sta_trig` | Same definition, including the one-sample LTA delay. Running sums are recomputed exactly every window (`util::window_sums`). Requires `nsta ≤ nlta`. | Prevents round-off drift on long traces. | `test_characteristic_matches_obspy` (1e-9 relative) |
| classic, recursive, delayed, z | (none) | Data whose largest \|value\| is outside `[2^-60, 2^60]` are scaled by a power of two first. | Squares overflow to inf (NaN ratios) or underflow to 0 far from unit scale. The functions are scale-invariant and the scaling is exact, so data in range are processed bit-identically. | `sta_lta::tests::huge_and_tiny_data_are_scaled` |
| z | `trigger.py`, `z_detect` | 0 where the standard deviation of the STA is 0. Data no longer than `nsta` give zeros. | ObsPy returns NaN for constant data, and raises an IndexError for data no longer than `nsta`. | `sta_lta::tests::z_detect_standardizes_the_short_term_energy` |
| trigger_onset | `trigger.py`, `trigger_onset` | Requires `off ≤ on`. | With `off > on`, and no value at or above `off`, the original raises an IndexError. | `onset::tests::trigger_onset_matches_obspy`; `test_triggers_match_obspy` |
| pk_baer | `trigger.py`, `pk_baer`, `return pptime.value + 1` | Returns the 0-based index, which is ObsPy's value minus one. The pick time is the same: ObsPy's `p` converts to `(p − 1)/df` after the first sample. | ObsPy returns a 1-based sample number on purpose. The +1 came in commit 03507599ae, and its test value matches the UNESCO Fortran reference. A sinusoid starting at index 2000 is returned as 2001. (ObsPy's tutorial divides by `df` without subtracting 1.) | `test_baer_matches_obspy_sample_numbers`; `test_baer_time_is_obspys_one_based_sample_converted` |
| pk_baer | `pk_mbaer.c`, `ppick` | No bonus samples for very strong values: the same as ObsPy. | Not a deviation, recorded because the code suggests one: Baer's Fortran adds two to the trigger duration for values above `4·thr1`, but `pk_mbaer.c` has that line commented out, and so does this port. | `test_baer_short_strong_pulse_is_not_a_pick` |
| pk_baer | `pk_mbaer.c`, `ppick` | No pick returns nothing. | ObsPy returns 1 (0 + 1), an undocumented sentinel. Real picks are always at 2 or later. | `test_baer_obspy_returns_one_for_no_pick`; `baer::tests::trigger_at_the_end_and_none` |
| pk_baer | `pk_mbaer.c`, `preset` | `noise_length` is clamped to the data length. `ω = 1` when the derivative's energy is 0. | `preset` reads `preset_len` samples unchecked, which segfaults when the window is longer than the data. With `preset_len ≤ 1`, or a constant noise window, `ω = 0/0` makes the function NaN. | `baer::tests::trigger_at_the_end_and_none` |
| pk_baer | `pk_mbaer.c`, `ppick` | The same power-of-two scaling as the STA/LTA functions. | The envelope is a fourth power of the data, which overflows above about 1e77. | `baer::tests::scale_does_not_change_the_pick` |
| pk_baer | `pk_mbaer.c`, `ppick` | f64 instead of f32. | Precision. The function agrees to 1e-4 relative and the picks are equal. | `test_baer_matches_obspy_sample_numbers` |
| ar_pick | `arpicker.c`, `ar_picker`, the prediction loops `f -= buff1[i+k-j]*ar_f[j]` (`j = 0..m-1`; lines 230, 241, 289, 300, 403, 414) | The prediction of `buf[t]` uses `buf[t-1-j]`, `j = 0..m-1`. | `spr_coef_paz` (Numerical Recipes `memcof`) fits `x_n ≈ Σ_{k=1..m} d_k x_{n-k}`, and `ar_f-1` makes `ar_f[j] = d_{j+1}`. ObsPy's loop therefore multiplies `d_1` by the predicted sample itself. On an AR(2) process the corrected residual variance equals the innovation variance; ObsPy's indexing gives about twice that. On random synthetics the picks are about as accurate either way, so the change rests on the model, not on accuracy. `legacy_obspy` keeps ObsPy's indexing. | `ar::tests::prediction_error_is_the_innovation`; `test_ar_aic_legacy_matches_obspy` |
| ar_pick | `arpicker.c`, `aic_mini = 0.` (lines 248, 307, 421) | The criterion minimum starts at +inf. | ObsPy accepts only negative criteria `-ln f² - ln b²`, that is, only `f·b > 1`. Acceptance therefore depends on the scale of the data: the C picker fails on clean unit-amplitude data. The 1e6 rescaling added in `trigger.py` for obspy#2252 masks this. `legacy_obspy` keeps the gate. | `ar::tests::picks_p_and_s` (both modes); `test_ar_aic_legacy_matches_obspy` |
| ar_pick | `trigger.py`, `ar_pick`, `if data_max < 100: a *= 1e6 / data_max` | The vertical, and the horizontals together, are scaled by a power of two to unit amplitude. `legacy_obspy` uses ObsPy's scaling. | Without the sign gate no rescaling is needed for acceptance. Scaling to unit amplitude keeps the cubed data within range. | `ar::tests::degenerate_data`; `test_ar_aic_legacy_matches_obspy` (amplitudes 1e-2 to 1e4) |
| ar_pick | `trigger.py`, `ar_pick`, `detrend` | A component within 1e-13 of its largest sample of its least-squares line is zeros once detrended, in legacy mode too. | The rounding that the detrend leaves of a straight line of float64 samples is scaled to unit amplitude, and gave picks. A line rounded to whole counts or to float32 is further from a line than that, and can have picks, as in ObsPy. | `ar::tests::a_line_has_no_picks`, `an_event_on_a_large_constant_keeps_its_picks` |
| ar_pick | `arpicker.c:367-368`, S search `buf_sta[i-nlta]` with `i` from `i5+nlta` down to `i4` | Indices below 0 are skipped. | When the P pick `i4 < nlta_s`, the reads are negative. An AddressSanitizer build reports a heap-buffer-overflow at `arpicker.c:368` for a P at sample 150 with `lta_s` = 400 samples. | `ar::tests::never_panics` (proptest) |
| ar_pick | `arpicker.c`, return value | No pick is reported as `None` (-1 in the bindings). | ObsPy returns a negative P time on failure. | `ar::tests::degenerate_data` |
| ar_pick | `arpicker.c`, `spr_bp_fast_bworth` | Requires `0 < freqmin < freqmax < Nyquist`. | Corners outside that range give an unstable filter. | `ar::tests::validation`; `test_invalid_input_raises_value_error` |
| ar_pick | `arpicker.c` | f64 instead of f32. | Precision. The P and S picks equal ObsPy's on 20 of 20 synthetics; the test allows 1 sample. | `test_ar_aic_legacy_matches_obspy` |
| aic_simple | `aic_simple.c` | Same definition, computed with Welford sums. | Prevents cancellation. Agrees to 1e-10. | `test_aic_matches_obspy` |

AIC refinement (`onset::refine`, Maeda 1985) has no ObsPy counterpart. It cuts a window around a pick and moves the pick to the first sample after the AIC minimum, searching only finite values in `k ∈ [1, len-3]`.

## First-motion polarity

`polarity` implements the Bayesian first-motion method of Pugh, White & Christie (2016), GJI 206(1), 275–291, doi:10.1093/gji/ggw146, from the paper's equations. No code of any implementation was used and there is no oracle; the tests check closed forms and properties instead. The method is the subject of US patent 11,035,967.

| # | Paper location | Choice | Reason | Test |
|---|---|---|---|---|
| 1 | eqs. 10–14 (integral over the onset time) | The trace is linear between samples, so `pol · Δ` is constant on each step and the integral is an exact sum of normal masses (via `erfc`) over steps, out to ±10 σ_τ. Flat steps take the direction of the next change. The sum is normalized by the mass within ±10 σ_τ. | Exact rather than a quadrature; normalizing makes `p_up + p_down = 1` (eqs. 15–16) exactly. | `polarity::tests::eq_8_in_one_run`, `eqs_9_14_over_two_runs`, `flat_stretches_take_the_next_turning_point` |
| 2 | eq. 8, σ_mes | The noise standard deviation (ddof 0) of the `noise_length` of samples before the onset-time window. A constant noise window gives `σ = 0` (certainty wherever the trace changes); one that does not fit before the pick gives a `NoNoise` status. | The paper takes σ_mes from the noise before the pick. | `polarity::tests::statuses_and_errors`, `flat_stretches_take_the_next_turning_point` |
| 3 | eq. 18 (shifted pick-time pdf) | The onset time is centred `pick_offset` σ_τ after the pick, default 0. | `refine()` picks the first sample of the signal, FilterPicker the last one before it. With 1, a pick on the first sample of a wave above 10 Hz gets the polarity of the second swing. Of the picks of three pickers on 12,800 sharp arrivals of 3 to 25 Hz, refined and as they are, 1,908 of 31,435 polarities are wrong with 1, and 71 of 39,653 with 0. | `polarity::tests::statuses_and_errors` (offset), `tests/pick/test_pick_polarity.py::test_picks_of_high_frequencies` |
| 4 | eq. 17 | `min_probability` defaults to 0.7; a pick is decided when its probability is at least that and greater than the other. | The paper leaves the threshold open; 0.7 decides most clear picks with no wrong ones above SNR 20 on the synthetic tests. | `tests/pick/test_pick_polarity.py::test_true_first_motions_of_a_known_mechanism` |
| 5 | (none) | Data are scaled by a power of two before measuring. | `Δ / σ` is scale-invariant; scaling keeps huge and tiny data finite. | `polarity::tests::huge_and_tiny_data_are_scaled` |
| 6 | (none) | `method="sign"`: FilterPicker's rule (difference 6 above) on the raw trace over `window_length` after the pick. | A cheap alternative without probabilities; `first_motion` is shared with FilterPicker. | `polarity::tests::sign_of_clear_onsets`, `first_motion_rule` |
| 7 | (none) | A pick after the first motion is measured as any other. | The method assumes that the first motion follows the pick. After it, the next turning point is that of a later swing, with a probability of some 0.9. A rule that finds such picks needs three numbers of its own and gives up right polarities of zero-phase filtered records; `refine()` moves the picks to their onsets. | `tests/pick/test_pick_polarity.py::test_refine_late_picks_first` |

## Not ported

- ObsPy's `energy_ratio` and `modified_energy_ratio`.
- ObsPy's `coincidence_trigger`: the pick tables go to an associator instead.
- The plotting helpers of both originals.
