### Changed

- dv/v: `side` is `"both"` by default, each side of zero lag that the waveforms have. It was `"causal"`, so calls without `side` give other numbers for correlations; `side="causal"` gives the former ones.
- Velocity changes (dv/v) have a package of their own, `seis.dvv`, with the four functions `stretching`, `mwcs`, `wcc` and `dtw`. What each needs and the few options are in their signatures, and the other parameters go in `settings={...}`; `dvv.SETTINGS` has their defaults ([table](../docs/user_guide/dvv.qmd#settings)). What to write:

  | Before | Now |
  |---|---|
  | `wf.stretching`, `wf.mwcs`, `wf.wcc`, `wf.dtw` | the same names in `seis.dvv` |
  | `n_stretch`, `window_step`, `smoothing_half_window`, `min_coherence`, `max_delay_error`, `fit_intercept`, `b` | the same names in `settings` |
  | `zero_lag="center"` | a patch of lags, as `Patch.correlate()` gives it; else half the length of the record, `(npts - 1) / (2 * sampling_rate)` (s) |
  | no `zero_lag` for records with dates | `zero_lag=0.0` |
  | the delay of each window, from `mwcs_arrays` and `wcc_arrays` | `lag_window` for early and for late lags apart ([how](../docs/user_guide/dvv.qmd#see-whether-a-value-is-good)) |
  | `DVV_STATUS`, `DVV_DEFAULTS` | `dvv.STATUS`; the signatures and `dvv.SETTINGS` |
- dv/v: errors in place of silent choices. Waveforms with dates and no `zero_lag`, which was taken as 0, so that correlations read from files had wrong values; no current waveform with the rate, samples and lags of the reference, which gave a table of missing values; none at all; and a reference of missing samples.
- dv/v: `dvv_error` is missing where a waveform is the reference itself. It was 0, or one sample for `dtw`.
- `examples.make_dvv_pair` gives correlations at lags on both sides of zero, always. For a coda take one side, `reference.select(lag_time=(0, None))`.
- `wf.stack` calls the length of a period and the time between two `window_length` and `window_step`, as other functions do. They were `length` and `step`.
- `seis.surface`: the options that few need are `settings`, and the others are called as in the other programs. `surface.SETTINGS` has the defaults ([table](../docs/user_guide/surface.qmd#settings)). What to write:

  | Before | Now |
  |---|---|
  | `spherical`, `alpha`, `min_wavelengths`, `source_phase`, `max_iterations` | the same names in `settings` |
  | `start=(period, velocity)` of `measure_dispersion` | `guide=(period, velocity)`, as in `pick_dispersion`, which takes one point without a list too |
  | `min_velocity=a, max_velocity=b` | `velocities=(a, b)` |
  | `min_wavelength=a, max_wavelength=b` | `wavelengths=(a, b)` |
  | `distance` and `origin_time` for records of an earthquake | `catalog={"events": table}` with one row, and `stations` |
  | `mode=1` of `pick_dispersion` | `surface.pick_dispersion(...).assign(mode=1)` |
  | `wave` and `velocity_type` of `pick_dispersion` | what the image states, else `rayleigh` and `phase`; `assign` for others |
  | `DEFAULTS` | the signatures and `SETTINGS` |
- `surface.measure_dispersion` takes the noise from after the wave alone, not from the louder side of it. `snr` and the part of `uncertainty` that comes from it change (by 1 % at most for most correlations), and so do the periods that are left out for `min_snr`.
- `surface.measure_dispersion`: `min_snr` always holds. A period whose record ends too soon after the wave to tell the noise has no velocity, where it had one with an `snr` of NaN; take records and lags to the distance over the least velocity plus 14 periods, or `min_snr=0` for the former rows. A warning names the records that hold the waves of no event, which were left out without a word.
- `surface.pick_dispersion` warns of another curve anywhere in the image that is at least half as high. It took only one of nearly the same frequencies, and so said nothing when the strongest was a higher mode over a wider band.
- `surface.measure_dispersion`: errors for no waveforms at all, for correlations of channels with themselves only, which gave an empty table, for `wave=None`, and for `source_phase` without `velocity_model`, which had no effect. One warning says how many periods have no velocity and why, where there were up to three.

### Removed

- dv/v: `stretching_arrays`, `mwcs_arrays`, `wcc_arrays`, `dtw_arrays` and `DVV_LIMITS`; and the correction for a clock that drifts, from the times of the samples. Bring the records to one clock first, with `Patch.interpolate()`.
- `surface.LIMITS`, and the attrs `spherical` and `vp_rule` of the results, which were what the call had said.
