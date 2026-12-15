# Porting notes: aseis-source

`aseis-source` computes earthquake source parameters and magnitudes: displacement spectra of P or S windows, Brune fits with whole-path attenuation, the derived source parameters, event averages, peak ground motion and Wood-Anderson local magnitudes. The spectral method follows SourceSpec 1.8 (Claudio Satriano, with Emanuela Matrullo and Agnes Chounet; CeCILL-2.1). It is implemented from the formulas below in Rust, not transliterated. Every quantity is in SI base units (m, s, Hz, m/s, kg/m³, N·m, J, Pa); the Python layer converts the velocity models (km, km/s) in one helper, `aseis.source._catalog.velocity_si`.

## Licences checked before reading code

| Package | Licence | Use |
|---|---|---|
| SourceSpec 1.8 | CeCILL-2.1 (GPL-compatible, art. 5.3.4) | read; the method and its choices; oracle in `tests/oracle_tests/test_source.py` |
| ObsPy 1.5.2 | LGPL-3.0 | read; Wood-Anderson PAZ and `simulate_seismometer`, `estimate_magnitude`; oracle in `tests/source/test_source_magnitudes.py` |
| gmprocess (USGS) | public domain | definitions of the horizontal combinations (larger, geometric mean, vector sum, RotD) |
| SciPy | BSD-3-Clause | `curve_fit` covariance convention |
| SeisComP | AGPL-3.0 | documentation only; no source read, copied or ported |
| Earthworm | unverified | not fetched |

## Formulas and references

| Quantity | Formula | Reference | Code |
|---|---|---|---|
| Moment magnitude | `Mw = (2/3)(log10 M0 − 9.1)`, M0 in N·m | IASPEI (2013), Standard practice for magnitude determination; Hanks & Kanamori (1979) | `model::moment_magnitude`, `seismic_moment` |
| Energy magnitude | `Me = (2/3)(log10 Er − 4.4)`, Er in J (Choy & Boatwright, 1995, write `(2/3) log10 Er − 2.9`, the same) | IASPEI (2013); Choy & Boatwright (1995) | `model::energy_magnitude` |
| Brune spectrum | `M0(f) = M0 / (1 + (f/fc)²) · exp(−π f t*)`, fitted in magnitude units `Mw − (2/3) log10(1 + (f/fc)²) − (2/3) π f t* log10 e` | Brune (1970); SourceSpec `spectral_model` | `model::brune_magnitude` |
| Moment coefficient | `4π (ρs ρr)^½ vs^(5/2) vr^(1/2) / (F R)` | Aki & Richards (2002, eq. 4.97); SourceSpec `_displacement_to_moment` | `model::moment_coefficient` |
| Geometric spreading | `r^n` (default n = 1); Boatwright: `r` within `r0`, then `r0 (r/r0)^γ(f)` with γ = 0.5 up to 0.2 Hz, `0.5 + 2 log10(5f)` up to 0.25 Hz, 0.7 above (as SourceSpec's `geom_spread_boatwright`) | Boatwright et al. (2002, eq. 8) | `model::Spreading` |
| Radiation pattern | Average 0.52 (P), 0.62 (S); double-couple coefficients of Aki & Richards (2002, eqs. 4.84–4.86) | Boore & Boatwright (1984) | `model::radiation_pattern` |
| Source radius | `a = k β / fc`, k = 0.3724 (S, Brune 1970) or 0.38 (P, Kaneko & Shearer 2014); Madariaga (1976): 0.21 (S), 0.32 (P) | Brune (1970); Madariaga (1976); Kaneko & Shearer (2014) | `model::source_radius` |
| Static stress drop | `Δσ = 7 M0 / (16 a³)` (Pa) | Eshelby (1957) | `model::static_stress_drop` |
| Quality factor | `Q = T / t*` | | `model::quality_factor` |
| Radiated energy | `Er = 8π C² ρr vr ∫ (2π f r U(f) exp(π f t*))² df` minus the same integral of the noise, `C = R̄ / (R F)`, times `1 + 15.6` (P) or `1 + 1/15.6` (S), divided by the finite-bandwidth ratio `R = (2/π)(atan(fmax/fc) − (fmax/fc)/(1 + (fmax/fc)²))` | Boatwright & Choy (1986); Boatwright et al. (2002, eq. 1); Lancieri et al. (2012, eqs. 3–5); Di Bona & Rovelli (1988, eq. 13); Ide & Beroza (2001, eq. 5) | `fit::fit_one`, `model::finite_bandwidth_correction` |
| Apparent stress | `σa = μ Er / M0`, `μ = ρ β²` | Wyss & Brune (1968) | `model::apparent_stress` |
| Event averages | weighted mean with weights `1/w²` (`w` the one-sigma width, in log10 for log-averaged parameters), outliers beyond `k` IQR from the quartiles left out | SourceSpec `ssp_summary_statistics` | `stats::summarize` |
| Wood-Anderson | poles `−6.283 ± 4.7124j`, one zero for velocity input, gain 2080 | Uhrhammer & Collins (1990); ObsPy `WOODANDERSON` | `local::wood_anderson_response` |
| Local magnitude | `ML = log10 A + a log10(r/100) + b (r − 100) + c` (A in mm, r hypocentral km): Hutton & Boore (1987) a = 1.110, b = 0.00189, c = 3.0 (default); Bakun & Joyner (1984) a = 1.0, b = 0.00301, c = 3.0 | Hutton & Boore (1987); Bakun & Joyner (1984); ObsPy `estimate_magnitude` | `local::local_magnitude` |
| Horizontal peaks | larger, geometric mean `√(p1 p2)`, vector sum `max √(x1² + x2²)`, RotD50/RotD100 over 0–179° in 1° steps | Boore et al. (2006); Boore (2010); gmprocess | `peaks::horizontal` |

## Deliberate differences from SourceSpec

| # | SourceSpec 1.8 (file, routine) | aseis-source | Reason | Test |
|---|---|---|---|---|
| 1 | `spectrum.py`, `signal_fft`: an even window drops its last sample for the FFT but takes its frequencies from `fftfreq(len(signal))`, so the frequency axis is scaled by N/(N−1) | every sample; frequencies `k/(N Δt)`; zero frequency and the Nyquist frequency of an even N left out | the original's axis is off by one sample's worth | `spectrum::tests::spectrum_of_a_gaussian_pulse`; equal for odd N in `tests/oracle_tests/test_source.py::test_spectra_match_sourcespec` |
| 2 | `ssp_build_spectra.py`, `_smooth_spectrum`: each spectrum's log grid starts at its own first frequency | one log grid for every spectrum, from `freq_min` in steps of `smooth_width / 5` decades; values more than one linear step outside a spectrum are NaN | spectra share one frequency axis (an xarray Dataset) | `test_spectra_match_sourcespec` (`freq_min` on a frequency of the spectrum, where both grids agree to 1e-9) |
| 3 | `ssp_process_traces.py`, `_define_signal_and_noise_windows`: windows clipped to the trace | windows zero-padded where they leave the trace; a row is refused (status 1) when more than a quarter of its signal or of its noise window is outside | a clipped window silently changes the spectral resolution | `spectrum::tests::failures_have_status`; `tests/source/test_source_spectra.py::test_missing_and_short_traces_warn` |
| 4 | `ssp_build_spectra.py`, `_cut_signal_noise`: with noise weighting a signal window longer than the noise window is truncated to it | the noise window is as long as the signal window and ends where the noise window ends (at most where a P window would start) | the signal window is the measurement; the noise only weights it | `tests/source/test_source_spectra.py::test_dataset_layout`, `test_windows` |
| 5 | theoretical P arrival where none is picked | without a P pick the noise window ends at the origin time | no travel-time model is needed | `test_windows` |
| 6 | `_build_H` combines components of one instrument with their own window lengths | members of a group use the shortest member's length (signal keeps its start, noise its end) | the root of the summed squares needs one frequency axis | `spectrum::tests::failures_have_status` (status 4) |
| 7 | `ssp_inversion.py`, `_curve_fit`: TNC (`scipy.optimize.minimize`) | an 80×80 grid search over (log fc, t*) with the closed-form Mw, then a projected Levenberg–Marquardt in (Mw, ln fc, t*); covariance `(JᵀWJ)⁻¹ Σwr²/(n−3)` as `curve_fit` without `absolute_sigma` | deterministic and dependency-free; the grid avoids TNC's local minima | `tests/oracle_tests/test_source.py::test_fit_matches_sourcespec_tnc` (Mw within 0.001, fc 0.5%, t* 5e-4 s, misfit at least as small); `fit::tests::errors_follow_curve_fit` |
| 8 | `_spec_inversion`: Mw bounds `Mw_0_min·(1 − v)`, `Mw_0_max·(1 + v)` | `min − |min| v`, `max + |max| v` | the original's interval is empty for negative magnitudes | `fit::tests::start_bounds_hold_negative_magnitudes` |
| 9 | stress drop and apparent stress in MPa | Pa | SI units throughout | `tests/source/test_source_fit.py::test_fits_recover_the_truth` |
| 10 | `ssp_radiated_energy.py`, `radiated_energy_and_apparent_stress`: upper apparent-stress uncertainty `σa + σa_max` | the interval from the moment's interval only | the original adds the value to the width | `test_fits_recover_the_truth` |
| 11 | `_spectral_integral`: a sum over the linear frequencies of the smoothed spectrum | the trapezoid integral on the common log grid | the spectra are kept on the log grid only | `fit::tests::spectra_fits_recover_the_source_and_its_energy`; `test_radiated_energy_matches_the_brune_closed_form` (within 8% of the closed form) |
| 12 | per-station Me averaged | event Me from the averaged energy | Me is a function of Er; averaging Er in log10 is the same as averaging Me, except for the uncertainty | `test_source_parameters_average_the_stations` |
| 13 | spectra and fits that fail are dropped with log messages | failed spectra dropped with one warning; failed fits kept with a `status` code and one warning | callers see why | `test_failed_fits_warn_and_keep_their_rows` |
| 14 | `ssp_util.py`, `smooth`: (none; matched) | the end padding repeats the last value as the original does | | `spectrum::tests::hann_smooth_keeps_constants_and_lines` |
| 15 | station-specific radiation patterns from a focal mechanism, `rho` from a model | average radiation pattern; one density | not in v0.1.0 (future work); `radiation_pattern()` is exposed | |
| 16 | `ssp_local_magnitude.py`: window from an envelope trigger after P, Bakun & Joyner by default, ObsPy `simulate` with its defaults | window from the S pick (else P) less `signal_pre_time` for `ml_window_length`; Hutton & Boore by default; simulation without taper, mean removal or PITSA detrend | one window rule for every station; the caller tapers if needed | `test_local_magnitudes_of_the_synthetic_catalog`; `test_wood_anderson_matches_obspy` |
| 17 | `ssp_process_traces.py`, `_define_signal_and_noise_windows`: a P window ends at `S − pre + min(pre, (S − P)/2)` | the P window ends at the S pick (at most `window_length` after its start) | with S less than twice the pre-pick time after P, the original window ends before the P arrival; both agree otherwise | `tests/source/test_source_spectra.py::test_windows` |
| 18 | `ssp_data_types.py`, `_set_fc_min_max`: given fc bounds are widened (with a log warning) to include the starting fc | given bounds hold; a missing one is a decade from the start | a caller's bounds are a constraint; the original silently returns an fc outside them | `fit::tests::explicit_corner_frequency_bounds_hold` |
| 19 | `ssp_inversion.py`, `_spec_inversion`: the starting values come from the first maxima of the weight, which equal weights (the fallback for a noise window of zeros) do not have | equal weights start as uniform weighting does (fc from the middle frequency) | a noise-free record is fitted rather than refused | `fit::tests::equal_noise_weights_start_as_uniform_ones` |
| 20 | `ssp_build_spectra.py`, `_build_spectrum`: Boatwright spreading applied before smoothing | spreading applied to the smoothed spectra in the fit | the spectra are kept independent of the geometry; the two agree wherever γ(f) is constant over the smoothing window, so they differ only at frequencies within half a smoothing width of 0.2–0.25 Hz (never with the default `freq_min` of 0.5 Hz and `smooth_width` of 0.2 decades) | `model::tests` (spreading); not compared below 0.4 Hz |
| 21 | `ssp_summary_statistics.py`: event averages over the fits of every instrument; counts are of fits | the same averages; the magnitudes' `station_count` and `n_stations` count distinct stations (`<name>_count` still counts fits) | a station with two instruments is one station in a catalog | `tests/source/test_source_fit.py::test_source_parameters_average_the_stations` |
| 22 | catalog output (not compared with SourceSpec) | station magnitudes per fit (`Mw`, `Me`, on the instrument's band and instrument code) and per Wood-Anderson amplitude (`ML`, referring to its `AML` amplitude); each magnitude's contributions carry the fit's or channel's weight in the average (0 for an outlier) and its residual | the weights reproduce the event value as a weighted mean of the station magnitudes | `tests/source/test_source_fit.py::test_station_magnitudes_round_trip`, `test_spectral_magnitudes`; `tests/source/test_source_magnitudes.py::test_local_magnitudes_of_the_synthetic_catalog` |

## Not included (future work)

Teleseismic magnitudes (mb, Ms, mB, Mwp), duration magnitude, moment-tensor inversion, station-specific radiation patterns from focal mechanisms, attenuation models other than a constant t* per spectrum, a finite-bandwidth correction of the radiated energy below `energy_freq_min` (SourceSpec, too, corrects above the band only), the Richter (1935) `−log A0` table, and station corrections.

## Fixed limits removed

None of SourceSpec's limits are fixed arrays; the size limits of a call (`LIMITS`) only refuse inputs that cannot fit in memory: 2²⁴ windows, 2²⁶ samples per window, 2¹⁶ grid frequencies, 2²⁶ values (spectra times frequencies) per output matrix, 2²⁸ samples per Wood-Anderson trace.
