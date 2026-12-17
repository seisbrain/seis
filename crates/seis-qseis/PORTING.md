# Porting notes: QSEIS 2006a to Rust

The original is QSEIS 2006a by Rongjiang Wang (GFZ Potsdam; Fortran 77, GPL-3), in the Pyrocko project's distribution `fomosto-qseis` (commit 48f2b6bd7ae4f02ade89bb5d2e283ed2156d1208), vendored in `vendor/qseis` without its Numerical Recipes routines (see `vendor/README.md`). The method is Wang (1999), BSSA 89(3), 733–741: the reflectivity method with orthonormal propagators. The differential oracle is the unmodified `qseis` binary, run by `seis.test.reference.qseis`.

## What is ported

| Original (file: routine) | Rust |
|---|---|
| `qsgetinp.f`: model, source, receiver and window set-up, flat-earth transformation, model cut-off (`lcut`) | `model::Model`, `model::Structure::new`, `Structure::cut` |
| `qssublay.f`: QSSUBLAY | `model::sublayers` |
| `qslayer.f`: QSLAYER | `model::layers` |
| `qsqmodel.f`, `qssource.f`: QSQMODEL, QSSOURCE | `kernel::Medium` |
| `qswaveno.f`: QSWAVENO | `kernel::Waves` |
| `qskern.f`: QSKERN | `kernel::Kernel::solve` |
| `qspsv.f`, `qssh.f`, `qsmatrix0.f`, `qshksh.f`, `qsam2ve.f`, `qsve2am.f`, `caxcb.f`, `cmemcpy.f` | `kernel` (`psv`, `sh`, `matrix0`, `hksh`, `am2ve`, `ve2am`) |
| `cdgemp.f`: CDGEMP (Gauss elimination with full pivoting) | `kernel::cdgemp` |
| `qsbsj.f`: QSBSJ (Bessel tables, differential transforms) | `wvint::bessel` |
| `qswvint.f`: QSWVINT (wavenumber integration, slowness tapers, full-wave scan) | `wvint::integrate`, `wvint::scan`, `wvint::taper` |
| `qsfftinv.f`: QSFFTINV (time reduction, wavelet, inverse FFT, step response) | `fftinv::traces` |
| `qswavelet.f`, `wavelet.f`: QSWAVELET (squared half-sine) | `fftinv::wavelet` |
| `qsmain.f`: the frequency loop | `lib::run`, with `rayon` over frequencies and over traces |

## Not ported

- `bessj.f`, `bessj0.f`, `bessj1.f`, `four1.f`: Numerical Recipes routines, not free software and never read. Bessel functions come from the `libm` crate (J0, J1, Jn, with upward recurrence where it is stable) and the FFT from `realfft`. They agree with QSEIS's output to its four printed digits (`tests/oracle_tests/test_greens.py`).
- The receiver-site structure (QSEIS's second model for the receiver site), the path filter (`lpath`), partial solutions (direct waves only, free-surface multiples only), the seismometer response (poles and zeros), user wavelets and the impulse wavelet: `seis.greens` stores the step response of the full wave field, and instrument responses and source time functions are applied when synthetics are made.
- QSMULTIS (synthetics for a given moment tensor) and the volume-change (`tv`) and pressure outputs: the store keeps the basis traces and combines them itself.
- Input and output files (`qsgetinp`'s parser, `skip_comments.f`, the trace files): the rewrite takes arrays.
- Fixed array limits (`qsglobal.h`): replaced by `LIMITS` (`MAX_SAMPLES`, `MAX_SPECTRUM_VALUES`, `MAX_BESSEL_VALUES`, `MAX_WAVENUMBER_SCAN`, `MAX_SUBLAYERS`), checked before allocating, with typed errors.

## Deviations

Each entry gives the original location, the change, the reason and the tests that show it.

1. **Zero phase.** `qsfftinv.f` QSFFTINV convolves with a causal wavelet starting at time zero and integrates the impulse response with a running sum that reaches half a sample past each sample, so its step responses lag by half the wavelet plus half a sample. The rewrite starts each run's window (`t_start`) later by `(τ − dt)/2`, τ the wavelet duration, so the wavelet is centred on time zero and the step is centred at the arrival (the contract of `seis.greens`: band-limited, zero phase). Otherwise the samples are QSEIS's. Tests: `tests::whole_space_basis` (against the closed-form whole-space solution, Aki & Richards 4.23 and 4.29); `tests/oracle_tests/test_greens.py` runs the original with the shifted start and compares the samples.

2. **The basis convention.** QSEIS writes its own components (explosion, strike-slip, dip-slip, CLVD, vertical and horizontal force; Z down). The rewrite returns the 15 basis traces of `seis.greens` (Z up, R away, T clockwise; NED moment tensor), by the sign and factor table `fftinv::BASIS` (for example `ZSS = −tz_ss`, `ZDD = −2 tz_cl`, `RVF = −tr_fz`). Tests: `tests::whole_space_basis` (signs and amplitudes of all 15 against the closed form); the oracle test applies the same table to QSEIS's files.

3. **Static displacement and maximum frequency.** QSEIS reports neither. The rewrite gives each block a `max_frequency`, the frequency below which QSEIS's wavelet attenuates by less than 2 % (`MAX_FREQUENCY_TAU / τ`, `MAX_FREQUENCY_TAU` = 0.1768; Python's `max_frequency=` sets τ from it), and reports each trace's last sample as `static`, the step response after the window. Tests: `tests::max_frequency_tau_is_the_two_percent_point`, `tests::static_is_the_last_sample_and_t0_follows_the_reduction`.

4. **Model cut-off with source and receiver at one depth.** `qsgetinp.f` (after `qslayer`) cuts the model below the deepest layer whose reflection arrives in the window, scanning layers below the deeper of source and receiver. When both are at one depth the direct wave runs horizontally and the scan can find nothing, leaving `lcut` unset. The rewrite keeps their layer when that horizontal wave arrives within some trace's window, before scanning. Tests: the `same-depth` case of `tests/oracle_tests/test_greens.py` (identical to the original where it runs), `tests::windows_must_hold_the_first_arrival` (a short window raises).

5. **Inputs are checked, not adjusted.** `qsgetinp.f` replaces out-of-range inputs: a wavenumber sampling factor below 1 by 1, an aliasing suppression factor outside (0, 1) by e⁻¹ (with a printed warning), and a negative source depth by 0. The rewrite raises `QseisError::Invalid` (Python `ValueError`) naming the parameter, so a store never holds results of settings other than its parameters. Tests: `tests::invalid_parameters`, `tests::invalid_requests`, `tests::invalid_models`, and `tests/greens/test_greens_qseis.py::test_bad_inputs_raise_value_error`.

6. **Receivers inside a fluid are refused.** `qsgetinp.f` zeroes all outputs ("for marine seismic") when the layers above and below the receiver are both fluid, and otherwise computes displacement in the fluid. Displacement in a fluid is not validated by either, so the rewrite refuses a receiver with fluid below it (a receiver at the sea floor, the top of a solid, is fine). Tests: `tests::a_fluid_layer_and_gradients`; the `seafloor` case of the oracle test.

7. **A fluid's qs may be 0, and Q may be infinite.** QSEIS reads Q as given and interpolates it linearly in a gradient (`qssublay.f`), which an infinite Q (no attenuation) turns into NaN or into an elastic gradient. The rewrite allows `inf`: between finite values Q stays linear, as in QSEIS, and towards an infinite one 1/Q is linear. It allows qs = 0 only in a fluid, where it is unused. Tests: `tests::whole_space_basis` (infinite Q), `tests::quality_factors_from_and_to_infinity`, `tests::invalid_models`.

8. **Limits and failures.** The full-wave scan of `qswvint.f` loops until the integrand decays; the rewrite stops after `MAX_WAVENUMBER_SCAN` samples with `QseisError::Failed`. Outputs above `MAX_OUTPUT_VALUES` are refused before anything is allocated, and traces that come out non-finite (a window long after the origin with strong damping overflows the undamping) fail instead of returning NaN. Tests: `tests::invalid_requests`, `tests::far_and_large_requests`, `tests::overflowing_windows_fail`.

9. **Parallel.** QSEIS loops over frequencies sequentially. The rewrite computes frequencies and traces in parallel (`rayon`); each frequency's sums run in QSEIS's order, so results do not depend on the thread count. Tests: `tests::thread_count_does_not_change_results`, `properties::finite_and_deterministic`, `tests/greens/test_greens_qseis.py::test_thread_count_does_not_change_results`.

10. **The wavelet at complex frequencies.** `qsfftinv.f` multiplies the spectra, computed at the complex frequencies `f + i fi`, by the wavelet's spectrum at the real frequencies `f` (`qswavelet.f`). Once the damping `exp(2π fi t)` is undone, the traces are convolved with the wavelet weighted by `exp(2π |fi| s)` at its time `s`: amplitudes grow with the wavelet's length and the damping (a transverse force's static displacement in the whole space: 7 % too large with a 4-sample wavelet in a 100-sample window, 67 % with 40 samples, 167 % with 40 samples and `aliasing_suppression` 0.01). The rewrite evaluates the wavelet's spectrum, `exp(−iπx) sinc(x) / (1 − x²)` with `x = (f + i fi) τ`, at the complex frequencies, so the traces are convolved with exactly the wavelet (within 5 % in the same cases, the wavenumber approximations). `Params::legacy_qseis` restores QSEIS's wavelet; the oracle test uses it. Tests: `tests::long_wavelets_keep_the_static_displacement`, `tests::whole_space_basis`.

11. **Surface correction for surface receivers only.** As `qsgetinp.f`, `filter_surface_effects=2` with a receiver below the surface is refused, now before any work. Test: `tests::surface_correction_needs_surface_receivers`.

12. **Sublayer tops kept exactly.** `qslayer.f` rebuilds the interfaces by summing sublayer thicknesses, which can put a node's depth a rounding error away (2000.0000000000002 m after 14 sublayers), so a receiver at the node falls into a sliver of the layer above (for a sea-floor receiver, into the ocean). The rewrite keeps each sublayer's top as computed from its node. Test: `tests::a_receiver_at_a_gradient_sea_floor`.

13. **One window start per trace, and a start after P refused.** QSEIS starts each trace at `t_start + r / t_reduce`. `compute_with_starts` takes any start per trace (applied as QSEIS's time reduction, per distance), which `seis.greens.qseis.compute` uses to start every trace a fixed lead before its first P arrival. Since the step response is integrated from the window's start, a start after the P wave along the straight path (no earlier than the first arrival) raises. Flat-earth distances must be below half the circumference (the amplitude correction `sqrt(Δ / sin Δ)` is singular at the antipode). Tests: `tests::a_start_per_trace`, `tests::windows_must_hold_the_first_arrival`, `tests::far_and_large_requests`.

14. **Default wavenumber sampling 10.** QSEIS has no default (its example uses 1, common use 2.5). Its sum over wavenumbers repeats the source at twice the sampling factor times the largest distance, and the static field of a force decays slowly: at 2.5 the force traces at the largest distance err by up to 20 % against the whole-space solution, at 10 by about 3 %. The cost grows in proportion. Test: `tests::whole_space_basis` (with the default).

15. **Wavelets of at least 4 samples.** `qsgetinp.f` accepts any positive `wavelet_duration` (2 samples if not positive). A shorter wavelet than 4 samples does not vanish at the Nyquist frequency, where the spectra end, so the step responses ring there long after the arrivals: with 2 samples the last sample of an explosion's trace in a whole space is 8 % of its static displacement, with 3 samples 65 %. At 4 samples the wavelet's first zero is the Nyquist frequency. The rewrite requires `MIN_WAVELET_SAMPLES` = 4. Tests: `tests::invalid_parameters`, `tests/greens/test_greens_qseis.py::test_max_frequency_sets_the_wavelet_of_every_block`; the oracle's former 2-sample case runs at 4 (`strong-damping`).

## Tolerances

QSEIS prints four significant digits (`E12.4`), so the oracle test compares within 1e-3 of each trace's peak (observed below 5e-4). Against the whole-space closed form the rewrite agrees within 4 % of each trace's peak with the default wavenumber sampling and a 10-sample wavelet at 100 Hz, the bound of QSEIS's own approximations: images of the source at the distance 2π/dk, the Gaussian wavenumber taper of the full-wave integration (about 1.7 % excess static displacement at 6.7 km), and band-limiting of a short wavelet near Nyquist. The taper's width `r0 = max(c_max / (0.1 f_Nyquist), 1/(200 dk))` grows as the sampling coarsens; where source and receiver are at nearly one depth, nothing else damps the high wavenumbers, so the near and static field there is smoothed over `r0 / 2` (at 10 Hz in a 6 km/s medium, 6 km: a transverse force at 10 km at the source's depth is 60 % too large).
