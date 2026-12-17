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

- `bessj.f`, `bessj0.f`, `bessj1.f`, `four1.f`: Numerical Recipes routines, not free software and never read. Bessel functions come from the `libm` crate (J0, J1, Jn, with upward recurrence where it is stable) and the FFT from `realfft`. They agree with QSEIS's output to its four printed digits (`tests/oracle_tests/test_qseis.py`).
- The receiver-site structure (QSEIS's second model for the receiver site), the path filter (`lpath`), partial solutions (direct waves only, free-surface multiples only), the seismometer response (poles and zeros), user wavelets and the impulse wavelet: `seis.greens` stores the step response of the full wave field, and instrument responses and source time functions are applied when synthetics are made.
- QSMULTIS (synthetics for a given moment tensor) and the volume-change (`tv`) and pressure outputs: the store keeps the basis traces and combines them itself.
- Input and output files (`qsgetinp`'s parser, `skip_comments.f`, the trace files): the rewrite takes arrays.
- Fixed array limits (`qsglobal.h`): replaced by `LIMITS` (`MAX_SAMPLES`, `MAX_SPECTRUM_VALUES`, `MAX_BESSEL_VALUES`, `MAX_WAVENUMBER_SCAN`, `MAX_SUBLAYERS`), checked before allocating, with typed errors.

## Deviations

Each entry gives the original location, the change, the reason and the tests that show it.

1. **Zero phase.** `qsfftinv.f` QSFFTINV convolves with a causal wavelet starting at time zero and integrates the impulse response with a running sum that reaches half a sample past each sample, so its step responses lag by half the wavelet plus half a sample. The rewrite starts each run's window (`t_start`) later by `(τ − dt)/2`, τ the wavelet duration, so the wavelet is centred on time zero and the step is centred at the arrival (the contract of `seis.greens`: band-limited, zero phase). Otherwise the samples are QSEIS's. Tests: `tests::whole_space_basis` (against the closed-form whole-space solution, Aki & Richards 4.23 and 4.29); `tests/oracle_tests/test_qseis.py` runs the original with the shifted start and compares the samples.

2. **The basis convention.** QSEIS writes its own components (explosion, strike-slip, dip-slip, CLVD, vertical and horizontal force; Z down). The rewrite returns the 15 basis traces of `seis.greens` (Z up, R away, T clockwise; NED moment tensor), by the sign and factor table `fftinv::BASIS` (for example `ZSS = −tz_ss`, `ZDD = −2 tz_cl`, `RVF = −tr_fz`). Tests: `tests::whole_space_basis` (signs and amplitudes of all 15 against the closed form); the oracle test applies the same table to QSEIS's files.

3. **Static displacement and maximum frequency.** QSEIS reports neither. The rewrite gives each block a `max_frequency`, the frequency below which QSEIS's wavelet attenuates by less than 2 % (`MAX_FREQUENCY_TAU / τ`, `MAX_FREQUENCY_TAU` = 0.1768; Python's `max_frequency=` sets τ from it), and reports each trace's last sample as `static`, the step response after the window. Tests: `tests::max_frequency_tau_is_the_two_percent_point`, `tests::static_is_the_last_sample_and_t0_follows_the_reduction`.

4. **Model cut-off with source and receiver at one depth.** `qsgetinp.f` (after `qslayer`) cuts the model below the deepest layer whose reflection arrives in the window, scanning layers below the deeper of source and receiver. When both are at one depth the direct wave runs horizontally and the scan can find nothing, leaving `lcut` unset. The rewrite keeps their layer (`lcut = ls` when `ls == lzr`) before scanning. Test: the `same-depth` case of `tests/oracle_tests/test_qseis.py` (identical to the original where it runs).

5. **Inputs are checked, not adjusted.** `qsgetinp.f` replaces out-of-range inputs: a wavenumber sampling factor below 1 by 1, an aliasing suppression factor outside (0, 1) by e⁻¹ (with a printed warning), and a negative source depth by 0. The rewrite raises `QseisError::Invalid` (Python `ValueError`) naming the parameter, so a store never holds results of settings other than its parameters. Tests: `tests::invalid_parameters`, `tests::invalid_requests`, `tests::invalid_models`, and `tests/greens/test_greens_qseis.py::test_bad_inputs_raise_value_error`.

6. **Receivers inside a fluid are refused.** `qsgetinp.f` zeroes all outputs ("for marine seismic") when the layers above and below the receiver are both fluid, and otherwise computes displacement in the fluid. Displacement in a fluid is not validated by either, so the rewrite refuses a receiver with fluid below it (a receiver at the sea floor, the top of a solid, is fine). Tests: `tests::a_fluid_layer_and_gradients`; the `seafloor` case of the oracle test.

7. **A fluid's qs may be 0, and Q may be infinite.** QSEIS reads Q as given; an infinite Q (no attenuation) would divide by zero in the gradients of `qssublay.f`. The rewrite allows `inf`, guards the Q gradients, and allows qs = 0 only in a fluid, where it is unused. Tests: `tests::whole_space_basis` (infinite Q), `tests::invalid_models`.

8. **Wavenumber scan limit.** The full-wave scan of `qswvint.f` loops until the integrand decays. The rewrite stops after `MAX_WAVENUMBER_SCAN` samples with `QseisError::Failed` instead of running unbounded. Test: `tests::invalid_requests`.

9. **Parallel.** QSEIS loops over frequencies sequentially. The rewrite computes frequencies and traces in parallel (`rayon`); each frequency's sums run in QSEIS's order, so results do not depend on the thread count. Tests: `tests::thread_count_does_not_change_results`, `properties::finite_and_deterministic`, `tests/greens/test_greens_qseis.py::test_thread_count_does_not_change_results`.

## Tolerances

QSEIS prints four significant digits (`E12.4`), so the oracle test compares within 1e-3 of each trace's peak (observed below 5e-4). Against the whole-space closed form the rewrite agrees within 4% of each trace's peak, the bound of QSEIS's own approximations: images of the source at the distance 2π/dk (suppressed in the test by `wavenumber_sampling=40`), the Gaussian wavenumber taper of the full-wave integration (about 1.7% excess static displacement at 6.7 km), and band-limiting of a short wavelet near Nyquist.
