# Porting notes: hspec96

This crate is a Rust port of the wavenumber integration of `hspec96` from Computer Programs in Seismology (Robert B. Herrmann; Herrmann, 2013, SRL 84, 1081-1088), with the parts of `hprep96` (model preparation, `xleng`) and `hpulse96` (synthesis of the step response) it needs. The source is the MIT-licensed copy at github.com/rbherrmann/ComputerProgramsSeismology (commit `4ab6aa02`, 2026-10-12, `NP330.Oct-12-2026.tgz`), vendored for the oracle under `vendor/cps`. The MIT notice is kept in `src/lib.rs` and `LICENSE-CPS`.

Test names are relative to `crates/seis-hspec96` (`src/...::tests::name` for unit tests, `tests/file.rs::name` for integration tests) or to the repository root (`tests/...` for Python tests).

## Map of the port

| Original (`VOLVI/src`) | Rust |
| --- | --- |
| `hspec96.f`: `insert`, `srclyr`, `velbnd`; `hprep96.f`: model reading, `estlen` | `model.rs`, `lib.rs` (`estimate_xleng`) |
| `hspec96.f`: `aten`, `var`, `dnka`, `hska`, `evalg`, `evalh`, `normc`, `cmult`, `rcmult`, `dmult`, `lmult`, `evlmat`, `scoef`, `rshof`, the kernels of `excit` | `kernel.rs` |
| `hspec96.f`: `wvlimit`, `setup`, `solu`, `intini`, `wvint`/`wwint` (the Bessel branch), `smmflp`, the frequency loop of `excit` | `integrate.rs` |
| `hpulse96.f`: the step source (`-STEP`), the inverse FFT, `t0` and the damping | `lib.rs` (`compute`) |

## Third-party code not ported

The files ported were read for code that is not Herrmann's before porting. Three routines are someone else's or textbook approximations, and none is ported:

1. **`hpulse96.f`, `zfour`:** "a slightly modified version of the original Brenner routine" (an FFT). The port uses the `realfft` crate. Test: `tests/oracle.rs` (all cases).
2. **`hspec96.f`, `hank` and the Bessel functions it calls:** Abramowitz and Stegun's polynomial approximations (9.4.1 to 9.4.6). The port computes J0 and J1 from their power series below x = 16 and from the Hankel asymptotic expansion (DLMF 10.17.3) above, accurate to about 1e-11, written from the mathematics (`bessel.rs`). Tests: `src/bessel.rs::tests::known_values`, `src/bessel.rs::tests::continuous_at_the_switch_and_wronskian_like_identity`.
3. **`hprep96.f`, `sort`:** a bubble sort of the distances; the port needs none.

No Numerical Recipes routine is used by these programs.

## Deviations

### Numerics

1. **Double precision throughout.** The original is single precision (`real`, `complex`), with a few double-precision accumulators. The port uses `f64` and `Complex64` everywhere and writes constants exactly (`2π`, `4π` instead of 8-digit literals). Against the original the traces agree to the single-precision level: within `5e-4` of each trace's peak (measured 1.2e-4, 1.4e-4 and 1.2e-5). Test: `tests/oracle.rs` (`crust_source_below_receiver`, `socal_receiver_below_source_automatic_xleng`, `whole_space`).

2. **Layer boundaries with a tolerance.** `insert` splits a layer at a source or receiver depth unless the depth equals a boundary exactly, comparing single-precision sums of thicknesses. The port treats a depth within `1e-9` (relative) of a boundary as on it, so that float64 sums do not create slivers of zero thickness. Tests: `src/model.rs::tests::insert_on_a_boundary_or_at_the_surface_keeps_the_layers`, `src/model.rs::tests::insert_inside_a_layer_splits_it`.

3. **Each depth pair in its own model.** `hspec96` inserts every source and receiver depth into one model and loops over the pairs. The port inserts only the pair's two depths into a copy of the model for each pair, which removes zero-thickness work for the others and lets pairs share nothing; with `legacy_hspec96` the average thickness `deep` of `wvlimit` is still taken from the model with every depth inserted (see item 8 for the default). The result is the same. Test: `tests/oracle.rs::crust_source_below_receiver` (two receiver and source layers in a three-layer model).

4. **First-arrival times written from the ray geometry.** `hprep96` finds the first arrival (`frstar`) for its default trace start and for `estlen`. The port computes the direct ray by bisection on the ray parameter and every head wave along the layer tops below and above the source (`traveltime.rs`); `xleng` then agrees with `hprep96`'s to 1e-4 (199290 m against the printed 199300 m). Tests: `src/traveltime.rs::tests::*`, `tests/oracle.rs::socal_receiver_below_source_automatic_xleng`.

### Improvements on by default (off with `legacy_hspec96 = true`)

5. **Static offset aliased from the following windows.** With the damping `alpha = alp / T`, the inverse FFT returns the sum over periods `u(t) + q u(t + T) + q² u(t + 2T) + ...`, `q = exp(-alp)`. `hpulse96` keeps that sum, so a step response that has not returned to zero carries `q S / (1 - q)` (about 8 % of its static displacement `S` with `alp = 2.5`) from the following windows, and its last sample is not its static value. The port assumes the trace has reached `S` by the end of the window, subtracts `q` times the last sample from the whole trace and reports the corrected last sample as `static`. Tests: `tests/wholespace.rs` (statics within 3 % of the closed form), `tests/greens/test_greens_hspec96.py::test_legacy_switch_changes_the_traces`.

6. **A taper on the top half of the band.** `hpulse96` cuts the spectrum at the highest frequency. The ringing of that cut before each arrival wraps to the end of the window, where the damping amplifies it by up to `exp(alp)` and spoils the static value and the last seconds of the trace. The port multiplies the spectrum by a half-cosine taper from half the highest frequency to the highest (`TAPER = 0.5`): the traces are flat to half of `max_frequency`. With a taper over the top 20 % of the band, statics were still off by up to 20 %. Tests: `tests/wholespace.rs`, `tests/greens/test_greens_hspec96.py::test_matches_the_whole_space`.

7. **`xleng` long enough for the damping.** `estlen` chooses the source spacing `L` so that the first image source (at `L - r`) arrives after the window. Its arrivals then fall in the next windows, which the damping attenuates only by `q` per window and which item 5 assumes static. The port adds three windows to the time the first image must clear (`IMAGE_WINDOWS`), so images are attenuated by `q³` or more. `xleng` given explicitly is used as given. Test: `tests/wholespace.rs` (statics converge).

8. **Wavenumber limits from the model and the nearest reflector.** `wvlimit` integrates to `5 / max(|z_s - z_r|, deep) + xfac ω / v_min`, with `deep` the average layer thickness of the model with every requested source and receiver depth inserted. Two consequences: each trace depends on the other depths requested (a store gains or loses about 1 % when a depth is added), and an interface nearer than `deep` is under-resolved (its reflection decays only as `exp(-k L)`, `L` the vertical length of the path by way of it). The port takes `deep` from the model's distinct layers alone (identical neighbours merged, no depths inserted) and caps it at the shortest such `L` of the pair over the interfaces and the reflecting boundaries. Splitting a layer into two identical ones then changes the traces by under 1e-8 of their peak, against about 1 % before. Test: `tests/properties.rs::splitting_a_layer_changes_nothing`.

9. **Wavenumbers capped at low frequency.** For a source and receiver at nearly the same depth `wvlimit` integrates to `5·2π f_max / v_min` at every frequency. At low frequency that is far beyond `|ω| / v_min`, where the compound matrices lose all precision (`γ = 2 (β k / ω)²` cancels in its square) and the sum becomes noise. The port caps the upper wavenumber at `1000 |ω| / v_min` (`KCAP`), still far into the evanescent range, where the asymptotic trend has been removed. Test: `tests/wholespace.rs::same_depth`.

### Interface

10. **Basis convention and units.** `hspec96` writes, in cm, the response to 1e20 dyne-cm (moment tensors) or 1e15 dyne (forces) for a model in km, km/s and g/cm³, in the order `ZDD RDD ZDS RDS TDS ZSS RSS TSS ZEX REX ZVF RVF ZHF RHF THF`. Its moment-tensor basis (Z up, R away from the source, T clockwise from R seen from above; Herrmann's Appendix B) is seis's. Its vertical force is downward and its `THF` is the response to a force along -T. The port converts on output: moment tensors times `1e-15` (m per N·m), forces times `1e-12` (m per N), and `ZVF`, `RVF` and `THF` negated (`Component::cps_index`). Tests: `tests/oracle.rs` (the conversion against the original), `tests/wholespace.rs` and `tests/greens/test_greens_hspec96.py::test_matches_the_whole_space` (every basis trace against the closed form, the sign test of the contract).

11. **Trace start.** `hprep96` starts each trace at `distance / VRED + TSHIFT` (`VRED = 0`: at `TSHIFT`). The port takes `reduction_velocity` (m/s; `inf` for the original's `VRED = 0`) and `time_shift`; with no `reduction_velocity` a trace starts `time_shift` after its first P arrival, by default 5 % of the trace length before it, because a band-limited trace needs a lead before its first arrival (item 6). Test: `tests/greens/test_greens_hspec96.py::test_store_blocks_and_manifest`.

12. **Depth frame.** Depths are in the frame of the model's `top` column (SI units) and must be at or below its first top, which is the free surface; the original's depths are below the top of its model. Test: `tests/greens/test_greens_hspec96.py::test_bad_inputs_raise`.

13. **Errors instead of stops, and limits.** Invalid models (fluid layers, non-increasing tops, non-positive values), parameters and requests return `Error` instead of stopping. Fixed array limits are gone; instead a request is refused when its output would exceed 2e9 values, a trace `MAX_SAMPLES` samples, the work `MAX_WORK` kernel evaluations and Bessel sums (a tiny velocity makes the wavenumber range enormous), or `alp` exceeds `MAX_ALP = 10` (the damping is undone by `exp(alp)`). Tests: `src/model.rs::tests::validate_refuses_bad_models`, `src/lib.rs::tests::params_validation`, `tests/properties.rs::bad_requests_are_refused`, `tests/greens/test_greens_hspec96.py::test_binding_refuses_bad_arrays_and_sizes`, `tests/greens/test_greens_hspec96.py::test_fuzz_binding`.

14. **Parallel over frequencies.** The frequency loop runs with rayon, each frequency with its own scratch, and the traces are synthesized in parallel; the sums run in the original's order within a frequency, so results do not depend on the thread count. Tests: `tests/properties.rs::thread_count_does_not_change_results`, `tests/greens/test_greens_hspec96.py::test_thread_count_does_not_change_results`.

### Not ported

Options of `hprep96` and `hspec96` outside the step-response basis are not ported: fluid layers, spherical-earth flattening, transverse isotropy (`tspec96`), the separation of wave types (`-NOUP` etc.), the Hankel-function integration for short distances, the phase-velocity window on the wavenumbers, Kjartansson's constant-Q operator, pressure and other outputs than displacement, and `hpulse96`'s other source pulses (the store applies source time functions at retrieval).

## Tolerances

- **Against the original:** `5e-4` of each trace's peak (a floor of 1e-3 of the largest trace at that distance for nodal traces), at the original's `xleng`, with `legacy_hspec96 = true`; the single-precision level of the original.
- **Against the whole space:** step responses within 3 % of the closed form between the arrivals and for the static value (`tests/wholespace.rs`, 41-sample means at 100 Hz); basis traces within 2 % of the largest trace of their source kind after two 1 s triangles at 50 Hz (`tests/greens/test_greens_hspec96.py`, measured 0.3 %, 0.8 % and 1.1 %). Slower sampling compares worse only because the whole space's mean over a sample moves an impulse by up to half a sample.
