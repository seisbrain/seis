# Porting notes: surface-wave dispersion

This crate computes what `srfdis96`, `srfdrr96` and `srfdrl96` of Computer Programs in Seismology compute (Robert B. Herrmann; Herrmann, 2013, SRL 84, 1081-1088). It is a port in part only. The equations of the waves in a layer are translated from the Fortran. How the modes are found and how the derivatives are taken are written from published methods, because the originals' ways miss modes and lose digits. The source is the MIT-licensed copy at github.com/rbherrmann/ComputerProgramsSeismology (commit `4ab6aa02`, 2026-10-12, `NP330.Oct-12-2026.tgz`), vendored for the oracle under `vendor/cps`. The MIT notice is kept in `src/lib.rs` and `LICENSE-CPS`.

Test names are relative to `crates/seis-surface` (`src/...::tests::name`, `tests/theory.rs::name`) or to the repository root (`tests/...`).

## What comes from where

| Part | Source | Rust |
| --- | --- | --- |
| Rayleigh waves in a layer, in water and in the half-space: Dunkin's compound matrix (Dunkin, 1965) | `srfdis96.f`: `dltar4`, `var`, `dnka`, `normc` | `layers.rs` (`Rayleigh`) |
| Love waves: Haskell's matrix (Haskell, 1953) | `srfdis96.f`: `dltar1` | `layers.rs` (`Love`) |
| A sphere as flat layers (Schwab and Knopoff, 1972; Biswas, 1972) | `srfdis96.f`: `sphere`; `srfdrr96.f`: `sprayl`; `srfdrl96.f`: `splove` | `flatten.rs` |
| The number of modes slower than a velocity | Wittrick and Williams (1971) | `layers.rs` (`count`, `negatives`) |
| The search for a mode | written for seis, over that number; the root by Brent's method (`seis_core::brent`, which `seis-taup` had) | `modes.rs` |
| Phase-velocity derivatives, by differentiating the period equation | Novotný (1970) for Love waves, Cercato (2007) for Rayleigh waves | `partials.rs`, `jet.rs` |
| Group velocities and their derivatives | the same derivatives, carried along the dispersion curve (Rodi and others, 1975, give the group velocity's derivatives in terms of the phase velocity's) | `partials.rs` |

## Not ported

1. **`srfdis96.f`, `nevill`:** the root refinement. The file calls it a hybrid of Neville's iteration and halving and doesn't say where it is from, so it was not translated. Brent's method takes its place. Test: `tests/theory.rs::love_waves_of_a_layer_over_a_half_space` and the other closed equations.
2. **`srfdis96.f`, `getsol`, `gtsolh` and the loop over modes:** the search in steps of velocity. Counting takes its place; see item 1 of the deviations.
3. **`srfdrr96.f` and `srfdrl96.f`, the eigenfunctions and their energy integrals:** the period equation is differentiated in their place.
4. **The control files, and what `surf96` alone needs:** the programs talk through binary files (`tmpsrfi.*`), which the reference wrapper `seis.test.reference.surface` writes and reads. Inverting dispersion curves (`surf96`) and measuring them (`sacmft96`) are not part of this crate.

The other files of the archive were not opened. `srfinv96.f`, which `surf96` runs, holds Lawson and Hanson's code, which seis doesn't use.

## Deviations

1. **No mode is missed, and each has its own number.** `srfdis96` raises the velocity in steps (`ddc`, 0.005 km/s in `surf96`) until the period equation changes its sign. Two modes within one step change it twice, so both are missed, and what is returned under the next numbers are other modes. The port counts the modes slower than a velocity: mode `n` is where the count passes `n`.

   The About page ([docs/about/surface.qmd](../../docs/about/surface.qmd), "Differences from the originals") has an example: Love waves in a crust with two equal slow layers, where `srfdis96` gives the third mode as the fundamental.

   It also misses a mode within a step of the half-space's S velocity, as a mode is near its longest period. Tests: `src/modes.rs::tests::the_count_is_that_of_a_fine_scan`, `tests/theory.rs::modes_are_those_of_finite_elements`, `tests/oracle_tests/test_surface.py::test_modes_that_the_original_misses`, `tests/theory.rs::close_modes_are_both_found`.
2. **A mode is slower than the S waves of the half-space.** `srfdis96` searches up to the fastest S velocity of any layer, so with a layer faster than the half-space it can return a root of a wave that leaks downward. The port returns NaN there, and where a mode's velocity rounds to that of the half-space. Tests: `tests/theory.rs::modes_need_a_faster_half_space`, `tests/theory.rs::a_mode_as_fast_as_the_half_space_is_none`.
3. **A mode missing at one period.** `srfdis96` ends a mode at the first period (in the order given) that it finds no root at, and gives nothing for it at the periods after. The port treats each period alone, and takes periods in any order. Test: `tests/surface/test_surface_api.py::test_dispersion_has_a_row_for_each_velocity`.
4. **Double precision and exact derivatives.** The originals read and write single precision and refine a root to a few parts in 1e7. The port finds it to the last digits. They average the group velocity over two periods 1 % apart and take its derivatives from the difference between those periods; the port computes both at the period itself. Tests: `tests/theory.rs::derivatives_are_those_of_differences`, `tests/oracle_tests/test_surface.py`.
5. **Derivatives to the thickness on a sphere.** A thicker layer moves the layers below it down, so they flatten differently. The port's derivatives count that; the originals' (`sprayl`, `splove`) leave it out. In flat layers the two agree. Test: `tests/theory.rs::derivatives_are_those_of_differences`.
6. **The matrix of a layer keeps its digits.** The elements of `dnka` are sums of terms in γ⁴ (γ = 2β²/c²) that all but cancel where the wave is slower than the layer's S waves, as over soft sediments. With an S velocity contrast of 100 the port in the original's form found some modes to only four digits. The same elements are now written with the two differences that cancel worked out on paper. Every mode is then good to 1e-10 at any contrast tried, up to 10,000. The same holds for a layer that is far thinner than a wavelength: some elements are then smaller than the rounding of the others, and the count, which needs their signs, was wrong below 1e-7 of a wavelength. Tests: `src/modes.rs::tests::the_count_is_that_of_a_fine_scan`, `src/layers.rs::tests::the_matrix_is_that_of_the_original`, `tests/theory.rs::a_thin_layer_changes_little`.
7. **Derivatives to the density** are given; the originals compute and don't write them.
8. **Errors in place of stops.** Models and periods are checked, with the layer or period named: water below the first layer, a `vs` not below `vp`, a period so short that the model is more than 10,000 half wavelengths thick. The limit of 200 layers and 512 periods is gone. Test: `tests/theory.rs::bad_input_is_named`.

The attenuation of the model file changes nothing in these three programs, and isn't taken here.

## The count

Cut each layer into pieces thinner than half a vertical wavelength of its S waves. The stiffness that the layers under an interface and the one over it show there is a symmetric 2×2 matrix (one number for Love waves). The number of its negative eigenvalues, summed over the interfaces and the surface, is the number of modes slower than the velocity at which they were computed. The compound matrices already hold what these signs need. Water adds the modes it has over a rigid bottom.

Where the group velocity of a mode is negative (about one in 500 of the random models below, with strong contrasts), the count falls there. The mode then has more than one velocity at a period, and the port returns one at which the count rises past its number.

Checked with random models of up to 8 layers of 1 m to 200 km in any order, some under water, at periods from 0.01 to 100 s, up to 300 half wavelengths thick. In the first check a fifth of the layers are thinner still, down to 1e-10 m:

- Against 4000 velocities per model. The parity of the count must agree with the sign of the period equation at each, and wherever two or more modes lie between neighbours the interval is halved until they part. S velocities go from 5 m/s to 5 km/s (`the_count_is_that_of_a_fine_scan`; 256 models in the test, 20,000 in a longer run, none wrong).
- Against the number of negative pivots of a finite-element model of the same layers, which shares nothing with the crate. It covers up to 7 layers, S velocities from 50 m/s to 5 km/s, periods from 0.03 s and modes slower than 0.97 of the half-space's S waves, and leaves out models with more than 60 modes (`modes_are_those_of_finite_elements`; 128 models in the test, 20,000 in a longer run, none wrong).

No class of models had to be refused for a wrong count. A period is refused only where the model is more than 10,000 half wavelengths thick, for the time it would take, or more than 1e5 radians of its slowest wave, for the derivatives of the group velocity: they are second derivatives of the period equation, whose terms grow with the square of the thickness in radians and cancel. The error, relative to the largest derivative, of half-spaces cut into 2 to 6 random layers, 400 for each number: at most 4e-8 at 1000 wavelengths and 9e-6 at the limit (16,000 wavelengths) with vp/vs from 1.4 to 6, and 9e-6 and 4e-2 with vp/vs from 1.005 to 1.4; the velocities and the derivatives of the phase velocity are good to 1e-8 there (`tests/theory.rs::a_thick_model_is_refused_before_its_derivatives_are_wrong`).

## Agreement with the originals

Four models (a crust, one with a slow layer, an ocean, soft sediments), Rayleigh and Love waves, three modes, flat and spherical (`tests/oracle_tests/test_surface.py`):

| | Tolerance | Measured | Why |
| --- | --- | --- | --- |
| phase velocity | 3e-6 | 1.3e-6 | `srfdis96` stops at a bracket of 1e-6 and returns its last trial |
| its derivatives | 5e-4 of the largest | 3.7e-4, most below 1e-4 | the integrals are taken at that velocity |
| group velocity | 2e-4 | 1.5e-4, most below 1e-5 | the same, averaged over two periods |
| its derivatives | 1e-2 of the largest | 9e-3 | a difference over 1 % in period |
| phase velocity, against disba 0.7.0 | 3e-6 | 1e-6 | disba searches as `srfdis96` does |

Periods within 3 % of a mode's longest are left out: there `srfdis96` can miss the mode (item 1).

The group velocity's derivatives are compared only where two runs of the originals agree with each other to 1e-2. They don't at 1 of 26 modes and periods of the sediments (the original's value jumps by 11 % when the period moves by 1e-4) and at 3 of 14 of Love waves in the ocean, for the thickness. There the originals' own group velocities, computed for a layer 200 m thicker and thinner, agree with seis to 1.3e-3 and not with the derivative that `srfdrl96` writes, which is 2 to 4 % off (`test_where_the_originals_disagree_with_themselves`).
