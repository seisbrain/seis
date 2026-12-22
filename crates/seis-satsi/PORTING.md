# Porting notes: pySATSI 0.2.6

The source is pySATSI 0.2.6 by Robert Skoumal, Jeanne Hardebeck and Andrew Michael (U.S. Geological Survey; PyPI `pysatsi==0.2.6`, sdist SHA-256 `1443d3da3dab598a65e7b60a4d04a6f8699d03fa6b98026004ffe52bf4097d0e`; <https://code.usgs.gov/esc/pySATSI>, commit `7405c769`). Its `LICENSE.md` puts it in the public domain in the United States and under CC0 1.0 worldwide, unless otherwise noted; no file read here notes otherwise. It is not vendored: the tests run it from an environment of its own.

What was ported, and from where:

| Here | From |
|---|---|
| `stress.rs`: the normal equations of Michael's (1984) inversion, one group, no damping | `functions/stress.py`, `slickenside` |
| `driver.rs`: the bootstrap, the iterations over the nodal planes, the rank of the confidence level, the mean of an axis | `functions/bootmech.py`, `compute_boot`, `randomize_mech`, `avguncert_azimuth_plunge`, `uncert` |
| `planes.rs`, `probability`: the update of the probability of a plane | `functions/bootmech.py`, `compute_boot` |
| `planes.rs`, `instability` | Vavryčuk (2014), equation 16, not pySATSI's `fault_instability` |
| `stress.rs`, `shmax_azimuth` | Lund and Townend (2007), equation 11, not pySATSI's `calc_shmax` |

The origin of two routines of pySATSI wasn't clear from the release, `mech_noise` and `fault_instability`, so they weren't used: the first is left out and the second is written from the paper. `functions/knee.py` (the choice of the damping) was not opened, and `gridding.py`, `plotting.py` and `checkerboard.py` were not needed. STRESSINVERSE and ILSI were not used.

Everything not listed here matches the original within the tolerances of `tests/oracle_tests/test_satsi.py` (its module docstring states and justifies them).

## Deliberate differences

| # | Original (file, routine) | seis | Why | Test |
|---|---|---|---|---|
| 1 | `bootmech.py`, `uncert`: the uncertainty of `phi` is Student's t interval of the *mean* of the bootstrap samples | The distance from the mean that holds `confidence_level` % of the samples, by the rank that pySATSI uses for the axes | The interval of the mean goes to zero as samples are added, whatever the data: 0.006 for the 500 samples of pySATSI's example `0D`, where the samples lie within 0.13 | oracle `test_the_bootstrap`; `tests/satsi/test_satsi_arrays.py::test_the_samples_and_their_averages` |
| 2 | `bootmech.py`, `avguncert_azimuth_plunge`: the uncertainty of an axis is the difference in azimuth, and that in plunge, between the mean and the one sample at the rank of the confidence level | The angle between the mean and that sample | The two differences depend on which way that one sample lies, and the azimuth of a steep axis means little; the angle is the cone that holds the samples | oracle `test_the_bootstrap` |
| 3 | `bootmech.py`, `compute_boot`: each iteration takes the samples, then updates the probabilities, so the stress returned is that before the last update, and `niterations=1` leaves the stress as it was | The samples are drawn again after every update: the stress is that of the probabilities returned | The two parts of the result belong together. pySATSI's `k + 1` iterations give the stress of seis's `k` | oracle `test_the_bootstrap` |
| 4 | `bootmech.py`, `compute_boot`: the first sample always has the planes as given | On the more probable planes (those given, where both are equally so) | After an iteration, the planes given are no longer the best guess | `tests/truth.rs::iterations_find_the_fault_planes` |
| 5 | `stress.py`, `slickenside`, case `mech_misfit`: the misfit angles of the planes given, in the stress of the first sample | Of the more probable planes, in the mean of the samples' tensors (`tensor`), which is also the stress whose instability is taken, as in pySATSI | The misfit of the stress and the planes returned. Without a bootstrap the two are the same | oracle `test_the_mechanisms_as_given`; `tests/truth.rs::iterations_find_the_fault_planes` |
| 6 | `pySATSI.py`, line 146, with `stress.py`, `slickenside`: the misfit angles are computed after a sort by group that does not keep the order of equal values, and written beside the mechanisms in their old order. With more than 16 mechanisms, `misfit_angle` is mostly that of another mechanism | Each beside its own mechanism | The published output of pySATSI's example `0D` has the same 100 angles as seis, but 3 of them at the same mechanism | oracle `test_the_mechanisms_as_given`; `tests/satsi/test_satsi_arrays.py::test_the_example_of_pysatsi` |
| 7 | `bootmech.py`, `compute_boot`: with `instability_weight = 1`, two planes of equal instability give NaN (0 / 0) | A probability of 0.5 | The limit from both sides | `planes.rs::weights` |
| 8 | `fun.py`, `calc_shmax` and `avg_von_mises`: the SHmax of a sample is from 315 through 0 to 135 degrees, and the samples are averaged as vectors at those angles | The mean of the vectors at twice the angle, from 0 to 180 degrees | SHmax has no sense: where the samples lie on both sides of 135 degrees, half of them are at 315, and pySATSI's mean can point anywhere: 0.3 degrees from that of seis for an SHmax of 45, 31 for one of 135, with an uncertainty of 10 | oracle `test_shmax`; `tests/satsi/test_satsi_calibration.py` |
| 9 | `stress.py`: the normal equations solved by LSMR to a relative tolerance of 1e-6 | Solved by the eigenvectors of the 5 by 5 matrix, to rounding, with five orthogonal tensors as unknowns; where a bootstrap sample leaves it singular, the smallest tensor (pySATSI: the smallest five elements, which depends on the coordinates), and none where the slips cancel out | Exact; the condition number does not depend on the coordinates and shows whether the mechanisms determine a stress | oracle `test_the_mechanisms_as_given`; `stress.rs::one_plane_does_not_determine_a_stress`; `tests/truth.rs::samples_whose_slips_cancel_are_left_out` |
| 10 | Mechanisms that determine no stress (fewer than three different ones, or slips that cancel out, whose solution is rounding error) give some stress; alike ones are not marked | An error, and a `condition_number` with a warning above 2.8 | The numbers mean nothing, and nothing in the result says so | `tests/truth.rs::too_few_or_equal_mechanisms_are_an_error`, `slips_that_cancel_are_an_error`; `tests/satsi/test_satsi_calibration.py` |
| 11 | numpy's random generator with a fixed seed | `seis_core::rng::Rng::for_stream(seed, r)` for sample `r`, the same stream in every iteration | The same results for any number of threads, and iterations that differ by the probabilities alone | `tests/truth.rs::threads_change_nothing_and_the_seed_does` |
| 12 | Results rounded to 1 decimal (angles) and 6 (tensor, `phi`) | Not rounded | Rounding is for the display | |
| 13 | 30 bootstrap samples by default (`nboot`, which counts the mechanisms as given) | 1000, and the mechanisms as given (`n_bootstrap`) | pySATSI's manual asks for more than 1000 for uncertainties; they take milliseconds here | |

## Not ported

- The grid in space and time, its damping and the choice of the damping: planned as a function of its own.
- `mech_uncertainty` and the plane uncertainties of the mechanism file (`mech_noise`): the noise added to each sample. The bootstrap already carries the errors of the mechanisms, as they are in the scatter it resamples (with errors of 10 degrees, the 95 % uncertainties of the axes hold the truth in 90 to 99 % of the groups: `docs/about/satsi.qmd`).
- `iteration_weight` and `convergence_threshold` as keywords: they only steer the iterations. The crate has both, at pySATSI's defaults (0.5 and 1 %).
- `final_instability` (the last two iterations with weights of 1): the same choice as rounding the probabilities returned.
- `randomize_nodalplane=False` is `fault_plane_probability=1`; `randomize_events=False` (planes drawn anew for the same mechanisms) leaves out the errors of the mechanisms.
- `mech_rms`, the RMS rotation of the mechanisms from their average. It would be the obvious mark of mechanisms that are too alike, but the condition number separates them better: faults of two families that suit the stress differ from their average by 25 to 30 degrees and determine it well, while faults about one or two planes can differ by 40 and do not.
- `Aphi` and `tau_mag`, the plots, the checkerboard tests, and pySATSI's own files: `pandas.read_csv` reads its mechanisms for `stress_tensor_arrays`.
