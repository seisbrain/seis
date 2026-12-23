# Porting notes: SPECFEM2D

A port of the elastic, viscoelastic and acoustic parts of SPECFEM2D 8.1.0 (commit `dc4b65367c46b957b3a82609944ef10159f58f93`, GPL-3.0-or-later, <https://github.com/SPECFEM/specfem2d>). The notice is kept in `src/lib.rs` and `LICENSE-SPECFEM2D`.

Test names are relative to `crates/seis-specfem2d` (`src/...::tests::name`, `tests/motion.rs::name`) or to the repository root (`tests/...`). `oracle` is `tests/oracle_tests/test_specfem2d.py`.

## What comes from where

| Part | Original (`src/specfem2D` unless said) | Here |
| --- | --- | --- |
| Points, weights and polynomials of an element | `src/shared/gll_library.f90`, `lagrange_poly.f90` | `gll.rs`, by Newton's method instead of Jacobi polynomials' recursions |
| Shape of an element with 4 nodes | `src/shared/define_shape_functions.f90`, `recompute_jacobian.f90` | `mesh.rs` (`map`) |
| Where a point is in the mesh | `locate_source.F90`, `locate_receivers.F90` | `mesh.rs` (`locate`) |
| Sources | `setup_sources_receivers.F90`, `compute_arrays_source.f90`, `compute_add_sources_viscoelastic.f90` | `run.rs` (`pushes`) |
| Forces of elastic elements, P-SV and SH | `compute_forces_viscoelastic.F90` | `solver.rs` (`solid_body`, `across_body`) |
| Absorbing edges | `compute_stacey_elastic.f90` | `solver.rs` (`Solver::new`, `step`) |
| Fluids, and their contact with solids | `compute_forces_viscoacoustic.f90`, `compute_stacey_acoustic.f90`, `compute_coupling_acoustic_el.f90`, `compute_add_sources_acoustic.f90`, `enforce_acoustic_free_surface.f90`, `get_coupling_edges.f90` | `solver.rs` (`fluid_body`, `Contact`, `step`) |
| Attenuation | `attenuation_model.f90`, `prepare_attenuation.f90`, `compute_attenuation_viscoelastic.f90`, `compute_attenuation_viscoacoustic.f90` | `attenuation.rs`, `solver.rs` (`Memory`, `Moduli`) |
| Mass matrix, with half a step of the edges | `invert_mass_matrix.F90` | `solver.rs` (`Solver::new`) |
| Newmark's scheme | `update_displacement_Newmark.F90`, `iterate_time.F90` | `solver.rs` (`Field`) |
| Motion at receivers | `compute_interpolated_dva.f90`, `write_seismograms.F90` | `run.rs` (`reads`) |

Everything not in the list below agrees with the original to rounding: 1e-14 to 1.2e-13 of the largest value (`oracle::test_quantities`, `test_sources`, `test_bent_elements`, `test_edges`, `test_a_top_that_absorbs_and_is_not_flat`, `test_sh_waves`, `test_water_over_rock`, `test_pressure`, `test_an_uneven_sea_floor`, `test_attenuation_in_rock`).

## Not ported

Poroelastic and anisotropic media, axisymmetric sections, absorbing layers (PML), periodic edges, initial wavefields, moving sources, its other time functions (the first derivative of a Gaussian, Dirac, ocean acoustics, burst, sine, Ormsby and those from a file; `source()` takes any function instead), adjoint runs and kernels, noise, the other time schemes, MPI and graphics cards, elements of 9 nodes, meshes from files, and pictures.

Not opened, because their comments name Numerical Recipes: `attenuation_compute_param.c`, `createnum_fast.f90` and `sort_array_coordinates.F90`, and in `attenuation_model.f90` the solution of the least-squares problem, which is written anew (`attenuation.rs`, `least_squares`). SolvOpt, the original's other way to fit, was not opened either and is not ported. Points are numbered here by the row and column of their element, so nothing is sorted.

## Deviations

1. **The sign of the pulse.** `prepare_source_time_function.f90` multiplies the Ricker wavelet by −1, and `setup_sources_receivers.F90` turns the sign of forces to make up for it, but not that of moment tensors. Here a time function multiplies the force or moment as given. Tests: `tests/specfem2d/test_specfem2d_physics.py::test_p_sv_waves`; the reference wrapper gives the original amplitudes of the other sign.
2. **Gaussian and step.** The original's Gaussian is -exp(-(πft)²) / (2π²f²), and its step -(1 + erf(1.628 · 0.6 f t)) / 2. Here they are exp(-(πft)²), with a peak of 1 whatever the frequency, and (1 + erf(πft)) / 2, whose rate is that Gaussian's shape, so that one rule gives the highest frequency of all three. Test: `tests/specfem2d/test_specfem2d_api.py::test_a_function_is_as_good_as_a_name`.
3. **Moment tensors make SH waves too.** The original stops ("cannot have moment tensor source in SH (membrane) waves calculation"). Here the parts xy and yz act on the motion across the section as xx, xz and zz do in it. The original offers nothing to compare with; they agree with pairs of forces. Tests: `tests/motion.rs::a_moment_is_a_pair_of_forces`, `tests/specfem2d/test_specfem2d_physics.py::test_a_moment_tensor_is_pairs_of_forces`.
4. **Moment tensors in bent elements.** `compute_arrays_source.f90` interpolates the derivatives of the local coordinates from the points of the element to the source. They are quotients of polynomials, so that is not exact unless the element is a parallelogram. Here they are computed at the source. The motion of a fluid, a gradient, is read in the same two ways. Results differ by 1e-5 (in fluids up to 1e-4) in elements whose corners are moved by an eighth of their size, and not at all if the source is on a point of the element. Tests: `oracle::test_a_moment_anywhere_in_a_bent_element`, `oracle::test_bent_elements`, `oracle::test_an_uneven_sea_floor`.
5. **The mesh is seis's own.** Nothing of the original's mesher is ported. Columns are upright, the outer sides are vertical and the bottom is flat; the original takes any outline. Rows follow the surface and the layers, and bodies are bent into them (`src/seis/simulate/specfem2d/_mesh.py`). The original runs on the same corners in the comparisons. Tests: `src/mesh.rs::tests::bad_meshes_are_errors`, `oracle::test_topography_basin_and_tunnel`, `tests/specfem2d/test_specfem2d_physics.py` (slope, cavity and inclusion).
6. **Double precision.** The original computes in single precision unless configured otherwise; the tests compare with one built in double. Tests: all of `oracle`, whose tolerance of 1e-12 single precision would miss by far.
7. **Order of the sums.** Elements are computed in strips of columns, the even ones and then the odd ones, so that no two threads add to one point and the results are the same bits for any number of threads. In the original they depend on the partition of the mesh. Test: `tests/motion.rs::the_same_bits_for_any_number_of_threads`.
8. **Very small accelerations are 0.** Ahead of a wave they fall quickly and reach the range where processors are slow. Those below 1e-150 are set to 0; the original flushes such numbers in the processor (`force_ftz.c`). Test: `src/solver.rs::tests::nothing_is_too_small_for_normal_arithmetic`.
9. **The time step respects slanted elements.** The original warns by the distance of neighbouring points. In an element with slanted sides that is more than its width, and the step can be too long without a warning. Here it is measured across the element (the least singular value of its Jacobian). In a rectangle both are the same. Tests: `src/mesh.rs::tests::a_slanted_element_is_as_thin_as_it_is_high`, `tests/specfem2d/test_specfem2d_physics.py::test_slanted_elements_get_shorter_steps`.
10. **Errors.** A folded element, a source or receiver outside the mesh, a time step above the time in which a P wave crosses two points, and a motion that grows without bound (1000 times what the forces give the points they act on) are typed errors. The original moves a point outside the mesh to the nearest place in it. Tests: `tests/motion.rs::bad_input_is_an_error`, `the_first_bad_probe_is_named`, `a_run_that_grows_without_bound_stops`.
11. **Attenuation in fluids.** The original relaxes the volume change of a whole point after dividing by a mass, and its error falls with the time step. Here each element relaxes its own integral of the volume change, and what its contacts and absorbing edges let through, as solids do; the error falls with the square of the step. The difference between the two halves with the step. A source in a fluid with attenuation acts on the modulus of an instant change. Tests: `oracle::test_attenuation_in_water`, `tests/specfem2d/test_specfem2d_physics.py::test_pressure_in_water`.
12. **SH waves with attenuation** are an addition; the original stops. Tests: `tests/specfem2d/test_specfem2d_physics.py::test_attenuation_of_sh_waves`, `oracle::test_the_original_has_no_attenuation_of_sh_waves`.
13. **Quality factors are those of P and S waves,** not of the bulk and shear moduli, and `qp` may not be so high that the bulk modulus would gain energy. The velocities hold at a frequency of the user's choice; the original has that as an option. Tests: `src/attenuation.rs::tests::quality_factors_of_the_waves`, `tests/specfem2d/test_specfem2d_api.py::test_quality_factors`.
