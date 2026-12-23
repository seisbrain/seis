# Porting notes: SPECFEM2D

A port of the elastic part of SPECFEM2D 8.1.0 (commit `dc4b65367c46b957b3a82609944ef10159f58f93`, GPL-3.0-or-later, <https://github.com/SPECFEM/specfem2d>). The notice is kept in `src/lib.rs` and `LICENSE-SPECFEM2D`.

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
| Mass matrix, with half a step of the edges | `invert_mass_matrix.F90` | `solver.rs` (`Solver::new`) |
| Newmark's scheme | `update_displacement_Newmark.F90`, `iterate_time.F90` | `solver.rs` (`Field`) |
| Motion at receivers | `compute_interpolated_dva.f90`, `write_seismograms.F90` | `run.rs` (`reads`) |

Everything not in the list below agrees with the original to rounding: 1e-14 to 1.2e-13 of the largest value (`oracle::test_quantities`, `test_sources`, `test_bent_elements`, `test_edges`, `test_a_top_that_absorbs_and_is_not_flat`, `test_sh_waves`).

## Not ported

Poroelastic and anisotropic media, axisymmetric sections, absorbing layers (PML), periodic edges, initial wavefields, moving sources, its other time functions (the first derivative of a Gaussian, Dirac, ocean acoustics, burst, sine, Ormsby and those from a file; `source()` takes samples instead), adjoint runs and kernels, noise, the other time schemes, MPI and graphics cards, elements of 9 nodes, meshes from files, and pictures.

Not opened, because their comments name Numerical Recipes: `attenuation_compute_param.c`, `createnum_fast.f90` and `sort_array_coordinates.F90`. Points are numbered here by the row and column of their element, so nothing is sorted.

## Deviations

1. **The sign of the pulse.** `prepare_source_time_function.f90` multiplies the Ricker wavelet by −1, and `setup_sources_receivers.F90` turns the sign of forces to make up for it, but not that of moment tensors. So the peak of an explosion's Ricker wavelet, at time 0, pulls inwards there, and the smaller lobes before and after it push out. Here a time function multiplies the force or moment as given: the peak pushes out, and the first motion, from the lobe before it, is inwards. Tests: `tests/specfem2d/test_specfem2d_physics.py::test_p_sv_waves`; the reference wrapper gives the original amplitudes of the other sign.
2. **Gaussian and step.** The original's Gaussian is -exp(-(πft)²) / (2π²f²), and its step -(1 + erf(1.628 · 0.6 f t)) / 2. Here they are exp(-(πft)²), with a peak of 1 whatever the frequency, and (1 + erf(πft)) / 2, whose rate is that Gaussian's shape, so that one rule gives the highest frequency of all three. Test: `tests/specfem2d/test_specfem2d_api.py::test_samples_are_as_good_as_a_name`.
3. **Moment tensors make SH waves too.** The original stops ("cannot have moment tensor source in SH (membrane) waves calculation"). Here the parts xy and yz act on the motion across the section as xx, xz and zz do in it. The original offers nothing to compare with; they agree with pairs of forces. Tests: `tests/motion.rs::a_moment_is_a_pair_of_forces`, `tests/specfem2d/test_specfem2d_physics.py::test_a_moment_tensor_is_pairs_of_forces`.
4. **Moment tensors in bent elements.** `compute_arrays_source.f90` interpolates the derivatives of the local coordinates from the points of the element to the source. They are quotients of polynomials, so that is not exact unless the element is a parallelogram. Here they are computed at the source. The motion differs by 1e-5 in elements whose corners are moved by a fifth of their size, and not at all if the source is on a point of the element. Tests: `oracle::test_a_moment_anywhere_in_a_bent_element`, `oracle::test_bent_elements`.
5. **Sides are vertical and the bottom is flat.** The original takes any outline. Only the top may be uneven, also where it absorbs. Test: `src/mesh.rs::tests::bad_meshes_are_errors`.
6. **Double precision.** The original computes in single precision unless configured otherwise; the tests compare with one built in double. Tests: all of `oracle`, whose tolerance of 1e-12 single precision would miss by far.
7. **Order of the sums.** Elements are computed in strips of columns, the even ones and then the odd ones, so that no two threads add to one point and the results are the same bits for any number of threads. In the original they depend on the partition of the mesh. Test: `tests/motion.rs::the_same_bits_for_any_number_of_threads`.
8. **Very small accelerations are 0.** Ahead of a wave they fall quickly and reach the range where processors are slow. Those below 1e-150 are set to 0; the original flushes such numbers in the processor (`force_ftz.c`). Test: `src/solver.rs::tests::nothing_is_too_small_for_normal_arithmetic`.
9. **The time step respects slanted elements.** The original warns by the distance of neighbouring points. In an element with slanted sides that is more than its width, and the step can be too long without a warning. Here it is measured across the element (the least singular value of its Jacobian). In a rectangle both are the same. Tests: `src/mesh.rs::tests::a_slanted_element_is_as_thin_as_it_is_high`, `tests/specfem2d/test_specfem2d_physics.py::test_slanted_elements_get_shorter_steps`.
10. **Errors.** A folded element, a source or receiver outside the mesh, a time step above half the time in which a P wave crosses two points (every shape of an element is stable up to 0.57 of it), a mesh that is upside down or runs from right to left, and a motion that grows without bound (1000 times what the forces give the points they act on) are typed errors. The original moves a point outside the mesh to the nearest place in it. Tests: `tests/motion.rs::bad_input_is_an_error`, `the_first_bad_probe_is_named`, `the_longest_step_is_stable`, `a_motion_without_bound_is_an_error`, `src/solver.rs::tests::no_shape_of_an_element_needs_a_shorter_step`.

One approximation of the original is kept on purpose. Where an absorbing edge is slanted, Stacey's traction couples the motion along x and z. `compute_stacey_elastic.f90` and `invert_mass_matrix.F90` add the half step of that part to the mass of both components as if they moved alike, so its sign depends on which way the edge slopes. A model that is its own mirror image then gives records that are not: 0.9 % apart under a roof with slopes of 45 degrees (a section 200 m wide, in elements of 50 m), and equal to rounding with a free top. `section()` makes no such edges; meshes from arrays can have them at the top.
