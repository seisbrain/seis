# Porting notes: ObsPy's TauP to Rust

The original is `obspy.taup` of ObsPy 1.5.2 (LGPL-3.0), itself a port of the Java TauP Toolkit (Crotwell, Owens and Ritsema, 1999; LGPL), with the method of Buland and Chapman (1983). The rewrite follows ObsPy's Python and C (`src/inner_tau_loops.c`) line by line, consulting TauP Java 2.1.1 where ObsPy and Java differ. The oracles are ObsPy itself (installed with the tests) and the TauP Java outputs that ObsPy ships as test data.

## What is ported

| Original (file: routine) | Rust |
|---|---|
| `velocity_model.py`: `VelocityModel.read_nd_file`, `read_tvel_file` | `velocity::parse_nd`, `velocity::parse_tvel` (to a `Profile`), bound as `seis._seis.taup.parse_nd`/`parse_tvel` and read by `seis.taup.io` |
| `velocity_model.py`: `VelocityModel` (`validate`, `fix_discontinuity_depths`, `layer_number_above`/`below`, `evaluate_above`/`below`), `velocity_layer.py` | `velocity::VelocityModel`, `velocity::VelocityLayer` |
| `slowness_layer.py`: `create_from_vlayer`, `bullen_radial_slowness`, `bullen_depth_for`, `evaluate_at_bullen`; `inner_tau_loops.c`: `bullen_radial_slowness_inner_loop` | `slowness::from_velocity_layer`, `bullen_radial`, `bullen_depth_for`, `evaluate_at_bullen` |
| `slowness_model.py`: `SlownessModel` (critical points, coarse sampling, `ray_param_inc_check`, `depth_inc_check`, `distance_check`, `add_slowness`, `split_layer`, `_fix_other_layers`, `layer_time_dist`, `approx_distance`, `validate`) | `slowness::SlownessModel` |
| `tau_branch.py`: `TauBranch` (`create_branch`, `calc_time_dist`, `insert`, `difference`, `shift_branch`); `inner_tau_loops.c`: `tau_branch_calc_time_dist_inner_loop` | `branch::TauBranch` |
| `tau_model.py`: `TauModel` (`calc_tau_inc_from`, `depth_correct`, `split_branch`, `find_branch`) | `model::TauModel` |
| `taup_create.py`: `TauPCreate` (the sampling parameters of `_DEFAULT_VALUES`) | `slowness::Sampling`, `travel::Model::from_profile` |
| `seismic_phase.py`: `SeismicPhase` (`parse_name`, `add_to_branch`, `phase_conversion`, `sum_branches`, `calc_time`, `refine_arrival`, `shoot_ray`, `linear_interp_arrival`, `calc_takeoff_angle`, `calc_incident_angle`, `create_purist_name`), `leg_puller`; `inner_tau_loops.c`: `seismic_phase_calc_time_inner_loop` | `phase::SeismicPhase`, `phase::tokenize` |
| `scipy.optimize.brentq` (the C `brentq` that `refine_arrival` calls) | `brent::brentq` |
| `utils.py`: `parse_phase_list`, `split_ttp_phase_names` (`ttp`, `tts`, `ttbasic`, `ttall` ...) | `travel::phase_names` |
| `taup_time.py`: `TauPTime`; `tau.py`: `TauPyModel.get_travel_times` | `travel::travel_times` (many queries in parallel, one corrected model per source and receiver depth, cached), `travel::first_arrivals` (the earliest arrival of a list of phases on a distance by depth grid) |
| `tau.py`: `TauPyModel`, `Arrivals`, `Arrival` | `seis.taup.compat` (Python, on `seis._seis.taup`) |

numpy's arithmetic is reproduced where it changes results: `numpy.sum`'s pairwise summation (`util::np_sum`), `numpy.minimum`/`maximum` and Python's `min`/`max` with NaN, the element views of structured arrays that `add_slowness` writes through, and the over- and underflow traps of `np.errstate(all="raise")` in `evaluate_at_bullen`. With them travel times of the bundled models agree with ObsPy's to 6e-12 s on x86-64 (the comparisons are of arrivals: travel times, ray parameters, angles and purist distances, not of the models' arrays).

## Bundled models

`iasp91.tvel`, `ak135.tvel` and `prem.nd` are ObsPy's model files (`obspy/taup/data`), compiled into the crate (`include_str!`) and built on first use, which takes about 25 ms per model, once per process. Shipping built models (ObsPy's `.npz` files are about 150 kB each) would need a file format and a loader to keep equal to the build, for no gain a user would notice.

## Out of scope

- Ray paths and pierce points (`get_ray_paths`, `get_pierce_points`, `calc_path`, `calc_pierce`): not ported yet. They would follow `calc_pierce_from_arrival` and `calc_path_from_arrival` on the same `SeismicPhase`; `seis.taup.compat` raises `NotImplementedError` for them.
- Planet flattening (ellipticity corrections), ObsPy's `.npz` model cache and `taup_create`'s file output, `ray_param_tol` other than ObsPy's 0.1 in the compat class (the Rust routine takes any).
- The other model files ObsPy ships (`1066a`, `1066b`, `ak135f_no_mud`, `herrin`, `jb`, `pwdk`, `sp6`): they read as files (`.nd`, `.tvel`) but are not bundled.

## Deviations

Each entry gives the original location, the change, the reason and the tests that show it. Everything else agrees with ObsPy within the tolerances of `tests/taup/test_taup_reference.py` (time 1e-7 s, ray parameter 1e-8 relative, angles 1e-6 degrees, purist distance 1e-12 rad; the observed differences are about 1e-12 s, from the order of floating-point operations).

1. **`P'` and `S'` are read as `PKP` and `SKS`.** `seismic_phase.py` `leg_puller` refuses `'` (`ValueError: Invalid phase name`), although TauP Java and the IASPEI phase list name `P'P'` and `S'S'`. The rewrite replaces `P'` by `PKP` and `S'` by `SKS` before reading the legs, and keeps the name asked for as the phase name. Tests: `phase::tests::tokenizes_like_obspy`, `tests/travel.rs::p_prime_p_prime_is_pkppkp`, `tests/taup/test_taup_api.py`.

2. **A depth just below a boundary at the surface is split there.** `slowness_model.py` `split_layer` moves the sample of the layer above when the depth is within 1e-6 km of a layer's top, reading `layer_num - 1`; at layer 0 that index is -1, the last layer of the model, and the result is corrupt (`SlownessModelError: No layer contains this depth` for a source or receiver at 1e-9 km). The rewrite moves samples only when the neighbouring layer exists (above or below) and otherwise splits the layer. Test: `tests/travel.rs::obspy_failures_are_handled`.

3. **`evaluate_at_bullen` falls back to linear interpolation when the power law overflows before its denominator is computed.** In `slowness_layer.py` `evaluate_at_bullen` a `FloatingPointError` in the first line of the power law (the slowness ratio at the centre, where the bottom slowness is 0) leaves `a_denominator` unassigned, and the fallback test `math.isinf(a_denominator)` raises `UnboundLocalError` (a receiver 1 m above the centre). The rewrite computes the denominator first and takes the linear fallback whenever the layer is thin, the denominator is infinite or the bottom slowness is 0, as the code intends. Test: `tests/travel.rs::obspy_failures_are_handled`.

4. **A `kmps` phase of zero speed is skipped.** `seismic_phase.py` divides by the speed of a surface wave (`0kmps`, `0.0kmps`) and raises `ZeroDivisionError` out of `get_travel_times`. The rewrite skips the phase with a reason, as ObsPy skips the phases a model cannot have. Test: `tests/travel.rs::obspy_failures_are_handled`.

5. **`find_branch` at the centre gives the last branch.** `tau_model.py` `find_branch` returns `len(self.tau_branches) - 1` for the depth of the centre; `tau_branches` has shape (2, n), so that is 1. TauP Java returns the last branch, n - 1, as the comment says, and so does the rewrite. Test: `tests/travel.rs::the_branch_at_the_centre_is_the_last`.

6. **A phase has any number of arrivals.** `seismic_phase.py` `calc_time` gives `seismic_phase_calc_time_inner_loop` result buffers of 100 entries, and the C loop writes past them without a check (a phase like `P` repeated 120 times has 119 arrivals at 30 degrees). The rewrite collects them in a vector. Test: `tests/travel.rs::a_phase_has_any_number_of_arrivals`.

7. **`split_layer` does not change the critical depths of the model it splits.** In `slowness_model.py` `split_layer`, `out_critical_depths = self.critical_depths` is not a copy, so `_fix_critical_depths` shifts the layer numbers of the model being split (shared through the tau model and its cache) on every source or receiver depth. Critical depths are only read while a tau model is built, before any split, so this changes no result, but it would make the model depend on the queries before it; the rewrite leaves both models' critical depths as they are. Tests: the ObsPy comparisons of `tests/taup/test_taup_reference.py` (every depth of a grid on one model), `tests/travel.rs::corrected_models_are_cached`.

8. **Errors while refining an arrival keep the estimate; a phase whose arrivals cannot be computed has none.** `seismic_phase.py` `refine_arrival` lets errors of `shoot_ray` (a ray parameter outside the phase's range) and of `brentq` (ends of the same sign) propagate out of `get_travel_times`, which then fails for every phase and distance of the call. The rewrite keeps the linear estimate when a shot fails, and leaves out the arrivals of a phase whose `calc_time` fails, with the reason among the skipped phases, so one bad phase does not fail a table. An angle whose velocity cannot be looked up is such a failure (ObsPy raises `RuntimeError("Please contact the developers...")` or `ValueError("Unknown material property")`), never a NaN angle; after deviation 14 no accepted name reaches it. Neither case occurs in the comparisons of `tests/taup/test_taup_reference.py`, and `tests/travel.rs::every_short_phase_name` calls `calc_time` of thousands of phase names in three models at five depth pairs and three distances without a failure, all their angles finite.

9. **Depths outside the model are input errors.** ObsPy fails on a negative source or receiver depth while splitting the model (`SlownessModelError: No layer contains this depth`). The rewrite refuses a depth that is not finite or not in [0, radius) with an input error before any work (and `seis.taup` moves catalog sources above the model's surface down to it with `DepthClampedWarning`). Test: `tests/travel.rs::bad_inputs_are_errors`.

10. **Sampling is limited to 10 000 slowness layers per wave, or 8 per velocity layer of a model with more than 1250.** `slowness_model.py` `ray_param_inc_check`, `depth_inc_check` and `distance_check` add layers until the sampling criteria hold, however many that takes: a model file in m read as km (a planet of 6.4 million km) needs some 55 000 layers from the 115 km depth criterion alone, each insertion copying the arrays, and a fuzzed `.tvel` with a depth of 2e99 km asked for 1e97 and filled memory. The rewrite counts the samples a pass will add before adding them, checks the count at each addition, and refuses a model that needs more than `slowness::MAX_LAYERS` (10 000, which a planet of 300 000 km reaches in about 4 s; the bundled models need about 600) with a slowness error (`ValueError` in Python). Tests: `tests/travel.rs::huge_models_are_refused`, `tests/taup/test_taup_api.py::test_a_model_in_metres_is_refused`.

11. **Distances wrap with a remainder.** ObsPy's `seismic_phase_calc_time_inner_loop` subtracts 360 degrees while the distance is above it, which never ends for a distance like 1e30 degrees (subtracting 360 no longer changes it). The rewrite takes the remainder of 360 degrees, which is exact and so gives the same distance wherever the loop ends. Tests: `tests/travel.rs::huge_distances_wrap`, `tests/taup/test_taup_api.py::test_huge_distances_wrap`.

12. **A surface wave so slow that its time overflows is skipped.** `seismic_phase.py` sets the ray parameter of a `kmps` phase to radius over speed and its time over a lap to 2π times that; a speed of 1e-306 km/s (written without an exponent) makes both infinite and gives infinite arrival times. The rewrite skips the phase with a reason, as for speed 0 (deviation 4). Tests: `tests/travel.rs::too_slow_surface_waves_are_skipped`, `tests/taup/test_taup_api.py::test_slow_surface_waves_are_skipped`.

13. **First-arrival tables use reciprocity for a receiver below the source.** ObsPy's phases (TauP 1.x) have no ray going straight down from a source to a deeper receiver (TauP 2's `Ped`); a direct `p` goes up. For a source above the receiver, `first_arrivals` also computes the phases from a source at the receiver's depth to a receiver at the source's and takes the earliest arrival of both, the reversed ones with the takeoff and incidence angles swapped (same time, ray parameter and distance). Without it, a table for a station 1 km down gave PKiKP (994 s) as the first P and no S at the nodes above the station. `travel_times` keeps ObsPy's phases. Tests: `tests/travel.rs::first_arrivals_at_a_deeper_receiver_use_reciprocity`, `tests/taup/test_taup_api.py::test_tables_of_a_deeper_receiver`.

14. **A phase name must end with a leg that reaches the receiver.** `seismic_phase.py` reads a name whose last leg ends at a reflector, an interface or in the core (`Pv410`, `Pvi`, `P410`, `PKi`, `PK`, `PKKdiff`, `PP^410`; `PKPbc` reads as `P`, `K`, `Pb`, `c`) and sums the branches down to that point, so it gets the times of a ray that stops there; `calc_incident_angle` then fails looking up the velocity of the leg (`v`, `^`, `c`, `K`), or there is no arrival. TauP Java 2.1.1 crashes on them. Read as written, `Pv410` at 10 degrees arrived 6.9 s before P and won the first P arrival of a table. The rewrite refuses such a name when it reads it (`phase::phase_legs`, a phase error, `ValueError` in Python): the last leg must be a P or S leg (`P`, `p`, `S`, `s`, `Pn`, `Pg`, `Pb`, `Pdiff`, `Ped` and the S ones) or, alone, a surface-wave speed. Tests: `tests/travel.rs::every_short_phase_name` (over 1000 such names of up to three legs refused, the accepted ones with finite angles), `tests/travel.rs::names_that_end_at_a_reflector_are_refused`, `tests/taup/test_taup_api.py::test_phase_names_must_end_at_the_receiver`.

## Quirks kept

- `ray_param_inc_check` steps from the top slowness of a layer by (top − bottom) / n, so the new samples fall above the layer (at slownesses of the layers above it) rather than within it, and the 11 s/rad step is not enforced within the layer itself; the other passes still refine it. Reproduced, as it changes every bundled model's sampling.

- `bullen_depth_for`'s fallback for layers thicker than 5 km with `check=False` assigns NaN through chained indexing (`temp_depth[mask2][small_layer] = np.nan`), which changes a copy, and its test `linear < 0 | np.isnan(linear) | ...` binds `|` before `<`; both have no effect, and the rewrite reproduces the effective behaviour (linear interpolation).
- `create_from_vlayer` sets the bottom depth of the last layer to 1 km when the model's S velocity at the centre is 0; that S layer is in a fluid and is never used. The rewrite computes the slowness as given. Test: `tests/taup/test_taup_reference.py::test_obspy_fluid_inner_core`.
- Arrivals of equal time keep ObsPy's order: phases sorted by name, then by time with a stable sort.

## References

- Buland, R., and C. H. Chapman (1983). The computation of seismic travel times. Bulletin of the Seismological Society of America, 73(5), 1271-1302.
- Crotwell, H. P., T. J. Owens, and J. Ritsema (1999). The TauP Toolkit: Flexible seismic travel-time and ray-path utilities. Seismological Research Letters, 70(2), 154-160. doi:10.1785/gssrl.70.2.154.
- Krischer, L., T. Megies, R. Barsch, M. Beyreuther, T. Lecocq, C. Caudron, and J. Wassermann (2015). ObsPy: a bridge for seismology into the scientific Python ecosystem. Computational Science & Discovery, 8(1), 014003. doi:10.1088/1749-4699/8/1/014003.
