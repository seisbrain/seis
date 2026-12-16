# aseis-hypodd porting notes

## Clean-room statement

HypoDD has no license, and its author asks that modified code not be redistributed. This crate is therefore a clean-room implementation. No HypoDD or ph2dt source code (Fortran or C, including `include/` and `util/`) was read, searched or translated while writing it. `scripts/build_reference.sh` downloads and compiles that source under `build/` for the oracle; of what it produces, only the binaries in `$ASEIS_BIN_DIR` were run and the example data listed below were read. The example data come from the `examples` directory of that download (`build/reference/cmake/_deps/hypodd_upstream-src/examples`).

A second copy of the HypoDD repository was downloaded to the session scratchpad (`dl/HypoDD`). Of it, a directory listing of the top level and of `doc/` was taken; the top-level `README`, `examples/README` and `examples/example1/README` were read; the two PDFs in `doc/` (the user guide and the 2000 BSSA paper) were converted to text and read; and the example files were read. Its `include/`, `src/` and `util/` and its Dockerfile were never opened; they, and the clone's `.git` directory that also held them, have since been deleted. The READMEs and section B.2 of the user guide name `hypoDD.inc` (in `include/`) as where the array sizes are set; that is documentation, and the file itself was not opened.

Sources used:

- Waldhauser, F., and W. L. Ellsworth (2000). A double-difference earthquake location algorithm: method and application to the northern Hayward fault, California. BSSA 90(6), 1353-1368. This gives the method: equations 1-15, column scaling, the mean-shift constraint, damping, the SVD error estimate and biweight reweighting.
- Waldhauser, F. (06/2012). User Guide to HypoDD Version 2.1b, extending USGS Open-File Report 01-113 (2001) (the user guide). This gives the file formats, the control parameters, the ph2dt selection rules, clustering, air quakes and the output columns.
- Paige, C. C., and M. A. Saunders (1982). LSQR: an algorithm for sparse linear equations and sparse least squares. ACM TOMS 8(1), 43-71, and Algorithm 583, ACM TOMS 8(2), 195-209. The LSQR implementation and its standard errors follow these papers.
- Snyder, J. P. (1987). Map Projections: A Working Manual. USGS Professional Paper 1395. This gives the ellipsoidal polyconic projection.
- The HypoDD example data: the inputs, plus the outputs and logs that ship with it (examples 1-4 and their READMEs).
- The compiled `hypoDD` and `ph2dt` binaries in `$ASEIS_BIN_DIR`, used only as black boxes: inputs in, outputs and logs compared.

Items under *Black-box findings* were inferred or confirmed this way. The outlier test, strong neighbours and x/y/z relative to the centroid restate the guide; the black box confirmed or refined them. Items that name the guide alone were not probed. The probes used purpose-built inputs, for example LSQR with a huge damping so that events do not move, which exposes the residuals and weights.

## Scope

Implemented:

- **ph2dt.** MINWGHT, MAXDIST, MAXSEP, MAXNGH, MINLNK, MINOBS and MAXOBS; the outlier test; flagged (negative-weight) picks; duplicate picks; statistics.
- **Clustering.** OBSCC and OBSCT, by connected components.
- **1-D layered model.** IMOD 0 (constant Vp/Vs) and IMOD 1 (per-layer ratio). Direct and head waves, with partial derivatives, takeoff angle and azimuth.
- **The double-difference system.**
  - Data handling: the IDAT, IPHA, DIST, MINDS, MAXDS and MAXGAP selections; ISTART; CID and the ID list.
  - Weighting: iteration sets, a-priori weights per data type, dynamic and static residual cutoffs (MAD), and hard distance cutoffs.
  - Event handling: permanent removal of rejected data; removal of events that lose all their data; air quakes for IAQ 0 and 1.
- **Solvers.**
  - SVD with four mean-shift constraint rows and least-squares errors. It is a parallel, thread-count-independent TSQR followed by the nalgebra SVD.
  - Damped LSQR with the condition number estimate and Paige–Saunders standard errors.
- **File formats.**
  - Readers and writers: phase.dat, station.dat (decimal degrees or degrees:minutes), event.dat, dt.ct, dt.cc, ph2dt.inp and hypoDD.inp (version 2).
  - Writers for hypoDD.loc, .reloc, .res and .sta, plus readers for them.
- **Parallelism.** Rayon is used per event in ph2dt, per ray, per G row, per cluster, and in the matrix products and the TSQR chunks. All reductions run in a fixed order, so results are bit-identical for any thread count, and a test checks this.

Out of scope:

- 3-D models and IMOD 2-5. Example 4 uses IMOD 5, and example 3 can also run with a 3-D model.
- The hypoDD.inp version 1 format and hypoDD.src.
- The intermediate `hypoDD.reloc.CCC.III` files.
- Station corrections.

## Black-box findings

### ph2dt

- **Weights.** The output weight is (|w1| + |w2|) / 2. A pick is *flagged* when either weight is negative. Flagged observations are always kept and written first. The others are sorted by the distance from the station to the pair midpoint and capped at MAXOBS.
- **Ties at the MAXOBS cap.** When P and S at the same station tie at the cap, the oracle keeps S. The port does the same; example 3 needs this (`example_ph2dt_matches_oracle`).
- **Outliers.** An observation is an outlier when |tt1 − tt2| > sep/v + 0.5 s, with v = 4 km/s for P and 2.3 km/s for S.
- **Separation formula.** Inter-event separations use a spherical Earth: a flat projection with 111.195 km per degree at the pair's mean latitude. It is computed from latitude, longitude and depth rounded to single precision. With that rounding the port reproduces every separation the oracle logs, to the printed 1 m, on 1478 outliers of example 2; without it, 10% of them differ by up to 1 m. The rounding matters because neighbour ranking at near-ties of a few centimetres decides which pairs are linked.
- **Strong neighbours.** A strong neighbour is a pair with at least max(MINLNK, MINOBS, 1) observations, counted before the MAXOBS cap (next bullet but one). Each event scans its neighbours, nearest first, until it has MAXNGH strong ones.
- **Duplicate picks.** For the same station and phase, the oracle uses every duplicate when the event leads a pair, which writes repeated observations, and only the first when the event is second. The port keeps the first, always.
- **MINOBS above MAXOBS.** MINOBS, and the strong-neighbour count, apply to the observations a pair could take (common picks within MAXDIST, outliers and light picks removed) before the MAXOBS cap, not to the observations written. So with MINOBS > MAXOBS the original still writes pairs, each with MAXOBS observations (plus its flagged ones). Probed on ten events on a line with P picks at 1 to 8 of 8 stations, so that a pair has as many candidates as its poorer event: for (MINOBS, MAXOBS) of (4, 2), (6, 3), (8, 3) and (2, 1), the oracle writes exactly the pairs with at least MINOBS candidates, with min(candidates, MAXOBS) observations each; with MAXNGH 1 or 2 it counts a neighbour as strong by its candidates too. Counting the observations written instead gives no pairs, or with MAXNGH every pair. The port does the same (`ph2dt_min_obs_counts_observations_before_max_obs`, identical in all seven cases; unit tests `neighbour_limits_and_max_obs` and `flagged_weights_outliers_and_filters`). With every second pick of example 1 flagged and MAXOBS 5, MINOBS 4, 6, 8, 25 and 30 give output identical to the oracle (`ph2dt_min_obs_above_max_obs_matches_oracle`). From MINOBS 18 to 22, a few pairs differ (at MINOBS 20, 3 of 53 pairs only in the port and 3 written the other way round). Those checked sit at near-tied separations where the scan reaches MAXNGH (from event 52942, neighbours at 1.995, 1.996 and 2.000 km), so this is likely the single-precision ranking described under the separation formula, not a count rule; no other count tried (counting outliers, or MINLNK alone for strong neighbours) does better. With MINOBS at most MAXOBS (the usual case) and no cap below MINLNK, both counts are equal and nothing changes.

Results: example 1 and example 2 are identical to the oracle (2012 observations in 101 pairs, and 66456 in 2956). The synthetic test is identical too. Example 3 is identical in its 112378 observations and 6689 pairs, except for the 3 duplicate-pick observations described above.

### Forward model

- **Station elevation.** The receiver depth is −elevation/1000 km. The oracle sets negative elevations to 0 (its log says so), and the port does the same. A probe with six stations 6 km below the datum under a velocity inversion (8 km/s over 4 km/s from 5 km) confirms that the oracle traces them from the top of the model: its log reports the six as set to 0, and its residuals match the port's to a median of 0.7 ms, where moving the stations to 6 km changes the times by more than 0.1 s (`test_borehole_stations_under_a_velocity_inversion`). Receivers are therefore never below a layer top in relocation, and the port has no ray tracer for that case. The Python `travel_times` traces receivers where they are given, considers refractions only along layer tops below both ends, and says so in its docstring.
- **Frame of hypoDD.inp.** Event depths, layer tops and station depths (−elevation/1000, negative elevations set to 0) share one frame whose surface is depth 0, and the first layer top is not used. Probes on a catalog-only SVD run of 12 synthetic events: moving every top, event and station by the same 1.5 km moves the relocations by exactly that; first tops of −30, −1.5, 1.5 and 3.9 km above a second top at 4 km give results identical to a first top of 0, also with stations at 800 m; stations at elevation −1500 m give the same results as at 0 under a first top of 0 and of 1.5 km (so they go to depth 0, not to the model top); moving all tops by −1.5 km with events and stations kept changes depths by up to 280 m. The crate works in this frame: receivers at −max(elevation, 0)/1000, the first layer extending upward, and air quakes above depth 0. Whether the binary's air quakes are above depth 0 or above a nonzero first top was not established: on the two catalogs built to test it (first layer 10 km thick; starting depths moved 8 km up), hypoDD did not finish within 5 minutes. `relocate`, `relocate_tables` and `relocate_arrays` put the surface at the top of their 1D velocity model (the datum), so `io.read_inputs` returns a model whose first top is 0, with the other tops, the depths and the elevations of the files, and rejects a second top at or above 0, which has no place in that frame (`test_read_inputs_keeps_the_frame_of_the_files`, `test_read_inputs_rejects_layers_above_the_surface`, and `test_read_inputs_matches_the_compiled_hypodd` with the tops moved by −1.5 and 1.5 km). Taking the file's first top as the surface instead (the first version of `read_inputs`) put stations at elevation 0 under a first top of −1.5 km onto it, and depths differed from the binary's by up to 391 m.
- **Projection.** Positions use a projection that is polyconic-like, implemented as the WGS-84 polyconic about the cluster centroid. A spherical or mid-latitude projection mismatched far east–west stations by up to 6.8 ms. With polyconic the residual floor is about 0.13 ms RMS, which is consistent with single-precision coordinates in the oracle.
- **Sources on layer boundaries.** A source within 1e-4 km of a layer top is traced from 0.001 km above it. Probes pin both numbers: sources at 2.49991 and 2.50009 km (top at 2.5 km) are shifted, sources at 2.49989 and 2.50011 km are not. A head wave from a source on a boundary leaves it in the layer above. Receivers are not shifted. Sources shallower than 0.01 km are moved down to 0.01 km, and the move persists into the next iteration (`velocity::tests::source_on_boundary_and_above_datum`, `relocate::tests::shallow_and_boundary_sources`). With this rule, iteration 1 of example 2 agrees to 0.26 m horizontally and 0.46 m vertically (RMS; max 0.71 / 1.0 m), where it previously differed by 2.6 m RMS and up to 22 m in depth at boundary events. Iteration 1 of example 3 agrees to 0.32 / 0.59 m (max 1.86 / 5 m). `example2_hypodd_lsqr_statistics` and `example3_hypodd_removal_rules` check these first iterations event by event; without the rule the example 2 check fails.
- **S velocity.** vs = vp/ratio in each layer.

### hypoDD weighting and solution

- **Differential times.** Catalog dt = TT1 − TT2. Cross-correlation dt = DT − OTC, with the sign verified.
  - An OTC of −999 (unknown) means the observation is dropped, with any IDAT. The guide says only that cc data with unknown OTC cannot be combined with catalog data and that OTC is 0 when only cc data are used. Probed with IDAT = 1 (cross-correlation data only): the binary's hypoDD.reloc is identical, to the last digit and in its data counts, with and without the pairs of OTC −999 in dt.cc, so it drops them there too. The port read them as 0 until this probe (`relocate::tests` unknown-OTC checks; `test_read_inputs_matches_the_compiled_hypodd`).
- **Type weights.** A type weight (WTCCP, WTCCS, WTCTP, WTCTS) of −9 is read as −999. The user guide calls −9 "not used", but the binary reads it as −999 and uses the data with weight 999 (next item); the port matches the binary, and `relocate` and `relocate_tables` warn of a −9 type weight for data that are given (−9 for cross-correlation weights in a catalog-only run is the guide's own idiom and does nothing), saying to give 0 to leave data out (`test_type_weights_of_minus_nine_are_announced`).
  - A negative weight is used with its magnitude, except that with residual reweighting on, data of a negative type weight are removed. The weighted RMS divides by Σ|w|.
  - A weight of 0 without reweighting leaves the data alive but unused, and later sets use them again. With reweighting on, data of weight 0 are removed permanently (`relocate::tests::zero_type_weights_suspend_data_for_one_set`).
  - CT% and CC% are alive data over all data. An event is removed only when it has no alive observations left.
- **DIST and MAXDIST signs** (probed, 12-event synthetic catalog, 16 stations within 160 km). hypoDD with DIST −1 keeps all 16 stations ("# stations < maxdist = 16") and relocates every event; with DIST 0 it keeps none and stops; with 1 km, none. The port read every DIST ≤ 0 as no limit; it now keeps no station at 0, as the binary (`relocate::tests::selection_filters`, `test_max_distance_signs`). ph2dt with MAXDIST −1, 0 and 1 keeps no observation ("phases at distances larger than MAXDIST = 1536") and writes no pairs; the port did the same. A negative MAXDIST is now a ValueError instead (see *Deliberate differences*).
- **Misfit weight.** The misfit weight is the tricube (1 − (|r|/c)³)³ applied to the *uncentred* residual, and is 0 for |r| ≥ c. The paper names a biweight function, but the binary's weights match this tricube form (`relocate::tests::weighting_functions`, `reweighting_uses_uncentred_residuals`).
- **Cutoff c.** c = WR seconds if WR < 1. Otherwise c = WR · MAD / 0.67449, where the MAD is taken about the median of the residuals in the class (cc or ct, P and S together) that still carry weight. This was verified to the printed 1 ms (`relocate::tests::reweighting_cutoff_ignores_unweighted_rows`).
- **Distance cutoff.** It is a hard cutoff on the 3-D inter-event distance at the current locations, with no taper (`relocate::tests::distance_cutoff_removal_is_permanent`).
- **Final weight.** The final weight is WGHT · WT(type) · misfit.
- **Permanent removal.** Data removed by a cutoff are removed for the rest of the run, as the logs' shrinking "# obs" counts show. With residual reweighting on, so are data whose final weight drops below 1e-5. Without reweighting, a weight of 1e-6 (WTCT 1e-6) keeps the data (`relocate::tests::residual_removal_threshold_is_permanent`). The 1e-5 threshold reproduces the oracle's removal counts in example 3: 4656 vs 4654, and 0.84% vs 0.8%. Without it the port removed 4532 and 0.26%.
- **Unlinked events.** Events that lose all their data are removed.
- **System scaling.**
  - Columns of WG are scaled to unit L2 norm.
  - SVD appends four constraint rows, with each row weighted by the mean column norm of its component.
  - **LSQR damping.** LSQR has no constraint rows. The oracle's damping acts on columns scaled to unit RMS, not unit norm; with unit-norm columns this is DAMP / sqrt(M), where M is the number of data rows. This reproduces the oracle's first LSQR iteration in example 1 to all printed digits: the shifts, the RMS changes, OS, and CND (28.7 vs 29). It also reproduces the log's anorm, arnorm and xnorm once multiplied by sqrt(M) and 1000.
- **Errors.**
  - The reported errors are 1.96 σ, not the 2σ of the guide's Figure 2 ("2σ error bars").
  - σ² = C_ii · var, with var = Σ(r − r̄)² / (M − 4N) over the weighted residuals of the data rows. This var matches the log's "weighted variance" exactly (0.5284e-3 s² in example 1, iteration 1).
  - Evidence: after one iteration of example 1, the 48 ratios of the oracle's errors (all above 5 m) to the port's unrounded errors are 1 within 0.2%, which separates 1.96 from 2 and M − 4N from M (`example1_svd_error_scale`). After the full five sets the ratios spread over 0.98-1.16 (median 1.009), because the locations themselves differ by then; that comparison cannot pin the scale.
  - LSQR errors are the Paige–Saunders standard errors × 1.96. They do **not** reproduce the oracle's LSQR errors. Those are several times larger: in example 1, iteration 1, they are 7-15 times our LSQR estimates and 3-5 times the exact damped covariance errors. They are not proportional to any covariance we tried. The user guide states that LSQR errors are "NOT MEANINGFUL".
- **Logs.** The weighted RMS in the logs (RMSCT, RMSCC) is sqrt(n · Σ(w r)²) / Σ|w|, computed after the update with the linearized prediction.
- **Output files.**
  - hypoDD.res lists only observations used in the last iteration, with residuals in ms at the final locations.
  - hypoDD.sta lists stations with data. Stations without data are written with counts 0 and DIST and AZ 0.
  - reloc NCCP…NCTS are used-observation counts. RCC and RCT are unweighted RMS values over those observations, and −9 without data.
  - x, y and z are in m relative to the cluster centroid. That centroid is the mean of the catalog latitude, longitude and depth.
  - **Origin-time precision.** The oracle prints seconds to hundredths, and from hour 17 on only even hundredths (the time of day as HHMMSSss is held in single precision). The port writes milliseconds. Tests allow half the oracle's resolution: 0.005 s, or 0.01 s at hour 17 or later.
  - **Column formats.** The writers reproduce lines of the local oracle byte for byte: hypoDD.reloc, .loc (magnitude with two decimals), .res and .sta, and ph2dt's event.dat, station.sel and dt.ct (`output::tests::writers_reproduce_oracle_lines`, `io::tests::writers_reproduce_oracle_lines`). The shipped example outputs, written by an older build, print the magnitude with one decimal.
- **Origin times.** The relocated origin time is the catalog time plus the origin-time adjustment (`relocate::tests::origin_times_follow_the_data`).

## Deliberate differences

- **Moves beyond the projection.** An under-determined system can move an event thousands of kilometres, beyond where the local projection maps back to a latitude and longitude. The port then fails the cluster with a message ("beyond the range of the local projection") instead of reporting a relocated event without coordinates (`relocate::tests::events_leaving_the_projection_fail_their_cluster`; found by the `relocate` fuzz target).
- **Overflowing systems.** Finite but huge matrix or data values that overflow the QR factorization are an error, not a NaN solution (`solver::tests::overflowing_systems_are_errors`; `solvers` fuzz target).
- **Badly scaled SVD input.** Before the dense SVD, R is divided by the power of two at or below its largest entry (exact), and entries below 1e-100 of the largest are set to 0 (far below the SVD's own rounding). Both only matter for fuzzed inputs, on which nalgebra otherwise panicked on a NaN singular value (`solver::tests::badly_scaled_systems_end`).
- **SVD that does not converge.** The dense SVD gets at most 1000 iterations per column; a badly scaled system that needs more is an error (the default of nalgebra never gives up and looped forever on one fuzz input; `solver::tests::badly_scaled_systems_end`).
- **Velocity range.** Layer velocities must lie between 1e-3 and 1e3 km/s and layer tops within 1e4 km of the datum; outside, travel times overflow (`velocity::tests`, fuzz regression).
- **Vector norms in LSQR.** The port's LSQR computes β, the norm of the data-length vector u, in fixed chunks of 8,192 entries: each chunk's maximum and its sum of squares scaled by that maximum (by the reciprocal when it is finite, else by division), combined in order; a NaN anywhere gives NaN, also beside an infinity. This is parallel and gives the same bits for any thread count, but not the bits of a plain sequential sum. Against the sequential norm of commit 719f555 it moves locations by at most 2.5 mm horizontally and 0.35 mm in depth on example 3 and by under 1e-7 m on examples 1 and 2 and the synthetic catalogs (measured by printing `Relocation.events` at full precision from both builds; not a committed test). `solver::tests::chunked_norm` checks accuracy for chunk scales 153 orders of magnitude apart, a chunk of subnormals, NaN propagation and 1- versus 4-thread equality; `tests/golden.rs` pins the resulting bits; the oracle tests pass without loosening any cap.
- **Nearly horizontal rays.** When the direct ray needs a ray angle whose tangent exceeds 1e150 (a fast layer far thinner than the distance), the search stops there, and the time is computed as T = p X + Σ h cos / v, which is exact on the ray and gives the horizontal limit (`velocity::tests`, `rays` fuzz regression).

- **Units of the Python API.** The crate keeps HypoDD's km, km/s and s/km; aseis's Python API is in metres, m/s and s/m, converted in the binding (`crates/aseis-py/src/hypodd.rs`) only: the parameters MAXDIST, MAXSEP, DIST, MINDS and MAXDS and the iteration sets' WDCC and WDCT (so hypoDD's -9 is -9000), event depths and errors, layer tops and velocities, ray coordinates and derivatives, result depths, separations and ph2dt's offsets, and the file readers and writers (the files stay km). Offsets, errors and adjustments that the crate already gives in m are passed through. Conversion is by 1000 exactly; a km value read from a file comes back within a rounding of the product (`test_read_files_of_the_published_formats`, `rtol=1e-15`), and the oracle comparisons keep their caps (`tests/oracle_tests/test_hypodd.py`). The crate's error messages still give km. The port takes any WDCC or WDCT that is not positive as no cutoff; the original does so for -9 but reads a small negative value as a cutoff (-0.009, a -9 given in m, changed its residuals in `test_borehole_stations_under_a_velocity_inversion`), so `aseis.reference.hypodd` writes such values as -9.
- **Negative MAXDIST.** ph2dt with a negative MAXDIST keeps no station (probed, see *DIST and MAXDIST signs*), so the port refuses it (`Ph2dtConfig::validate`, `ph2dt::tests::flagged_weights_outliers_and_filters`, `test_max_distance_signs`). The shared `max_distance` of `relocate` and `relocate_tables` is therefore a ValueError when ph2dt runs, and is hypoDD's "no limit" with `catalog_dt` or `cross_dt` only.

## Differential results and tolerances

These were run with `ASEIS_BIN_DIR` set to the local build of the original programs and `ASEIS_HYPODD_EXAMPLES` set to the example data:

```bash
ASEIS_ORACLE=1 cargo test -p aseis-hypodd --release -- --include-ignored
```

**Oracle reproducibility.** The shipped example outputs, built elsewhere, and the local oracle agree to a few metres at most:

| Example | RMS horizontal | RMS vertical | Maximum |
| --- | --- | --- | --- |
| 1 | 0.4 m | 0.2 m | 1 m |
| 2 | 0.4 m | 0.6 m | 6 m |
| 3 | 0.4 m | 0.3 m | 4 m |

**Port versus oracle, relocations.** Differences are of latitude, longitude and depth for the same events:

| Case | Solver | Median h / z | RMS h / z | Max h / z | Test tolerance |
| --- | --- | --- | --- | --- | --- |
| Example 1 (16 events) | SVD | | 2.1 / 4.0 m | 3.5 / 11 m | rms < 2.8 / 5.2 m; max < 4.6 / 14.3 m; error ratios within 0.979–1.205 (measured 0.984–1.157), and within 0.26% after one iteration (measured 0.20%); iterations 1-4 rms < 0.72 / 1.22 m |
| Example 1 | LSQR | | 1.7 / 2.6 m | 5.1 / 6.0 m | rms < 2.3 / 3.64 m; max < 6.7 / 7.8 m |
| Synthetic (25 events, 10 ms noise, ph2dt + 2 sets) | SVD | | 0.4 / 0.0 m (relative) | 0.6 / 0.0 m | centroid (measured 0.022 / 0 m) < 0.13 / 1.05 m; rms < 0.5 / 1.05 m; max < 0.81 / 1.05 m |
| Synthetic | LSQR | | 0.4 / 0.4 m (relative) | 0.7 / 0.8 m | centroid (measured 0.088 / 0.8 m) < 0.2 / 1.85 m; rms < 0.52 / 1.45 m; max < 0.85 / 1.85 m |
| Example 2 (308 events) | LSQR | 11.3 / 47.0 m | 17.5 / 66.7 m | 206 / 479 m | median < 14.7 / 61.1 m; iteration 1 rms < 0.35 / 0.62 m |
| Example 3 (517 events) | LSQR | 36 / 57 m | 214 / 110 m | 1788 / 1126 m | CT% and CC% within 1 point in all 25 iterations; used-observation counts by type within 1.2% (measured 0.89%); iterations 1-3 rms < 0.51 / 0.8 m |

For example 1 the other columns also agree: origin times within 6.5 ms (SVD, measured 5 ms beyond half the print resolution) and 1.05 ms (LSQR, measured 0), observation counts within 5% (measured 3.8%), and the RMS columns within 2.05 ms (measured 1 ms, the print unit).

**Caps.** Every cap is the measured value times 1.3, per case and solver; for printed quantities (depths, 1 m; latitudes and longitudes, 1e-6 degrees or 0.1 m; times and RMS columns, 1 ms) it is at least the measured value plus one print unit plus 5% of a unit, so that one flip of the last printed digit does not fail a test; where the measurement is zero, that is one print unit plus 5%. The tests state each measurement next to its cap. Exceptions, tighter than the rule: the kept-data percentages of example 3 (measured 0.6 points apart, cap 1 point, the print unit of the oracle's integer percentages); the Python tests' origin-time slack (`TIME_SLACK`, measured 2.9 ms, cap 3.5 ms, so that a 4 ms bias fails); the earlier per-iteration bounds (35% above the measurement). No event is excused by its number: each of the three example-3 dt.ct mismatches must have the oracle's value that the other of an event's two picks at that station gives, within 2.1 ms (`example_ph2dt_matches_oracle`, see *Duplicate picks in ph2dt*).

**Example 1.** The per-iteration log of the port follows the oracle's closely:

- iteration 1 is identical in every printed column (RMSCT 52 −36.1, RMSCC 31 −64.8, DX/DY/DZ 172/290/231);
- residual cutoffs agree to 1 ms in every iteration;
- the kept-data percentages agree within 1%.

The first iteration's locations agree to 0.4 m, near the print precision (0.1 m horizontally at 6 decimals of a degree, 1 m in depth); iterations 1-4 agree to at most 0.53 m horizontally and 0.90 m in depth (RMS), and `example1_hypodd_svd_matches_oracle` checks them with bounds 35% above. The x/y/z columns differ by a further ≤ 1 m because the oracle averages the centroid in single precision; tests therefore compare latitude, longitude and depth. The final differences come from path dependence across 13 iterations. One event (48565, reported depth error 15 m) temporarily differs by 140 m at iteration 8, then converges to within 11 m.

**Synthetic catalogs.** Relative locations agree to the 1 m print precision. LSQR has no mean-shift constraint, so its centroid depth is free and differs by up to 2 m.

**Example 2.**

- Iteration 1 agrees to 0.26 m horizontally and 0.46 m vertically (RMS; see *Sources on layer boundaries*).
- In LSQR the depths keep drifting by several metres per iteration in both programs (OS ≈ 50 m), and over 25 iterations they diverge to a median of 47 m.
- The iteration logs still agree to the printed digits on most columns.

**Example 3.** These figures come from a clean probe: the current crate run with the iteration sets cut to N iterations, for N = 1 to 25, against the per-iteration `hypoDD.reloc.001.NNN` files of a fresh oracle run.

- Iterations 1-3 agree to 0.32-0.38 m horizontally and 0.40-0.59 m vertically (RMS; max 1.9 m and 5 m).
- Individual events part from iteration 4 on, while the printed log columns still agree through iteration 10:
  - At iteration 4 event 21315554 differs by 45 m in depth. At iteration 5 event 21310384 differs by 36 m horizontally and 52 m in depth; it agreed to under 1 m up to iteration 4.
  - Event 30225300 sits near the 2.25 km layer top. At iteration 6, the first with WRCT 7 and WDCT 10, the port moves it 323 m up and the oracle 12 m down, a 341 m difference. By iteration 10 they differ by 862 m, and the RMS over all events is 5.7 m horizontally and 40 m vertically.
- At iteration 11 the cross-correlation weights jump to 1.0. That data has 154 ms RMS residuals with no residual cutoff, and a 2 km distance cutoff. In that iteration the oracle keeps 96% of the cc data (printed as an integer) and the port 96.6%. The RMS difference jumps to 181 m horizontally and 97 m vertically.
- After 25 iterations: median 36 / 57 m, RMS 214 / 110 m, max 1788 / 1126 m.
- Used observations of the last iteration by type (ct P, ct S, cc P, cc S): oracle 24920, 20020, 93524, 4924; port 25141, 20085, 93261, 4951 (from `example3_hypodd_removal_rules`, which runs the real binaries).

**Python API.** `tests/oracle_tests/test_hypodd.py` compares `aseis.hypodd.relocate` with the reference wrapper `aseis.reference.hypodd.relocate`, which passes the same parameters and defaults (`aseis.hypodd.DEFAULTS`) to the binaries:

- On a noisy synthetic catalog (12 iterations, catalog data) the relocations agree within 3.1 m horizontally and 4.25 m in depth with SVD (measured 2.35 and 3.20 m; errors within 0.79%, measured 0.61%) and within 2.1 and 2.1 m with LSQR (measured 1.60 and 1.04 m). With cross-correlation data and the model top above sea level: within 1.9 and 2.8 m (measured 1.43 and 1.73 m; errors within 0.64%, measured 0.49%).
- Origin times. The wrapper writes event.dat times to hundredths, and the oracle reads HHMMSSss in single precision (only even hundredths from 17 h on) and prints hundredths. The tests therefore round the catalog times to 20 ms, which both programs read exactly. What remains is half the print resolution plus 3.5 ms; the largest measured excess is 2.9 ms, from the origin-time updates where the locations differ by a metre or two. A +4 ms bias in the port's times fails three of the four cases, and a −4 ms bias two.
- A call with every parameter left at its default (`test_defaults_match_the_reference`, 12 events, 32 stations within 160 km) agrees within 7.4 m horizontally and 4.12 m in depth (measured 5.69 and 3.07 m), origin times within 5.6 ms beyond half the print resolution (measured 4.32 ms), and errors within 0.96% (measured 0.74%). DIST defaults to 150 km, the value of the user guide's example hypoDD.inp, and MAXDIST to 500 km.
- Depths are relative to the top of the velocity model (its datum), layer tops relative to that top, and station elevations are heights above it; a test with the model top at −1.5 km checks this, and the borehole probe above checks stations below it.
- Errors are 1.96σ and are written to the catalog as 95% confidence levels (`OriginUncertainty.horizontal_uncertainty` and the min/max ellipse, `depth_errors` and `time_errors`).
- A differential-time DataFrame is used through its `dt` column: travel-time columns, when present, must agree with it within 2 µs, else a `ValueError` asks to drop them; rows are matched by position, so frames with repeated index labels (from `pd.concat`) work (`test_dt_is_the_data`).

## Limits

The port has no fixed array sizes, but bounds every table before allocating for it, so that a malformed or broadcast input is an error instead of an attempt to allocate terabytes: 10 million events, 1 million stations, 100 million picks and 50 million differential times (`data::tests::table_limits`, `test_broadcast_tables_are_bounded` with 2^32-row broadcast arrays). These are program limits on tables whose rows multiply the work (pairs, rays per differential time). Relocation needs a few hundred bytes of working memory per differential time.

`travel_times` is limited to `LIMITS["max_broadcast_rays"]` (2^25) rays unless an input holds a value for every ray, so that its outputs are bounded by the memory of its inputs. The binding follows the shared rule (`common::rows_checked`): a call whose 1-D inputs are all broadcast (stride 0, 0-d or one row) is limited. The Python wrapper also broadcasts inputs of several dimensions against each other (a source grid against a receiver grid), so it checks the broadcast shape first, from the inputs as given, before anything is converted, broadcast, flattened or allocated: more than 2^25 rays are a ValueError unless some input holds a value for every ray in memory of its own, that is, at least that many values spanning at least that many items of bytes (numpy's `byte_bounds`). Broadcast axes and overlapping windows (`sliding_window_view`, `as_strided`) have values but not that memory; any real storage counts, whatever its strides or dtype. Only then does it convert to float64 and flatten, as views where the strides allow (1-D and fully broadcast inputs); other inputs are copied, at most 8 bytes per ray, which the check bounds by twice an input's own memory or 2^25 rays. Earlier versions counted the axes with a non-zero stride (which a window view passes: 2^26 values over 128 KiB) and converted to float64 before checking (which copied a float32 broadcast of 2^32 values into 32 GiB). Before, a 2^13 x 2^13 grid (2^14 stored values) was copied into 7 x 512 MiB and then passed the binding's check as stored inputs. Tests: `test_broadcast_rays_are_bounded_before_any_copy` (2^32 rays from one value, 2^25 + 1 from one value, the 2^13 x 2^13 grid, two values broadcast over 2^25 + 1 rows, a float32 broadcast of 2^32, window views of 2^26 values over 128 KiB (and reversed, with negative strides), a 0-d input against 2^26 broadcast rays: each a ValueError with a traced allocation peak under 1 MiB), `test_the_ray_limit_counts_stored_memory` (with the limit lowered to 1,000 rays: strided, reversed and float32 slices of real storage are exempt; overlapping, window, broadcast and 0-d inputs are not), `test_broadcast_grids_are_traced_flat`, `test_broadcast_tables_are_bounded` (the binding), and the slow `test_stored_inputs_are_not_limited` (2^25 + 1 rays of one stored array, through the wrapper and the binding: 7 s, 4.1 GB peak).

**ph2dt memory.** ph2dt keeps only the selected pairs and the outliers; rejected pairs leave only their counts. It stops with an error once it would keep more than 50 million rows (`ph2dt::tests::output_limit`). Peak memory with colocated events, one P pick each, default parameters:

| Events | Before (all candidate pairs kept) | After |
| --- | --- | --- |
| 800 | 162 MiB above the baseline | no measurable increase (RSS 2.9 MB) |
| 10,000 | 24.8 GB, 10.7 s | 8 MB RSS, 4.4 s |

**SVD cluster size.** SVD time grows with the cube of the cluster size. Single-core times on a synthetic catalog (30 stations, the default 12 iterations; `RAYON_NUM_THREADS=1`):

| Events | Differential times | SVD | LSQR |
| --- | --- | --- | --- |
| 25 | 6,799 | 0.19 s | 0.04 s |
| 50 | 15,678 | 2.4 s | 0.16 s |
| 100 | 31,395 | 10.0 s | 0.35 s |
| 150 | 46,300 | 82 s | 0.77 s |
| 200 | 60,934 | 88 s | 0.70 s |
| 250 | 75,142 | 208 s | 0.95 s |

The SVD solver therefore takes at most 200 events per cluster (`MAX_SVD_EVENTS`; the original's own limit, MAXEVE0 in its log, is 215 in this build) and returns an error above that (`relocate::tests::oversized_svd_clusters_are_errors`). The Python layer picks SVD automatically up to 50 events (`DEFAULTS["auto_svd_events"]`, a few seconds) and LSQR above.

## Performance

**What makes it fast.** Against commit 719f555, all of these except the chunked norm give bit-identical results (the full `Relocation`, every LSQR and SVD case, at 1 and 16 threads) and byte-identical dt.ct. `tests/golden.rs` pins them (see *Golden results*).

- *Matrix-free LSQR.* `DdSystem` stores per data row the weight, the two ray indices and the two event columns (24 B), plus a per-event list of transposed entries (weight, row, ray: 16 B); each scaled matrix entry is formed on the fly with the same floating-point operations as the explicit matrix. Aᵀu runs per event over that list, so it needs no transposed copy; u ← Av − αu is fused with the norm of u. This replaced a CSR matrix, its transpose and an 8-tuple row list (about 400 B per row). Checked by `solver::tests::dd_system_matches_the_sparse_matrix` (bit-equal products, norms and LSQR results).
- *Ray work.* In iterations only the rays that usable observations need are traced, without takeoff angles and azimuths; scratch buffers are per thread; a head-wave layer is skipped when its horizontal term alone already exceeds the best time found (exact: `velocity::tests::head_waves_are_never_missed` compares with every head wave computed independently).
- *Chunked norm* (see *Deliberate differences*): parallel and thread-deterministic.
- *ph2dt.* Events go into a grid of cells about 8 events each (at least MAXSEP/8 wide) and each event's neighbours are found in shells of cells of growing Chebyshev distance: after shell r, every event closer than r cell widths (less a rounding slack of 1e-12 of the coordinate extent) is known, so neighbours come out in exact (separation, row) order without computing all N² separations (`ph2dt::tests::ring_search_matches_a_full_sort` compares against a full sort for random widths, the antimeridian, the pole and coincident events; `ring_search_matches_a_full_sort_on_lattices` for separations that fall on cell boundaries). Pass 1 keeps per event only the last neighbour it examined and its strong-link count; pass 2 replays the neighbour search up to that neighbour, so memory beyond the inputs grows with the selected observations, not with the neighbours examined (`ph2dt::tests::memory_is_bounded_by_the_output` counts allocations). Selected observations are kept compactly (24 B; pick times are looked up by row when the table is assembled) and the output is allocated once.
- *dt.ct writer.* A fixed-point formatter, exact: values that are not finite, of 1e9 or more units of the last printed place, or within 1e-6 of such a unit from a rounding tie go to the standard formatter (`io::tests::fixed_point_matches_the_formatter`, values up to 1e17), run in parallel over groups of about 4,096 rows and concatenated in order (`dt_ct_writer_matches_plain_formatting`).
- *Granularity.* Parallel loops take fixed minimum task sizes (8,192 rows in the LSQR products, 256 rays, 16 events in ph2dt), so small systems are not split into many tiny tasks; the split never changes results.

**Timings.** `crates/aseis-hypodd/benches/hypodd.rs` times the library alone (`cargo bench -p aseis-hypodd --bench hypodd [-- name]`, `ASEIS_BENCH_REPS`, logs the load; without `--bench` it exits at once). The tables below compare whole runs on the same input files: the original `ph2dt`/`hypoDD` of `$ASEIS_BIN_DIR` (single-threaded) against the `files` example (`examples/files.rs`), which reads the same input files, built at commit 719f555 ("719f555"), at commit cee9fac and at this version ("now"). To reproduce: copy `examples/files.rs` of this version into a checkout of each commit and build it there (`cargo build --release -p aseis-hypodd --example files`, copying `target/release/examples/files` aside), make the synthetic cases with `files gen DIR N 30 7 R` (N events, 30 stations, seed 7; R = 0.17 N^(1/3) km, as in the slow Python test), run the original `ph2dt ph2dt.inp` in each directory to make the dt.ct, event.sel and station.sel that the relocations read (examples 1-3: the upstream example directories with their own hypoDD.inp), then `benches/compare.sh OUT 5 CASES_DIR "s2000:ph2dt:ph2dt.inp ex2:reloc:hypoDD.inp ..." "orig:orig:1 now1:PATH/files:1 nowN:PATH/files:16 ..."`. Each run works on copies of the case's files in a temporary directory; the script refuses to write inside the cases directory or a `build/` directory. Reported: the minimum wall time over the interleaved repeats, and peak RSS.

*Outputs differ.* `files` writes only the final tables: port_dt.ct for ph2dt, and the .reloc, .loc, .res and .sta tables for relocation. The original also writes these files, which are included in its times:
- ph2dt writes event.dat, event.sel and station.sel, about 2% of the size of dt.ct here (0.37 MB beside 19.9 MB at 2,000 events, 1.84 MB beside 97.9 MB at 10,000).
- hypoDD writes a relocation file per iteration and hypoDD.log, plus hypoDD.src where hypoDD.inp names it (the examples do, the synthetic cases do not). That is 4% of the size of the final tables in the synthetic cases (11.1 MB beside 258 MB at 9,999 events). In the examples it is 0.68x, 0.55x and 0.84x of it (0.22, 6.7 and 10.6 MB on examples 1-3), mostly hypoDD.src.

The original's times therefore include more writing, notably in the examples. For scale, writing its final tables takes the port 0.08-0.21 s against 2.5 s of computing on example 2 (the `write=` and `compute=` fields of `files`, one thread, low load). The machine (8 cores / 16 threads) was shared with other jobs (1-minute load logged per run, given below), so all-core numbers are pessimistic. Relocation: two sets of 4 iterations (synthetic) or the examples' own hypoDD.inp.

ph2dt (MAXSEP 10 km, MAXNGH 10, MINLNK/MINOBS 8, MAXOBS 50; the whole synthetic cluster lies within MAXSEP; wall time includes reading and writing dt.ct, compute time in parentheses is the ph2dt call alone; 5 repeats at 1-minute load 15-38). The third case is the worst case for memory: 8,000 events within 0.1 km of each other, each with one P pick at its own station, so no pair is ever linked and every event examines all others; the original stops on it with "Increase MSTA in ph2dt.inc".

| Case | Original | 1 thread: 719f555 / cee9fac / now | 16 threads: 719f555 / cee9fac / now | Peak RSS: original / 719f555 / cee9fac / now |
| --- | --- | --- | --- | --- |
| 2,000 events, 0.59 M dts | 2.22 s | 1.61 s (0.61) / 0.54 s (0.19) / 0.68 s (0.26) | 0.86 / 0.43 / 0.48 s | 17 / 154 / 94 / 104 MB |
| 10,000 events, 2.9 M dts | 16.1 s | 20.5 s (13.5) / 4.01 s (1.31) / 4.31 s (1.46) | 5.72 / 2.38 / 2.87 s | 128 / 831 / 448 / 472 MB |
| 8,000 unlinked events | stops | 11.5 s / 6.11 s / 7.85 s | 1.73 / 1.55 / 1.75 s | – / 8 / 1,009 / 8 MB |

Bytes held by the ph2dt call itself at its peak (counted by the allocator of `src/test_alloc.rs` in a scratch test on one thread), cee9fac / now: 63.4 / 63.4 MB at 2,000 events, 312.6 / 312.4 MB at 10,000, and 1,052 / 3.5 MB in the worst case. The replay costs 10-40% of single-threaded compute time against cee9fac, and removes the memory that grew with the neighbours examined; the higher peak RSS of "now" at 2,000 and 10,000 events is the allocator's (the library holds the same bytes). Most of what the port holds at 10,000 events is its result: the dt table (72 B per differential time) and, in the `files` example, the dt.ct text.

Relocation, measured at cee9fac (3 repeats, load 5-62; the 50-event SVD row 5 repeats at load 6-14), whose relocation this version keeps: its results are bit-identical, and it changes only the NaN and subnormal branches of the chunked norm. "Before" is 719f555, "now" cee9fac:

| Case | Original | Before, 1 thread | Now, 1 thread | Before, 16 threads | Now, 16 threads | Peak RSS original / before / now |
| --- | --- | --- | --- | --- | --- | --- |
| Example 1, SVD | 0.55 s | 0.07 s | 0.07 s | 0.06 s | 0.07 s | 9 / 7 / 7 MB |
| Synthetic 50 events, SVD | 13.7 s | 0.91 s | 0.92 s | 0.55 s | 0.55 s | 57 / 18 / 18 MB |
| Example 2, LSQR | 9.13 s | 6.37 s | 2.89 s | 2.50 s | 1.19 s | 38 / 117 / 62 MB |
| Example 3, LSQR | 14.3 s | 6.39 s | 3.25 s | 3.48 s | 1.55 s | 57 / 157 / 79 MB |
| Synthetic 500, LSQR | 1.64 s | 1.47 s | 0.74 s | 0.88 s | 0.41 s | 44 / 110 / 62 MB |
| Synthetic 2,000, LSQR | 8.42 s | 7.78 s | 4.47 s | 5.07 s | 1.92 s | 171 / 415 / 216 MB |
| Synthetic 9,999, LSQR | 66.3 s | 69.7 s | 52.7 s | 48.3 s | 27.1 s | 987 / 1901 / 986 MB |

Single-threaded the port is faster than the original in every case: ph2dt 3.3x at 2,000 events and 3.7x at 10,000 (this campaign); relocation 1.26x at 9,999 events, 1.9x at 2,000, 2.2x at 500, 3-4x on examples 2 and 3, 8-15x with SVD. On all cores: ph2dt 4.6-5.6x; relocation 2.4-9x with LSQR and 8-25x with SVD. Peak RSS of relocation is about the original's at 9,999 events and 1.2-1.6x above it at medium sizes. That is the memory of the port, which holds the data, weights and rays of every differential time in f64; it says nothing about how the original stores its data.

**Python front end** (measured at 2,000 events, 30 stations, 4 threads): before the migration, reading the catalog's events through `obsplus.events_to_df` took 9.16 s and its picks 6.3 s. On the shared event tables, reading the events, origins and stations takes 0.54 s and selecting the picks 0.11 s; `catalog_differential_times` takes 0.90 s in all (560,843 rows), and `relocate` with those rows 4.3 s, most of it the relocation.

## Golden results

`tests/golden.rs` pins the full output of `ph2dt` (every table and the statistics) and the full `Relocation` (every event, cluster, station, residual and iteration column and the selection counts) on eleven cases: synthetic catalogs of 40 events (ph2dt, SVD) and 150 events (ph2dt, LSQR over more than two norm chunks); a synthetic catalog of 50 events with cross-correlation data (ph2dt with outliers near their threshold and flagged picks, the dt.cc text read back, and an LSQR relocation with both kinds of data, reweighting both); and HypoDD examples 1 and 2 (ph2dt with their dt.ct, example 1 SVD and LSQR). The 50-event case pins in CI what only the example cases reached before: cross-correlation data and weights, dt.cc parsing (including an unknown OTC) and ph2dt's outliers. Without the examples, a cc-S type weight scaled by 1.001, an outlier slack of 0.4 s instead of 0.5 s, and an unknown OTC read as 0 each fail it. Each case is checked three ways:

- **Threads.** One thread gives the same bits as four (always).
- **Tolerance pins** (always, on every platform). Every value of every column, element by element, from gzip fixtures (written with mtime 0, so the bytes are reproducible). Integers, text and flags match exactly, NaN matches NaN, floats match within 1e-7 + 4.5e-16 |x| (asserted below 1e-6 for every pinned value). Nothing is sampled or summed. The seven synthetic cases' fixtures are committed in `tests/data/golden/` (3.4 MB). The four example cases' fixtures (0.6 MB, 0.7 million values) are not in the repository: the HypoDD examples carry no licence, and the pins hold their events, stations and differential times. They are read from `ASEIS_HYPODD_GOLDEN_DIR`, else `build/reference/golden/hypodd/` of the workspace (ignored by git), and `ASEIS_GOLDEN_PRINT` writes them there. With the example data present but those pins missing, the test fails under `ASEIS_ORACLE` (naming the missing file, `ASEIS_GOLDEN_PRINT=1` and the directory to copy pins into; `missing_example_pins_fail_when_the_reference_is_required`); otherwise it notes that the example pins were skipped: the example cases then check only that one thread gives the same as four (their digests are compared, but a mismatch fails only with `ASEIS_GOLDEN_EXACT`); the oracle tests cover the examples at their tolerances either way.
- **Exact digests** of the `Debug` text (every f64 printed to round-trip) and of dt.ct, only with `ASEIS_GOLDEN_EXACT` on (the switch rule of AGENTS.md, Testing) on linux x86-64. Elsewhere a mismatch prints a note.

`ASEIS_GOLDEN_PRINT` (on by the same rule) rewrites the fixtures and prints the digests. The committed digests are 64-bit hashes, not data. The fixtures were written at commit cf4edaf and are byte-identical after the migration onto the shared core.

The pins fail for each of these changes with the exact digests off (`pins_catch_a_change_of_one_millionth`, `pins_catch_reorders_and_swaps`, `pins_catch_changes_the_old_pins_skipped`): +1e-6 on the first and last finite value of every float column (and +1 on every integer column); a reversed column; a swap of two values; a double swap that keeps every linear sum (at least eight in the synthetic cases, more with the example pins); and ±1e-6 on two values that the previous sampled pins skipped (dt `tt1[1]` and `tt1[2]` in opposite directions, `tt1[0]` with `tt2[0]`, two residuals, a cluster latitude). `pins_read_every_field` checks that every field of every table is read (and the parser on nested, empty and text values).

Measured platform noise (largest change against the fixtures over all values; no integer, text or NaN changed):

| Run | Digests changed | Largest change |
| --- | --- | --- |
| glibc without FMA (`GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`) | 0 of 10 | 5.6e-17 |
| OpenLibm (`LD_PRELOAD` of Julia 1.10's libopenlibm) | 6 of 10 (not dt.ct or the example ph2dt) | 3.7e-11 (example 1 LSQR iteration log) |
| OpenLibm without FMA | as OpenLibm | 3.7e-11 |
| `hypot` in extended precision (`hypotl` shim) | 6 of 10 | 4.9e-11 |

The tolerance is at least 2,000 times the largest change measured.

## Migration onto the shared core

The crate and its binding moved onto `aseis_core` (time, geo, stats) and the binding helpers of `aseis-py/src/common.rs`; the Python layer onto `aseis.core` (event tables, picks, stations, outputs, defaults, warnings). The Rust results are unchanged: the golden fixtures and digests are the same bytes (`tests/golden.rs`), and `aseis_core`'s tests compare its time functions with the port's former ones. The Python layer was compared with commit cf4edaf (its own `src/aseis` and extension, built apart) on the same catalogs: a 12-event synthetic catalog (SVD and LSQR) and variants with repeated pick ids, unknown stations, several origins, uncertainties of NaN, inf and below 0, arrival weights, events and picks without ids, repeated events, out-of-range times, S without P, and `inplace` both ways. Where no change below applies, relocated locations agree to 2.6e-9 m, origin times exactly, SVD errors to 1.5e-11 relative and the differential times exactly (the same rows, times and weights); the input is unchanged without `inplace` and is the result with it, before and after. The deliberate changes:

- **Pick weights** (changelog: results change for catalogs whose picks have uncertainties above 0.05 s or arrival weights other than 1). A pick weighs the `time_weight` w of its arrival at the event's reference origin when finite, else 1 (the shared rule of `aseis.core.relative`). Before, the weight came from the pick's uncertainty: 1 up to `reference_uncertainty` (0.05 s), then `(0.05 / uncertainty)^2`; that keyword is gone (an unexpected-keyword TypeError). Upgraders are told at run time: a `PickWeightChangeWarning` (a `HypoddWarning` and a `FutureWarning`) is shown once per session when some pick of the catalog weighs otherwise than under the rule before (`test_pick_weight_change_is_announced_once`). The picks are passed within the catalog, with their arrivals (whose `time_weight` weighs them); `picks=` is not a keyword. Measured: synthetic picks have uncertainties of 0.02 s and no arrivals, so both rules give 1 and the results are the same. With uncertainties of NaN, inf, -0.1 and 0.2 s on one event, 67 of 1,459 weights change (to 1) and locations move by up to 5.3 m horizontally and 10.5 m in depth; with arrival weights of -0.5, 0, 2 and 0.5, ph2dt keeps 1,392 instead of 1,459 rows (negative weights are its flag of picks to use always) and locations move by up to 28 m. Tests: `test_phase_and_weight_fallbacks`, `test_negative_arrival_weights_flag_picks`, `test_unknown_keywords_are_errors`.
- **Negative weights**, one rule in every path. OFR 01-113 (user guide, A.3.2 and section 2): pick weights run from 0 to 1, weights below 1e-5 are not used, and "Ph2dt uses negative values of WGHT as a flag indicating that this reading should be selected"; flagged readings are used in addition to the MAXOBS pairs. The guide gives the dt.ct and dt.cc WGHT as 0 to 1 and says nothing of negative ones there. So: (1) ph2dt (the port, and the oracle's phase.dat) keeps a pick's flag and weighs a pair (|w1| + |w2|) / 2 (black box, *ph2dt* above); its dt.ct weights are never negative. (2) A negative weight in a differential time table (`catalog_dt`, `cross_dt`) is not used by hypoDD: probed on the black box, a dt.ct with every other weight negated kept the 1,459 rows in its read counts but used only the 716 positive ones (hypoDD.res), the same as weights of 9e-6. The port does the same (`MIN_DATA_WEIGHT`) and now names those rows in a `DataDroppedWarning` (`test_negative_weights_of_the_core_table_are_named`, `test_unknown_differential_time_rows_are_dropped`). (3) `aseis.core.relative.catalog_differential_times` (and `dt_table`) weighs a pair (|w1| + |w2|) / 2 too, since core round 5b, so its weights are never negative and its table is used whole (0.5 for picks of -0.5; before, (w1 + w2) / 2 gave -0.5 and every row was dropped with that warning). The table cannot tell which pick was flagged, so HypoDD cannot apply ph2dt's always-use rule to it; the warning now fires only for a table that really holds negative weights (`test_negative_weights_of_the_core_table_are_named`). (4) The writers keep the sign: phase.dat weights that four decimals would print as 0 (such as -0.00001, which read back as an unflagged -0.0) are written in full, by the port (`io::tests::phase_weights_keep_their_sign`) and by the reference wrapper (`test_tiny_negative_weights_keep_their_flag`: before, the oracle lost the flags and failed where the port relocated). dt.ct weights keep ph2dt's four decimals (`F6.4`-like), as the original writes them.
- **Coordinates read exactly.** Origins reach HypoDD as given. obsplus's `events_to_df`, read before, changed 6 of the 12 synthetic longitudes by one unit in the last place, which is the whole of the 2.6e-9 m above (`test_longitudes_are_read_exactly`).
- **Repeated events** get the shared table id `<id>#2` and are relocated; before, they were a ValueError ('event ids must be unique') (`test_repeated_events_are_numbered`).
- **Events and picks without ids** get content ids (`smi:local/aseis/event/<digest>`) and are used; before, an AttributeError (`test_events_and_picks_without_ids`).
- **A preferred origin of another event** is not followed: the event starts from its own last origin. Before, obsplus resolved the id globally and the event started from the other event's origin (in the comparison it then was not relocated; now it is) (`test_preferred_origin_of_another_event`).
- **Times beyond datetime64[ns]** (after 2262): the pick or origin is left out of the tables with the shared `TimeOutOfRangeWarning`, and an event whose reference origin it was is left out with the shared `EventSkippedWarning` (no row in `relocate_tables`; unchanged in the output). Before, obsplus clipped the time to 2262 with a `TimeOverflowWarning`, the event was not relocated and got a comment (`test_times_out_of_range`).
- **Repeated pick ids** within an event: the first pick is kept with the shared `DuplicateWarning` (before: the same selection with a plain `UserWarning`) (`test_repeated_pick_ids_keep_the_first`).
- **Inputs and outputs.** `relocate`, `relocate_tables` and `catalog_differential_times` take anything `aseis.core.tables.to_tables` reads (ObsPy or obsplus pydantic catalogs or events, `EventTables`, a mapping of DataFrames); obsplus `events_to_df` frames and the `picks=` keyword are gone (a TypeError says how to pass a table input). `relocate` returns the input's kind (no keyword changes the return type), and with `inplace` changes the input; results share unchanged objects with the input (before, the old origins were copied) (`test_tables_in_and_out`, `test_inplace_and_shallow_copies`, `test_inplace_tables`, `test_table_and_type_errors`). Parameters are checked before the catalog is read (`test_parameters_are_checked_before_the_catalog_is_read`).
- **Result column names** (shared with GrowClust): `relocate_tables`'s `vertical_uncertainty` is now `depth_uncertainty` (the origins table's name), and new columns `n_dt_p` and `n_dt_s` count all P and S differential times used (cross-correlation plus catalog), as GrowClust's do. The split counts keep their names (`n_cc_p`, `n_cc_s`, `n_ct_p`, `n_ct_s`), and the rms residuals by data kind (`rms_cc`, `rms_ct`) stay apart from GrowClust's by phase (`rms_p`, `rms_s`), which are different quantities (`test_tables_in_and_out`, `test_result_columns_shared_with_growclust`).
- **Differential time table.** `catalog_differential_times` returns the shared columns `DT_ALL_COLUMNS` (`cc` NaN, `kind` "ct") and its own pick ids and travel times; event ids are the table ids (`test_differential_times_match_the_core_table`). A `kind` given in `catalog_dt` or `cross_dt` must match the keyword ("ct" and "cc"): rows of the other kind are a ValueError naming the keyword to pass them to. A kind inferred from `cc` (no column, or a missing value) is not checked, since a cross-correlation table without `cc` reads as catalog times (`test_rows_of_the_other_kind_are_refused`). The cluster counts `n_cc_*` and `n_ct_*` come from hypoDD's data, by keyword, so `kind` does not change them.
- **Warnings.** `EventSkippedWarning` and `NotRelocatedWarning` also subclass the shared `EventSkippedWarning` and `LocationFailedWarning`; `HypoddWarning` subclasses `AseisWarning`. Picks and differential times at stations without coordinates are a new `MissingStationWarning`, which subclasses the shared `MissingStationWarning` (as in GrowClust, Hypoinverse and NonLinLoc); `DataDroppedWarning` keeps the differential times of unknown events and those with negative weights (`test_warnings_subclass_the_shared_kinds`, `test_skipped_events_dropped_data_and_failures`, `test_unknown_differential_time_rows_are_dropped`).
- **Text columns** of the binding (cluster messages, station codes read from station.dat, hypoDD.res and hypoDD.sta) are pyarrow `large_string` arrays, as `common::Columns::put_str` makes text in every aseis binding and as NonLinLoc documents for `search_info` (conventions item 14). Before, they were numpy `str` arrays. Every binding that takes station codes (`format_stations`, `parse_phase`, `format_phase`, the dt.ct and dt.cc readers and writers, `format_res`, `format_sta`) takes such arrays back, as well as pandas `str` Series, lists and numpy `str` arrays, through the shared `common::Strings::extract_valid`; nulls (`None`, a missing value) are a ValueError. `relocate_arrays` documents how to compare its `message` column (a pyarrow scalar never equals a `str`). The `aseis.hypodd.io` readers return pandas `str` columns (`test_text_columns_go_back_into_the_bindings`, `test_ph2dt_borrows_inputs_and_moves_outputs`, `test_hypodd_io.py`).
- **Thread pool.** All parallel work runs on aseis's pool (`common::detach`). `format_dt_ct` ran on rayon's global pool before (it was not detached at all) and now runs on aseis's (`test_runs_on_the_aseis_pool`, one case per parallel entry point; a probe build with `py.detach` in ph2dt failed every case that calls ph2dt).
- **travel_times limit** (see *Limits*).
- **Reference wrapper.** `aseis.reference.hypodd` writes the run files by its own code from the catalog's ObsPy objects (pydantic catalogs converted): reference origins, magnitudes, picks, and the arrivals that weigh them and give a phase to picks without a hint (the last arrival of the reference origin naming a pick counts; a repeated pick resource id keeps its first pick, before any station or phase selection, as in `aseis.core`; `test_reference_keeps_the_first_of_repeated_pick_ids`), not through `aseis.core.select` as the port does. Shared are the defaults, the event numbering of `aseis.core.relative.event_numbers`, the station codes, `check_differential_times` and the output through `aseis.core.tables`. `test_arrival_weights_match_the_reference` runs it on a catalog whose arrivals carry the weights (flagged ones too), with picks named by two arrivals, picks without a hint and a later origin of zero weights: ph2dt chooses the same rows with the same weights (to dt.ct's 1e-4) and the relocations agree to 2.0 m and 1.4 m. Changing `phase_picks` to take the first arrival of a pick fails it. The wrapper also keeps a catalog table's `travel_time_1` and `travel_time_2` columns for dt.ct (they were dropped by the table check, so it wrote dt and 0), checked against `dt` as the port checks them (`test_reference_reads_travel_time_columns`).
- **depth_uncertainty** of `relocate_tables` (and the horizontal and time uncertainties) is HypoDD's error: 1.96 standard deviations, the half-width of a 95% confidence interval, from the solution covariance (SVD; LSQR's standard errors with `lsqr_errors`), relative within the cluster (see *hypoDD weighting and solution*). The same column of GrowClust holds a bootstrap MAD. The docstring says so; `relocate` writes the errors with `confidence_level` 95 (`test_errors_reach_the_catalog`).
- **differential_time_columns** (reading `catalog_dt` and `cross_dt`) looks event ids and station keys up once per distinct value (pandas factorize) instead of per row in Python: 0.65 s to 0.09 s at 326,741 rows (2,000 events, 16 stations; half of what remains is the shared table check), with identical columns.
- **Core round 5 helpers** replace local copies: `aseis.core.select.pick_weights`, `aseis.core.times.epoch_seconds` (event times; the nearest float64, one rounding where the local copy rounded twice), `aseis.core.relative.dt_events` (the event lookup of `catalog_dt` and `cross_dt`) and `aseis.core.relative.dt_table` (the table of `catalog_differential_times`, from ph2dt's pick rows and pair weights). Picks are not read (`to_tables(..., read_picks=False)`) where nothing uses them: `relocate` and `relocate_tables` with a `catalog_dt` or without catalog data, unless the output is built from the tables (`output="tables"` or a tables input), which carries the picks; and the reference wrapper's output tables (`test_picks_are_read_only_where_needed`).
- **Documentation round.** `CLUSTER_STATUS` names the `status` codes of `relocate_arrays(...)["clusters"]` (0 relocated, 1 not selected by `cluster`, 2 failed), built from the crate's `cluster_status` constants, and the clusters table's columns are documented (`test_cluster_status_codes`, `test_cluster_status_of_a_relocation`). The ph2dt keywords other than `max_distance` given with `catalog_dt` or `use_catalog=False` do nothing, as before, and now a `HypoddWarning` names them; a warning rather than a ValueError, so that one set of keywords can serve calls with and without `catalog_dt` (`test_ph2dt_keywords_without_ph2dt_are_announced`). `DEFAULTS["solver"]` ("lsqr") is `relocate_arrays`'s default; the `DEFAULTS` comment now says that `relocate` and `relocate_tables` choose by the number of events when `solver` is None. The `relocate` and `relocate_tables` docstrings have numpydoc `Raises`, `Warns` and `Notes` sections, a typed `Returns`, and one-line parameter groups, which griffe parses without errors.

## Tests that kill seeded mutations

Each of these source mutations was applied in turn and made at least the listed tests fail:

| Mutation | Killed by |
| --- | --- |
| SVD constraint rows 0..4 → 0..0 | `relocate::tests::zero_type_weights_suspend_data_for_one_set` |
| LSQR damping × 2 | example 1 LSQR, example 2, example 3, synthetic |
| LSQR damping × 0.5 | example 1 LSQR, example 2, synthetic |
| Hard residual cutoff instead of the tricube | `relocate::tests::weighting_functions` |
| Origin-time correction sign | example 1 LSQR and SVD, example 2, example 3 |
| P/S tie at MAXOBS reversed | `example_ph2dt_matches_oracle` |
| Origin time = catalog − tau | `relocate::tests::origin_times_follow_the_data` |
| SVD constraint rows 0..3 | example 1 SVD |
| Error scale 2.5 | example 1 SVD, `example1_svd_error_scale` |
| Degrees of freedom M instead of M − 4N | `example1_svd_error_scale` |
| Removal threshold `weight <= 0` | `relocate::tests::residual_removal_threshold_is_permanent` |
| Distance cutoff not permanent | `relocate::tests::distance_cutoff_removal_is_permanent`, `distance_cutoff_removes_unlinked_events` |
| SVD rank cut `s == 0` | `solver::tests::rank_cutoff_bounds_the_solution`, `rank_cutoff_truncates_small_singular_values` |
| Error scale 2.0 | `example1_svd_error_scale` |
| Sources not moved off layer tops (`source_depth` call removed) | `example2_hypodd_lsqr_statistics` (iteration 1) |
| Tricube of the residual minus the class median | `relocate::tests::reweighting_uses_uncentred_residuals`, `reweighting_cutoff_ignores_unweighted_rows` |
| MAD over all residuals of the class, weighted or not | `relocate::tests::reweighting_cutoff_ignores_unweighted_rows` |
| Shallowest source depth 0.02 km | `relocate::tests::shallow_and_boundary_sources` |
| hypoDD.res a-priori and final weights swapped; separation in km | `output::tests::writers_reproduce_oracle_lines` |
| dt.ct travel times swapped; event.dat EH and EZ swapped | `io::tests::writers_reproduce_oracle_lines` |
| hypoDD.loc EZ in km; hypoDD.sta RCC and RCT swapped | `output::tests::writers_reproduce_oracle_lines` |
| Binding copies `events['time']` (relocate), `stations['latitude']` (ph2dt) or `cross_dt['dt']` | `test_relocate_borrows_inputs_and_moves_outputs`, `test_ph2dt_borrows_inputs_and_moves_outputs` |
| ph2dt ring search: emitting one ring late; one ring too few; east distance not wrapped; one east side of a ring dropped; whole z columns inside the shell; largest instead of smallest cosine of latitude | `ph2dt::tests::ring_search_matches_a_full_sort` |
| dt.ct writer: station codes padded by bytes; no fallback near rounding ties | `io::tests::dt_ct_writer_matches_plain_formatting` (and `fixed_point_matches_the_formatter` for the second) |
| dt.ct writer: large-value fallback from 1e18 instead of 1e9 scaled units | `io::tests::fixed_point_matches_the_formatter` |
| ph2dt ring search: no rounding slack (`slack = 0`); slack added instead of subtracted | `ph2dt::tests::ring_search_matches_a_full_sort_on_lattices` |
| ph2dt pass 1 keeping each event's examined neighbours (the code of commit cee9fac) | `ph2dt::tests::memory_is_bounded_by_the_output` (16.8 MB against a 0.55 MB cap) |
| Head-wave pruning by `1.2 x delta / v` | `velocity::tests::head_waves_are_never_missed` |
| `NORM_CHUNK` 1,024; chunk sums in reverse order | `tests/golden.rs` (exact digests, `ASEIS_GOLDEN_EXACT=1` on linux x86-64) |
| LSQR damping x 1.001; ph2dt pair weight x 1.0000002 | `tests/golden.rs` tolerance pins (digests off) |
| Norm chunks sized by the thread count in `DdSystem::apply_update` | `tests/golden.rs::outputs_match_golden_results` (1 against 4 threads) |
| Chunk norm by the reciprocal of a subnormal maximum (no division fallback) | `solver::tests::chunked_norm` |
| cc-S type weight x 1.001; ph2dt outlier slack 0.4 s; dt.cc unknown OTC read as 0 (no example data) | `tests/golden.rs` tolerance pins of the 50-event cross-correlation case |
| phase.dat weights always with four decimals (port; reference wrapper) | `io::tests::phase_weights_keep_their_sign`; `test_tiny_negative_weights_keep_their_flag` |
| `travel_times` wrapper without its broadcast check; the check applied to stored inputs too | `test_broadcast_rays_are_bounded_before_any_copy` (an abort under a 6 GB address-space limit); slow `test_stored_inputs_are_not_limited` |
| Station codes taken only as a sequence of str | `test_text_columns_go_back_into_the_bindings` |
| `write_runs` joining its parallel groups in reverse | `test_thread_count_does_not_change_results` (dt.ct of 17,632 rows against eight copies of 2,204) |
| `aseis.core.select.phase_picks` taking the first arrival of a pick | `test_arrival_weights_match_the_reference` |
| Reference wrapper writing dt and 0 instead of the travel time columns | `test_reference_reads_travel_time_columns` |
| No warning for negative table weights | `test_negative_weights_of_the_core_table_are_named`, `test_unknown_differential_time_rows_are_dropped` |
| `n_dt_p` from the catalog counts alone | `test_result_columns_shared_with_growclust` |
| `MissingStationWarning` not a shared `MissingStationWarning` | `test_warnings_subclass_the_shared_kinds` |
| No `PickWeightChangeWarning` | `test_pick_weight_change_is_announced_once` |
| Origins without `depth_errors.confidence_level` | `test_errors_reach_the_catalog` |
| `travel_times` checking stored inputs by their non-zero strides (not the bytes they span) | `test_the_ray_limit_counts_stored_memory` (overlapping and 2-d window views) |
| `travel_times` converting inputs to float64 before the ray check | `test_broadcast_rays_are_bounded_before_any_copy[float32]` (a 32 GiB allocation) |
| Reference wrapper without the first-occurrence rule for repeated pick ids | `test_reference_keeps_the_first_of_repeated_pick_ids` (5.0232 s against 4.5232 s) |
| Picks always read; never read for `relocate` with `catalog_dt` (also when the output is built from the tables) | `test_picks_are_read_only_where_needed` |
| No check of a given `kind` against `catalog_dt` / `cross_dt` | `test_rows_of_the_other_kind_are_refused` |
| `DataDroppedWarning` for negative weights shown for every table | `test_negative_weights_of_the_core_table_are_named` |
| No warning for type weights of −9; the warning for every type-weight column, data given or not | `test_type_weights_of_minus_nine_are_announced` |
| No warning for ph2dt keywords with `catalog_dt` or `use_catalog=False` | `test_ph2dt_keywords_without_ph2dt_are_announced` |
| Negative MAXDIST accepted | `ph2dt::tests::flagged_weights_outliers_and_filters`, `test_max_distance_signs` |
| DIST 0 read as no limit | `relocate::tests::selection_filters`, `test_max_distance_signs` |
| Missing example pins only a note under `ASEIS_ORACLE` | `tests/golden.rs::missing_example_pins_fail_when_the_reference_is_required` |
| ph2dt MINOBS tested on the observations written; strong neighbours counted on them | `ph2dt::tests::flagged_weights_outliers_and_filters`, `neighbour_limits_and_max_obs`; `ph2dt_min_obs_counts_observations_before_max_obs`, `ph2dt_min_obs_above_max_obs_matches_oracle` |

## Unknowns and deviations

- **Example 3 divergence.** The individual-event differences listed above, from iteration 4 on, and the difference in cc data kept at iteration 11 (96% printed vs 96.6%), are not explained.
- **LSQR errors.** They do not match the oracle (see above).
- **Duplicate picks in ph2dt.** The port does not reproduce the oracle's repeated observations.
- **MINOBS from 18 to 22 with flagged picks.** A few pairs at near-tied separations differ (see "MINOBS above MAXOBS").
- **Diagnostic columns.** RMSST (the largest station RMS) agrees in most iterations but not all. The oracle's exact definition is not known.
- **Single vs double precision.** The oracle works in single precision. Bitwise agreement is therefore impossible, and near-ties (neighbour ranking, cutoffs) can flip. The port is double precision throughout.
- **Differences at 500 events.** With every default (`test_500_events_match_the_reference`, `ASEIS_SLOW_TESTS=1`, about 100 s), port and oracle agree to 2.97 m horizontally, but two poorly constrained depths differ by 15.1 m. Cause (found from outside the binaries): the inputs differ. The oracle's ph2dt prints dt.ct to 1 ms, so its differential times are rounded (0.41 ms RMS, up to 1.10 ms, from the port's unrounded ones), and the observation sets differ at near-tie neighbours (151,774 in common, 133 only in the port's, 82 only in the oracle's). Given the oracle's dt.ct, the port agrees to 0.82 m and 1.61 m, and switching the port alone between the two inputs moves some depths by more than 5 m (15 m at most). The test bounds the port's own ph2dt against the oracle's (the observation counts and the time differences), the relocations from both inputs, and that input sensitivity, each by the cap rule; it does not check a per-event cause predicate, which would follow from the other assertions. It is a sensitivity of weakly constrained LSQR depths to millisecond input rounding, not a defect.
- **Chosen, not observed.** The SVD rank threshold (1e-10 of the largest singular value) and the constraint-row weighting. Scaling the constraint weight by 10 or 100 changes example 1 by < 1 m; scaling it by 0.1 changes it by 90 m.
