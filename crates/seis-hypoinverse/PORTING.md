# Porting notes: Hypoinverse 1.41

This crate rewrites the earthquake location engine of Hypoinverse 1.41 (Fred Klein, USGS; `vendor/hypoinverse/source`) in Rust. It follows the original routines `hyloc.for` (iterations), `hytrl.for` (trial hypocenter), `hysol.for` (SVD solution, errors), `hytra.for`/`hytrh.for`/`hytrt.for`/`hylin.for`/`linv.for`/`linvol.for` (travel times), `hylst.for` (gap, closest distance, residual output), `hydatum.for` (depth datum) and `QUALITY` in `hysum.for`. Everything not listed below is intended to match the original within the tolerances of the differential tests.

All arithmetic is f64 (the original is mostly single precision with some integer and INTEGER*2 storage).

## Scope

Ported:

- Velocity models CRH (layers), CRT (travel-time table), CRL (linear gradient) and CRV (gradient layer over a half space); S from a P/S ratio (POS) or a separate S model (SAL-style `SModel::Model`).
- Travel times, derivatives and takeoff angles; station P delays, S delays (explicit, or P delay times the P/S ratio).
- Weight codes 0-9 with configurable code weights (WET), S weight factor, station weights.
- Distance weighting (DIS and the initial DI1), residual weighting (RMS), weight normalization.
- Trial hypocenter (hytrl), fixed depth (ZTR fix or per-event `-`), fixed hypocenter (`X`) and fixed hypocenter and origin time (`O`), several trial depths per event.
- SVD solution with damping (DAM), step limits, moving back when the RMS increases, the air-quake guard, convergence tests (MIN), error ellipsoid, ERH/ERZ, covariance, importance, number of free parameters.
- Event statistics: RMS, weighted P and S counts, valid readings, gap, closest distance, remarks, HYPO71 quality, depth datum and geoid depth.
- File readers and writers for station format #2, delays, CRH and CRT models and Y2000 archive phase files (header, phase lines, terminator with trial and fix codes), and assembly of read files into flat arrays (`formats::build_dataset`). The writers produce input files for the original; they are not the original's output writers.

Out of scope (not ported): magnitudes (duration, amplitude, coda), the command language and `.hyp` command files (configuration is the `Config` struct), multiple models and model regions (one `CrustModel` per call), the CRE/CRV-with-regions and other model types (only the four above), alternate (ALT) station lists, first-motion handling, station history/calibration files (`.cal`, `.fmc`), the output writers (archive with results, print, summary files), the geoid depth option `GEO` (both depths are reported instead), Y2000 shadow records, and station-history lookup by date.

## Legacy mode

`Config::legacy_hypoinverse141` (default `false`; `seis.locate.hypoinverse.legacy.locate` in Python) restores the precision accidents and bugs listed below, so that results can be compared with the original more closely or reproduce old catalogues. Legacy mode restores only what the `legacy:` notes in nine headings name; everything else in this section stays as in the default mode.

`tests/locate.rs::legacy_mode` checks that legacy mode changes the solution by a small amount (between 1e-4 and 0.1 km), returns integer azimuths and P travel times in whole hundredths of a second. The differential tests run every case in both modes; legacy mode has tighter tolerances (below).

## Deliberate differences

Each entry gives the original location, the reason and the test that demonstrates it.

### Calculated travel times are not truncated to 0.01 s (legacy: truncated)

- Original: `hyloc.for`, `MTCAL(IM)=100.*A(IM,2)` stores calculated times in INTEGER*2 hundredths (truncation), and residuals are computed from the truncated value (`R(IM)=.01*(TEMP2-(MTCAL(IM)*PSFAC+PSB)-DLY)-T1`).
- Reason: an accident of storage. Truncation biases calculated times by -0.005 s on average, makes residuals discontinuous in the hypocenter and is a frequent cause of different stopping points. Rust uses the exact time.
- Effect and tests: residuals of the original are about +0.005 s larger; with the origin time free the bias goes into the origin time, with a fixed origin time it stays in the residuals. Covered by the default tolerances of `tests/differential.rs` and `tests/testone.rs`; legacy mode truncates (`tests/locate.rs::legacy_mode`) and matches with the tighter legacy tolerances. Where the depth is poorly resolved, the truncation and the integer azimuths of the next entry can move the iteration at which the RMS settles, and so the depth: on case study 08's files the default mode stops at iteration 21 and legacy mode and the original at 19, 0.16 km apart (see "Reference inputs and the stop test").

### Exact azimuths and station coordinates (legacy: integer azimuths, coordinates in 0.01 minutes)

- Original: azimuths are stored in integer degrees (`KAZEM`, `hyloc.for` lines 103 and 254-258) and used for the derivatives, the gap (`hylst.for`) and the output; station coordinates are stored as degrees and 0.01 minutes (`hysta.for`).
- Reason: precision accidents. Rust uses floating-point azimuths and coordinates as given. Legacy mode truncates azimuths to integers (signed, within (-180, 180] as `KAZEM`) and rounds station coordinates to 0.01 minutes.
- Tests: azimuth and gap tolerances of 2 degrees (1 in legacy mode) in `tests/testone.rs` and `tests/differential.rs`; `tests/locate.rs::legacy_mode`; `tests/locate.rs::legacy_rounds_station_coordinates` (stations off the 0.01-minute grid: legacy distances are those to the rounded coordinates, default distances those to the given ones). The synthetic station files are written with coordinates rounded to 0.01 minutes so both programs see the same stations.

### Exact angle constants (`utmcal.for`, `hybda.for`)

- Original: `utmcal.for` converts degrees to radians with `DATA DEGRAD /.0174532/` (relative error 5e-6), and `hybda.for` sets `PI` to 3.14159 and `RDEG` to 57.2958 for azimuths and takeoff angles.
- Reason: precision accidents. `DEGRAD` moves projected positions by up to 3.3e-6 of the distance (1.5 m at 465 km, 0.25 m at 100 km, or 0.04 ms of travel time), far below the archive precision (0.1 km, 0.01 s) and the original's single-precision arithmetic; `RDEG` is off by 4e-7. Rust uses exact constants in both modes. Legacy mode does not restore them: their effect is smaller than that of the original's single precision, and like it shows only where a truncated value lies next to a step ("Single precision in the original").
- Tests: `utm::tests::matches_utmcal` compares the projection with the values of the original `utmcal.for` at up to 465 km, within 4e-6 of the distance.

### Single precision in the original (`hytrh.for`, `hyloc.for`; both modes)

- Original (Hypoinverse 1.41): most variables are `REAL*4`. `HYTRH` shoots a direct ray until it lands within 0.02 km of the station and corrects its time for the rest. Its times differ from those in double precision by 1e-7 to 1e-5 s for most rays, and by 1 to 6 ms for some that leave almost horizontally, where `SQRT(1.-USQ)` keeps few digits. `hyloc.for` then truncates the time to 0.01 s (`MTCAL`) and the azimuth to a degree (`KAZEM`).
- Rust computes in double precision in both modes. Legacy mode truncates the same quantities, but of the double-precision values.
- Effect: a time next to a hundredth is truncated to the one below in one program and the one above in the other, which moves the residual by 0.01 s and the RMS by about 0.001 s, the size of the stop test's `DRQT`. Where the depth is poorly resolved, legacy mode and the original then stop at different iterations, up to a few km apart. Legacy mode follows the original when that is compiled in double precision (`-freal-4-real-8`) with exact angle constants ("Exact angle constants"), and follows the single-precision original when it is given that one's truncated values (2026-12-23, "Reference inputs and the stop test").
- Tests: `tests/stop_test.rs::a_time_near_a_hundredth_moves_the_stop`.

### Azimuth of a station due north or south (`hyloc.for`)

- Original: `hyloc.for` line 102, `IF (XSUTM*YSUTM .NE. 0.) KTEMP=RDEG*ATAN2(-XSUTM,YSUTM)`, leaves the azimuth at 0 when either grid offset is 0. `XSUTM` is 0 when the single-precision longitudes of station and epicenter are equal, that is for a station within about half a metre of due north or south. `YSUTM` of a station due east or west is 0 only on the equator (elsewhere the northing includes the `BIGA2/2` term).
- Reason: a guard against `ATAN2(0, 0)` that also catches real directions. Rust computes the azimuth in both modes (180 degrees for a station due south).
- Effect and tests: that reading's azimuth, and the gap, differ. `utm::tests::north_and_east`; the cause `DueSouth` of `tests/differential.rs` (see "Large cases"), for example event 1993 of `catalog_trial_layered_large` (a station 3.4 km due south: the original's azimuth is 0 instead of 180, and its gap 75 instead of 149 degrees).

### Error-axis azimuths in [0, 360) (`hysol.for`)

- Original: `hysol.for` turns an upward error-ellipsoid axis down by adding 180 degrees to its azimuth, so an axis pointing due south and up gets 360.
- Reason: seis's azimuths are in [0, 360) (`docs/about/conventions.qmd`, Angles); the port gives 0 for that axis.
- Effect and tests: only an axis with an east component of exactly 0, and one that is vertical but for rounding (horizontal part up to 1e-12 of the vertical one), whose azimuth is 0. `seis_core::geom::tests::trends_and_plunges`.

### CRL source depths are below sea level (`hylin.for`; legacy: below the reference elevation)

- Original: `hylin.for` passes `LINV` the source depth below sea level `Z1`, but `LINV` expects the depth below the reference elevation, `Z1+ELEVMX`, as the other model types and the manual's CRL description use.
- Reason: bug fix. With a non-zero reference elevation the original CRL model is shifted by the reference elevation.
- Tests: `travel::gradient::tests::linear_gradient_matches_analytic` (analytic times with a 0.9 km reference elevation, and legacy times equal to default times of a source 0.9 km shallower), `travel::tests::rejects_bad_arguments` (legacy rays of the public `VelocityModel::legacy_ray`), and `tests/differential.rs::gradient_crl_matches_original_crv`, which locates with a Rust CRL model and the original with the equivalent CRV model (same gradient layer over a deep half space) and finds agreement; it also asserts that legacy mode matches fewer than half as many events. `gradient_crl` compares Rust and original CRL with a zero reference elevation, where the bug has no effect.

### CRT depth interpolation uses the depth grid (`hytrt.for`; legacy: distance grid)

- Original: `hytrt.for` line 65 tests `GD2(MD)` (the second distance section exists) where it should test `GZ2(MD)` (the second depth section exists) to decide the depth interpolation branch.
- Reason: bug fix; for tables with a second distance section but a single depth section the original uses a non-existent depth section.
- Tests: `travel::table::tests::single_part_grids`, `interpolates_gradient_times` and `far_distances_without_deep_depths` (legacy mode with an empty deep section); `tests/differential.rs::table_crt` (two sections in both, where the two tests coincide).

### Direct-ray search in layered models finishes the bracket (`hytrh.for`; legacy: midpoint)

- Original: `hytrh.for` loop 170 shoots up to 25 rays by false position and then takes the midpoint of the bracket (label 180) even when the bracket is still wide. With one end of the bracket fixed, false position converges slowly for sources just below a layer top, and the midpoint ray can miss the station by several kilometres (0.08 s early in the test case).
- Reason: convergence accident. After the 25 rays, Rust continues by bisection until the ray is within the original's 0.02 km of the station (or nearly horizontal and short of it, see the next entry). Rays that the original finds are unchanged. Legacy mode stops at the midpoint.
- Tests: `travel::layered::tests::slow_false_position_is_finished` (the default time is more than 0.07 s later than the legacy time) and the property `random_models_match_brute_force`.

### A trial ray beyond the station does not make the direct ray horizontal (`hytrh.for`; legacy: any after 10 rays)

- Original: in loop 170, any trial ray after the tenth with a sine above 0.9999 in the source layer ends the search (`IF (LL.GT.10 .AND. U.GT..9999) GOTO 190`), and the direct wave becomes the wave along the top of the source layer. From a source on a layer top, or a few metres below it, almost every trial ray is that flat, also those that come up beyond the station, whose own ray is steeper. The wave along the top does not reach such a station (it is within the critical distance): its time is early, its takeoff angle 90.3 degrees and its depth derivative 0.
- Reason: the search ends on a ray that is not the station's. In Rust a flat trial ray ends it only when it falls short of the station, so that the station's ray is flatter still; the bisection of the entry above has the same test. Rays found with a sine above 0.9999 still become the wave along the layer top (see "Kept as in the original"). Legacy mode takes any flat ray after the tenth.
- Effect, in random models of 2 to 5 layers with stations at 0-120 km: for a source on a layer top 2.5% of the times were more than 7 ms early (more than the 0.02 km of the search allows), by up to 0.32 s; 0.5-1 m below it 1.0%, by up to 0.13 s; 2-5 m below it 0.06%, by up to 0.03 s; none from 10 m down. Within 1.2 times the critical distance of the layer top 15% were early for a source on it, and 27% had a takeoff angle wrong by more than 5 degrees (up to 43), with `dtdr` wrong by up to 0.05 s/km and `dtdz` by up to 0.15 s/km. A depth held on a layer top is such a source. Now no time from a source on a layer top or up to 50 m below one is more than 7 ms off in these models (an independent scan of 2,000,000 found 5, 10-50 m below a top and at most 8.2 ms off, where the old rule had 4), and at most 0.03% of the takeoff angles more than 5 degrees (the 0.02 km of the search again). With 200 synthetic events on the 15 km layer top and the depth held there, the epicentres were up to 105 m off (median 45 m), now 3.7 m (1.1 m). Four catalogs of 300 events 1-20 km deep with trials near the truth do not change. Trial depths on a layer top matter more: of 200 events 1-20 km deep with exact picks, 20 stations within 60 km and one trial depth on a layer top, 87% (top at 4 km) and 76% (top at 5 km) never left the trial depth, and 76% and 65% ended more than 1 km off in depth, in the old default mode and in hyp2000 alike; now 63% and 46% stay and 54% and 39% are more than 1 km off. With the stations within 30 km, 5.5% stayed and 4.5% were more than 1 km off; now 0.5% and none. What remains has another cause: see "A free trial depth near a layer top starts below it".
- Tests: `travel::layered::tests::a_trial_ray_beyond_the_station_is_not_taken_as_horizontal` and the property `sources_below_a_layer_top_match_brute_force`.

### The ray in a half space alone is straight (`hytrh.for`; legacy: searched)

- Original: `hytrh.for` takes the straight ray of a source in the top layer only if there is a layer below (`IF (JL.EQ.NL) GOTO 100`). In a model of one layer it searches the ray as from a lower layer, with `TKJSQ=TKJ**2+0.000001`, which adds 1 m to the depth in the sine of the ray but not in the time. Stations next to a shallow source are early, and a source at the surface divides 0 by 0 (`XLIT=DX*TKJ/Z1`).
- Port: the straight ray, as in the top layer of any other model.
- Effect, at 5 km/s, from `HYTRH` called alone: a source 1 m deep reaches a station at 50 m in 7.1 instead of 10.0 ms, one 2 m deep a station at 100 m in 17.9 instead of 20.0 ms, one at the surface gives NaN (0 in legacy mode). For a source 10 m deep it is below 1 ms. Farther than some 70 times the depth the original takes a horizontal ray (below), early by `z^2 / (2 dx v)`: 1.2 ms for a source at 1 km and a station at 80 km.
- Test: `travel::layered::tests::half_space_and_special_cases`.

### Adjacent layers of equal velocity are merged (`hycrh.for`, `hytrh.for`)

- Original: `hycrh.for` (HYCRH) refuses only velocities that decrease with depth, so it keeps two adjacent layers of the same velocity. For a source in the upper of them (layer `JL`, the one below `JJ`), HYTRH computes `SQT=SQRT(VSQ(JJ)-VSQ(JL))` = 0: the critical distance `DIDJ(JJ)` is then Inf - Inf (NaN) and the crossover distance `XOVMAX` 0/0 (NaN). Both comparisons with them are false, so the refraction along the top of `JJ` (where the velocity does not change, so there is none) passes the distance check at every distance and is taken unless a deeper refraction is faster, and the direct ray is never tried (`IF (DX .LT. XOVMAX)`). Where the false refraction is taken, its time is that of a source at the top of `JL` travelling as if it could leave at any distance: independent of the depth within the layer, early, with dT/dz 0 and a takeoff angle of 90 degrees. A source exactly at the shared top fails the same way, and one in the lower layer just below it can be off too: on the test's files (below), hyp2000's times differ from the merged model's by up to 1.07 s for sources at the 10 km top, up to 0.11 s at 10.01 km, and not beyond the archive's 0.01 s at 10.5 km or in the layers above and below the pair (hand runs, 2026-12-19). With a P/S ratio (`POS`) the S times inherit it from the P model; with an S model (`SAL`), from the S model.
- Reason: a bug (a division by zero). Two adjacent layers of the same velocity are one layer. `LayeredModel::new`, and so `read_crh` and every layered model of the Python API, merges them, and the port's times are those of the merged model. Legacy mode merges them too: on such a model it is not the original.
- Effect: in `the_original_fails_in_the_upper_equal_layer` (the testing P model with a second layer top at 10 km in its 6.1 km/s layer, POS 1.73, hypocenters fixed at 7-9.8 km in a network of 30 km radius, stations up to 48 km away), every reading of the original leaves upward on the merged file and none on the tied file, where every takeoff is 90 degrees (the false refraction) and 91 of 357 are more than 0.1 s early (up to 1.3 s) and none later; on the merged file the original agrees with the port within the fixed-case tolerances. Ties arise easily from rounding: in case study 14 (Ridgecrest, seis_studies#10), the reference wrapper's two-decimal CRH files made S velocities of vp/1.73 equal at 6/7 and 14/15 km, and a driver calling HYTRH on those files gave S times up to 0.37 s and 1.9 s early for sources in the upper layers. `write_crh`, which the wrapper uses, now writes three decimals below 10, and layers whose velocities are the same in the file as one layer ("Reference inputs and the stop test").
- Tests: `tests/equal_velocities.rs::equal_layers_are_merged` (a tied CRH file reads as the merged file, also with several equal layers in a row and at the bottom); `tests/equal_velocities.rs::the_original_fails_in_the_upper_equal_layer` (the port gives identical results on both files in both modes; with the oracle, the original on both); `tests/hypoinverse/test_hypoinverse_catalog.py::test_crh_files_keep_three_decimals`.

### Layers below sea level begin at the depth datum of the start (`hydatum.for`, `hyloc.for`)

- Original: the depths of a CRH model are below the ground. Every station is at its top, which `hydatum.for` puts at the mean elevation of the stations closest to the epicentre found, after the location. The depth of a layer below sea level is therefore another for each event, and a model written below sea level lies too high under high stations, by their elevation.
- Port: `LayeredModel::below_sea_level` holds the depths below sea level. `locate` finds the datum at the trial epicentre (`Event::datum_at`, the rule of `hydatum.for`), cuts the layers there or extends the first up to it (`LayeredModel::cut`), locates in the layers left, and gives the depth back from that datum, which it does not find again. `LayeredModel::new`, the CRH and CRT readers and the Python function `hypo.legacy.locate` keep the original's meaning. Where every station is at sea level and the model starts at 0, both are the same.
- Reason: seis's depths are below sea level in every model. A cut for the whole run would move an event with the other events of the run: with two groups of stations at 100 and 1500 m, 150 km apart, exact times gave a median depth error of 664 m, a cut for each event 3.5 m.
- The datum is not followed along the iterations: `docs/about/hypoinverse.qmd` has how often it differs at the place found, and that following it is not nearer to the truth.
- Effect, made-up events with exact times in flat layers, median and 90 % of the depth errors: stations at 1500 m and a model from sea level, 176 and 1022 m before, 2 and 10 m now; a model from 1000 m above the sea, 53 and 323 m, now 5 and 14 m; the same over stations at 300 m, 174 and 761 m, now 3 and 19 m.
- Tests: `model.rs::layers_below_sea_level_begin_at_the_datum`; `tests/locate.rs::layers_below_sea_level_begin_at_the_trial_datum`; `tests/hypoinverse/test_hypoinverse_datum.py`; `tests/oracle_tests/test_hypoinverse.py::test_a_model_below_sea_level_matches_the_reference_from_the_datum` (against the original in the layers from the stations down).

### Depth datum is not rounded and counts sites once (`hydatum.for`; legacy: rounded)

- Original: `hydatum.for` averages the elevations of up to 5 stations within 100 km, skipping stations whose `STANAM//JNET//JSLOC` repeats one already used (components of one site), and line 127 rounds the mean to whole metres (`NINT`).
- Reason: rounding is a precision accident; Rust keeps the mean (legacy mode rounds). Rust counts a site once using `Stations::site` (rows with the same site number are one site); without that column, rows with identical coordinates and elevation are one site. The station-file reader assigns site numbers from station, network and location codes as the original.
- Ties: at equal distances Rust takes the channel listed first (a stable sort of the event's picks, in the order of [`Picks`]). The original sorts with `SORT4`, a heapsort (Numerical Recipes), which is not stable: which of two equally distant channels it takes depends on the heap, an accident that is not ported. It matters only for channels of different sites at the same distance with different elevations, or for the elevation a site gets from one of its channels.
- Tests: `tests/locate.rs::depth_datum` (site column, separate sites, the first listed of two equally distant channels, legacy rounding, minimum datum elevation); `tests/testone.rs` compares the datum and its station count (5) with the original archive; `tests/oracle_tests/test_hypoinverse.py::test_datum_matches_the_reference` (the datum each program computes at the same location, without ties, against the mean of the five closest elevations).

### Depths below sea level and below the model top

- Original: the archive and summary give the depth below the model top (with `LGEOID=F`, the default) and print a geoid depth (model depth minus the datum) separately; with `GEO T` both fields hold the geoid depth. A flag in column 169 says which it is (`M` or `G`), and a phase file has none.
- Reason: one unambiguous primary depth. `Location::depth` is the depth below sea level (model depth minus the depth datum), `Location::model_depth` the depth below the model top, used by the iterations and the HYPO71 quality. The `GEO` option is not ported. Trial depths stay model depths, as in the original. `trial_datums` gives the datum an event would have at a trial epicenter, so that a depth below sea level (e.g. a catalog depth) converts to the model depth it came from: the Python API and the seis reference wrapper start catalog events from `depth + datum / 1000`, and relocating a solution with its depth fixed does not drift.
- Tests: `tests/differential.rs` and `tests/testone.rs` compare `model_depth` with the original's depth and `depth` with its geoid depth; `tests/locate.rs::trial_datums_match_the_solution_datum`; `tests/hypoinverse/test_hypoinverse_api.py::test_fixed_catalog_depth_does_not_drift`.

### Ray failures are statuses, not program stops (`hytra.for`)

- Original: `hytra.for` prints a message and executes `STOP` when a travel time cannot be computed (e.g. a depth outside a table).
- Reason: never stop or panic on user input. `VelocityModel::ray` returns `None`, and the event gets `Status::TravelTimeFailure`; other events and other trial depths are unaffected.
- Tests: `travel::tests::rejects_bad_arguments`, `tests/locate.rs::shallow_events_stay_below_the_surface`.

### No gradient ray where the velocity is not positive (`linv.for`, `linvol.for`)

- Original: `LINV` and `LINVOL` evaluate their formulas for any station and source depth; with station elevations above the level where `v + k z` reaches zero they return meaningless values (NaN, or a takeoff angle beyond 180 degrees).
- Reason: such a model is physically impossible at that station. There is no ray when the velocity at the station or the source is not positive, so the reading fails like any other ray failure.
- Test: `travel::tests::rejects_bad_arguments` (found by the `rays` fuzz target: a takeoff of 196 degrees).

### Bad data fails one event (`hyphs.for`, `hysta.for`)

- Original: readings of unknown stations are skipped with a message and malformed lines stop or skip parts of the run.
- Reason: conventions of this repository. Parameter errors (configuration, model, array shapes, offsets) are `HypoError`s. A pick with an unknown station, an unknown phase or weight code, or a non-finite time, and an unusable per-event trial (fix code outside 0-3, latitude beyond 90 degrees, longitude beyond 360 degrees, infinite values, depth above the model top), make only that event `Status::InvalidData`, with `invalid_pick` set to the global index of the first bad pick (or -1 for a bad trial). NaN trial values mean "not given". Trial depths deeper than `MAX_DEPTH` (1000 km) are a parameter error in `Config::trial_depths` and fail the event as per-event trials. Model velocities (layer velocities, the top velocity of gradient models) must be at least `MIN_VELOCITY` (0.001 km/s, the smallest floor that keeps travel times finite; the original reads any velocity, at least 0.01 km/s from a CRH file) and `vp_vs` at most `MAX_VP_VS` (100): velocities of 1e-308 km/s located events at infinite rms. A CRT table's reducing slowness must be at most 1 / `MIN_VELOCITY` (1000 s/km) in size: the `locate` fuzz target found one of -5e173 s/km that located an event at infinite rms (`model::tests::table_validation`). Station elevations are limited to `MAX_ELEVATION` (20 000 m) and station delays and the S offset of a P model to `MAX_DELAY` (3600 s) in size (parameter errors): an elevation or delay of 1e308 located events at infinite rms. The Python API builds the S model only when an event has S picks, so a model whose S velocities are unusable still locates P-only catalogs.
- Tests: `tests/locate.rs::invalid_data_fails_one_event`, `invalid_inputs_are_errors` `config::tests::*` (bounds found by the `locate` fuzz target), `model::tests::model_validation`, `trial_depths_above_the_model_are_errors`, the property `arbitrary_picks_do_not_panic`, and the Python fuzz test `tests/hypoinverse/test_hypoinverse_bindings.py::test_fuzz_locate` (which found the overflow from a trial origin time of 1e153 s).

### Picks outside the event's time window are skipped and reported (`hyphs.for`)

- Original: `hyphs.for` skips a phase card whose minute differs by more than 6 from the event's reference minute (the header or trial minute, else the first phase card's), with a message. A card holds the P and S of one channel, and its minute (columns 18-29) is the time base of both: an S on a P's card is judged by the P's minute.
- Reason: the rule is the original's; the reporting is new, and it also guards the arithmetic (a pick hours away would make residuals overflow). Rust reads the picks of an event as cards ([`Picks`]): an S listed directly after the P of its station is on that P's card when it fits there (`fits_card`: its time after the P's minute, rounded to the nearest centisecond as the card holds it, is within `CARD_CENTISECONDS`, -9999 to 99999, what the card's `F5.2` seconds field holds); every other pick is a card of its own. The test is in centiseconds because epoch differences are not exact: an S 999.99 s after the minute comes out as 999.9900000095 s, and a test in seconds left it off the card (review, 2026-12-14). It takes the reference minute from the trial origin time when given, else from the event's first card, keeps the cards within `PHASE_WINDOW_MINUTES` (6) minutes of it, and reports the picks of the others in `Locations::pick_skipped` (their rows are NaN). An event left with no picks has `Status::Insufficient`. The Python API names the skipped picks in a `PickSkippedWarning`. Before, each pick was judged by its own minute, so an S more than 6 minutes after its P's minute was skipped where the original keeps it, and an S listed before its P could anchor the window (review, 2026-12-14).
- Tests: `tests/locate.rs::time_window_skips_picks`, `time_window_judges_phase_cards`, `card_field_endpoints` (both ends of the field and one centisecond beyond), `tests/hypoinverse/test_hypoinverse_bindings.py::test_card_field_endpoints`, `tests/hypoinverse/test_hypoinverse_catalog.py::test_card_field_endpoints` (`Inputs.card_starts` and the reference writer's fields), `tests/hypoinverse/test_hypoinverse_api.py::test_skipped_picks_are_named`, `tests/oracle_tests/test_hypoinverse.py::test_reference_minute_is_the_p_of_the_first_card` (an S on its P's channel 900 s and 1100 s late, and 999.99 s and 1000.00 s after the P's minute, listed first and last, against hyp2000).

### Catalog results (Python API)

- Original: the summary and archive files leave out the events with fewer weighted readings than `MIN` (`hyp.for`, `hylst.for`), but have those whose iterations stopped because the second closest station was beyond `D2FAR`.
- Reason: a catalog origin should be a usable location. `seis.locate.hypoinverse.locate` keeps the origins of such events, lists them in one `LocationFailedWarning` and says why in a comment of the event. Of several trial depths, a solution that stopped far away ranks behind a usable one, whatever their RMS (`locate.rs::rank`).
- Test: `tests/hypoinverse/test_hypoinverse_api.py::test_no_epicentre_and_stopped_far`, `test_events_that_cannot_be_located_warn`, `locate.rs::tests::a_solution_stopped_far_away_ranks_behind_a_usable_one`.

### Settings that the port refuses

- Original: `CON 0` with a fixed depth solves for the depth all the same, `EIGTOL` 0 divides by a singular value of 0, and `WET` of zeros locates nothing.
- Reason: a fixed depth moved, and an unresolved depth got an uncertainty of exactly 0. The three are errors, and errors that aren't finite are none (NaN).
- Test: `config.rs::tests::messages_give_lengths_in_metres`, `solve.rs::tests::hysol_solves_least_squares`, `tests/hypoinverse/test_hypoinverse_api.py::test_no_uncertainty_where_nothing_resolves_the_depth`.

### Station elevations from an inventory (Python API)

- Original: the station file holds one elevation per channel, as written.
- Reason: `seis.locate.hypoinverse.locate` writes no station file; it gives each channel the elevation of its sensor, the inventory's elevation less the channel's burial depth (seis's receiver rule, `seis.core.stations.receiver_elevation`), in the channel's epoch at the pick time, with a row per channel and epoch. The depth datum is computed from these elevations; a site is one network, station and location at one position. Before, the burial depth was ignored. The crate is unchanged.
- Tests: `tests/core/test_program_contract.py::test_receivers_are_at_the_sensor`, `test_receivers_are_in_the_epoch_of_the_pick`.

### Station delays by station code or `NET.STA` (Python API)

- Original: the delay file names each station by its code and network (`hysta.for`); a station not in the station file is ignored.
- Reason: `seis.locate.hypoinverse.locate` takes `delays` as `(station, phase, delay s)` with the station a code or `NET.STA` (`seis.locate._delays`, shared with NonLinLoc, so one list serves both locators). A code that several networks of `stations` use must be named `NET.STA` (before, the code alone made the whole call raise, so such stations had to be dropped), and a station that is not among `stations` raises `ValueError` instead of being ignored (Green River case study). The crate is unchanged.
- Tests: `tests/hypoinverse/test_hypoinverse_api.py::test_bad_station_delays`, `test_station_delays_of_a_code_in_two_networks_are_refused`, `test_station_delays_of_unpicked_stations_are_fine`.

### Iteration guard and limits

- Original: `hyloc.for` counts iterations against `ITRLIM` but an event that keeps moving back after RMS increases can iterate without a bound.
- Reason: guarantee termination. Rust stops `EXTRA_ITERATIONS` (100) iterations beyond `max_iterations` and reports the `#` convergence remark. `max_iterations` is limited to `MAX_ITERATIONS` (10 000) and the trial depths to `MAX_TRIAL_DEPTHS` (100).
- Tests: `tests/locate.rs::iteration_limits_are_bounded`; no synthetic event iterates past the guard, which is a single comparison in `locate.rs`.

### Second closest station when only one is weighted

- Original: `hyloc.for` (lines 105-135) uses `DIS(K2)` for the distance-weighting scale; with a single weighted station `K2` is not set in that call and keeps a value from an earlier event or iteration.
- Reason: undefined value. Rust uses the closest distance.
- Test: `tests/locate.rs::single_weighted_station`.

### Trial epicenter when no P reading is weighted (`hytrl.for`)

- Original: `hytrl.for` uses the station of the earliest weighted P arrival (the last of equal times); without a weighted P the station index `J` keeps its value from the previous event.
- Reason: undefined value. Rust falls back to the earliest weighted reading of any phase, then to the earliest reading, instead of an unset index.
- Tests: `tests/locate.rs::degenerate_events` and `arbitrary_picks_do_not_panic`.

### S delays

- Original: `hyloc.for` uses the P delay times the P/S ratio for S readings, while `hylst.for` prints delays from the S model's delay set.
- Reason: consistency. Rust uses and reports one delay per reading: the explicit S delay when `Stations::s_delay` is given, else the P delay times the P/S ratio (`SModel::Ratio`) or the P delay (`SModel::Model`).
- Tests: `tests/locate.rs::station_delays_and_weights`; `tests/testone.rs` compares delays with the original archive.

### Several trial depths

- Original: the ZTR command takes one trial depth (multiple-depth search is done externally).
- Reason: extension. `Config::trial_depths` takes up to 100 depths; each free-depth event without its own trial depth is located from each and the best result is kept (status located, then too few readings, then failures; ties by lowest RMS). With one depth (the default) it is located once, as in the original (from where, see the next entry). A fixed depth (`fix_depth`, or a `-`, `X` or `O` fix code) uses the event's own trial depth or the first configured depth only; `fix_depth` with several depths is a configuration error. Trial depths above the model top are configuration errors (the original moves them silently).
- Tests: `tests/locate.rs::multiple_trial_depths_keep_the_best`, `trial_depths_above_the_model_are_errors`, `config::tests::rejects_bad_values`.

### A free trial depth near a layer top starts below it (`hytrl.for`, `hytrh.for`; legacy: as given)

- Original: the iterations start at the trial depth. Beyond the critical distance of a layer top, the direct ray leaves a source on that top or a little below it nearly horizontally (sine above 0.9999), and HYTRH gives such a ray a depth derivative of 0. In a wide network too few readings are left with another first arrival, the smallest singular value is below `EIGTOL`, and the depth is never adjusted (remark `-`). How far below the top this reaches grows with the distance of the stations: in networks of 30 to 120 km 17-21% of the starts on a top at 4 or 5 km never move, 13% of those 0.1 km below it and still 6-7% of those 0.25 km below it. From a start up to about 0.2 km above a layer top the first depth steps can end there.
- Reason: the depth then says where the search started, not where the event was. seis's default trial depth, 5 km, is a common layer top. In Rust a free trial depth within 0.2 km of a layer top, of the P or the S model, starts 0.5 km below the deepest such top (`start_depth` in `locate.rs`). If the layer there is thinner than 1 km, its middle is close to two tops and as bad a start as they are: the next top counts instead, and where the layer under that one is thin too, the start is in its middle. This step is taken once, so that a stack of thin layers does not send the start to its bottom. The tops of the S model count only for an event with S readings, so that an event's result does not depend on the other events. The surface is not such a top. The rule covers every free trial: the configured depths, each of several, and an event's own. Fixed depths, models without layers and legacy mode start as given, and `Location::trial_depth` is the depth as given.
- Effect, synthetic: 200 events 1-20 km deep within 8 km of the network's center, 20 stations with P and S each, exact picks from `seis.core.traveltime` (separate code) or picks with 0.05 s noise, one trial depth for all events; share of depths more than 1 km off, before (with the entry "A trial ray beyond the station" already in) and after:

  | Layer top, stations within | Start | Exact picks | 0.05 s noise |
  |---|---|---|---|
  | 4 km, 60 km | 50 m above the top | 19.5%, now 0% | 23%, now 1% |
  | 4 km, 60 km | on the top | 54%, now 0% | 56%, now 1% |
  | 4 km, 60 km | 100 m below | 24.5%, now 0% | 28.5%, now 1% |
  | 5 km, 60 km | 50 m above the top | 3.5%, now 0% | 5.5%, now 0% |
  | 5 km, 60 km | on the top | 38.5%, now 0% | 40%, now 0% |
  | 5 km, 60 km | 100 m below | 0%, now 0% | 0%, now 0% |
  | 5 km, 30 km | on the top | 0.5%, now 0% | **0%, now 0.5%** |

  The last one is a single event of 200: from 5.5 km it ends at the surface (RMS 0.104 s), from 5 and 6 km at 2.55 km (RMS 0.045 s, true depth 2.58 km). With the nearest layer top 4 km from the start nothing changes, bit for bit. With events within 30 km of the center, the exact picks and the start on the 5 km top of the 60 km network give 54.5%, now 3%; with P picks only 55%, now 14.5%.
- Effect, random models (independent first arrivals, 0.03 s noise, events within 20 or 40 km of the center of networks of 30 or 60 km, P only or P and S; 100 models of 80 events per line for thin layers, 200 for thick ones); share of depths more than 1 km off, before and after:

  | Layer under the top, start | 30 km, P | 30 km, P and S | 60 km, P | 60 km, P and S |
  |---|---|---|---|---|
  | 0.21 km, on the top | 16.7%, now 12.2% | 13.6%, now 5.2% | 35.1%, now 22.1% | 24.8%, now 8.0% |
  | 0.40 km, on the top | 12.3%, now 11.4% | 12.0%, now 4.8% | 28.5%, now 21.0% | 22.3%, now 7.5% |
  | 0.80 km, on the top | **9.4%, now 10.1%** | 8.0%, now 4.1% | 19.7%, now 18.7% | 17.2%, now 6.8% |
  | 9 km, on the top | 22.0%, now 9.2% | 19.5%, now 3.7% | 33.3%, now 12.4% | 32.4%, now 5.1% |
  | 9 km, 0.2-0.5 km below it | 11.1%, unchanged | 4.6%, unchanged | 17.1%, unchanged | 9.4%, unchanged |

  From the middle of the thin layer instead of below the next top the shares of the first three lines are 20.5, 15.1 and 10.2% (30 km, P) and 39.3, 33.2 and 23.5% (60 km, P).
- Limits: the cure is not complete. Starts 0.2 to 0.5 km below a top begin as given, as before, and the last line of the table is the share that still goes wrong from them; a start 0.5 km below the top would give 9.2, 3.7, 12.4 and 5.1%. One cell gets slightly worse: a layer of 0.80 km in the 30 km network with P picks only. Where two thin layers follow each other, the start is in the middle of the second and still a little worse than the layer top itself: with two layers of 0.3 km and P only, 22.6% of the depths are more than 1 km off instead of 19.5% in the 30 km network, and 41.5% instead of 36.5% in the 60 km one.
- Effect, real data: the 201 events of case study 14 (Ridgecrest). In a model with a layer top at 5 km only, the default trial of 5 km gave a mean RMS of 0.326 s, now 0.301 s (99 events move). In `vz.socal`, with a top every kilometre, **the mean RMS rises** from 0.3170 to 0.3176 s for starts at 4 km, from 0.3000 to 0.3062 s at 7 km, and falls from 0.3224 to 0.3081 s at 5 km; 83 to 91 events move beyond the tolerances of the differential tests, about as many to a higher RMS as to a lower one. This is how much these poorly resolved depths depend on the start: without the rule the mean RMS is between 0.298 and 0.329 s for the 71 starts from 3 to 10 km, and over the eight on a layer top its average is 0.3110 s, now 0.3091 s. Where the depth is poorly resolved, several trial depths are the cure. From the events' own origins 17 events move (mean RMS 0.3139 and 0.3140 s). `testone`, a single event, moves by at most 7.4 m from its layer tops.
- Tests: `locate::tests::free_depths_near_a_layer_top_start_below_it`; `tests/differential.rs::a_trial_depth_on_a_layer_top_does_not_trap_the_default_mode`; `tests/hypoinverse/test_hypoinverse_api.py::test_free_trial_depths_near_a_layer_top_do_not_trap` (picks from `seis.core.traveltime`, legacy mode as the original) and `test_free_trial_depths_near_a_thin_layer_start_below_it`.

### Longitudes across the antimeridian (`utmcal.for`)

- Original: `utmcal.for` uses the plain longitude difference (`ALON-OLON`); `hysta.for` moves stations east of 165 E into the western hemisphere so that the Aleutians work, which leaves a tear at 165 E.
- Reason: generality; inputs to the API may use any longitude convention. Rust wraps the difference to [-180, 180) and reports longitudes in (-180, 180]. The station-file reader keeps the original's 165 E convention.
- Tests: `utm::tests::antimeridian`, `tests/locate.rs::antimeridian_network`.

### No fixed array limits

- Original: fixed limits on stations, readings per event, layers (`NLYR=20`: `hycrh.for` reads the first 20 layers of a CRH file and ignores the rest without a word), table nodes (`ND<=42`, `NZ<=28`, INTEGER*2 table times) and others (`common.inc`).
- Reason: AGENTS.md. All storage is `Vec`; inputs are validated and errors returned as `HypoError`. Allocations sized by input are checked against documented limits before allocating, also for broadcast (zero-stride) inputs that take no memory: at most `MAX_STATIONS` (1 000 000) stations, `MAX_PICKS` (10 000 000) picks and `MAX_EVENTS` (1 000 000) events per call, `MAX_TABLE_POINTS` (100 000) CRH layers, CRT velocity points, distances and depths, `MAX_TABLE_ELEMENTS` (10 000 000) CRT times (distances times depths, checked before the table is allocated); table times must fit `i32`; `LET` letter counts must lie within the archive field widths. The Python bindings apply `common.MAX_ROWS` (2^25) to the element-wise functions (rays, distances) only when an input is broadcast (see "Migration onto the shared core"), and the limits to the writers' columns.
- Tests: `tests/oracle_tests/test_hypoinverse.py::test_reference_refuses_what_the_original_cannot_run` (the reference wrapper refuses more than 20 layers rather than let the original drop them), `input::tests::*_validation`, `model::tests::*`, `formats::files::tests::crt_table`, `formats::dataset::tests::matching_trials_and_skips` (letters), `tests/locate.rs::invalid_inputs_are_errors` (broadcast views beyond each limit), `tests/hypoinverse/test_hypoinverse_bindings.py::test_misaligned_and_odd_strides_are_rejected`.

### Times relative to the earliest pick

- Original: times are kept in minutes plus seconds within the event's reference minute.
- Reason: inputs are absolute times (e.g. epoch seconds); Rust subtracts the earliest pick time of the event before iterating, which keeps the f64 precision of residuals, and adds it back to the origin time.
- Test: all location tests (absolute times around 1.6e9 s).

### Catalog archives (`hyphs.for`, `hydatum.for`; Python API)

- Original: a coordinate of 0 in a phase file means that there is none, and `hydatum.for` counts the stations of readings without weight for the depth datum too ("DO NOT REJECT STATIONS WITH NO WEIGHT BECAUSE THESE ARE USUALLY VALID").
- Port: `write_archive` refuses an epicentre whose latitude or longitude is 0 in the file. `read_inputs` rejects picks of weight code 4 and more, as a catalog has them, but counts their stations for the datum that converts a trial depth.
- Tests: `tests/hypoinverse/test_hypoinverse_api.py::test_an_archive_has_no_coordinate_of_0`, `test_an_archive_with_picks_of_code_4_keeps_the_depths`; `tests/oracle_tests/test_hypoinverse.py::test_the_original_counts_stations_of_code_4_for_the_datum`.

### Archive reading (`hyphs.for`)

- Original: an event ends at a terminator line; the terminator is recognised by blank station columns.
- Reason: robustness. The reader also ends an event at a blank line or a line whose first 4 columns are blank, and skips blank lines between events. Remarks keep leading blanks (only trailing blanks are trimmed).
- Test: `formats::archive::tests::blank_terminators`.

### Numbers in fixed columns (`formats/fortran.rs`)

- Original: gfortran's `F` editing also takes an exponent (`1.5E2`, `12-1`).
- Reason: robustness. Hypoinverse's records hold plain decimals, and an exponent there means misaligned columns: a hemisphere letter or two values run together (`0E3000`, `30-12`) would read as a number. It is a format error naming the line and columns. Integer fields also take a number with a decimal point and no fraction (`1.00`), which gfortran's `I` editing refuses. Everything else reads as in Fortran, through `seis_core::text::fixed`, shared with HASH and GrowClust.
- Tests: `formats::fortran::tests::line_fields`, `seis-core`'s `text::fixed::tests`.

### Station and model files

- Original: `hysta.for` accepts any degrees and minutes; station coordinates off the globe surface later as nonsense distances.
- Reason: a station line with a latitude beyond 90 degrees or a longitude beyond 360 degrees is a format error with its line number (found by the `dataset` fuzz target).
- The writers are this rewrite's own (the original has none for these inputs). A value too wide for its field at the format's decimals is written with fewer decimals when that loses nothing (Fortran reads an explicit decimal point), e.g. 260.00 in F5.2 as `260.0`; otherwise it is an error. `write_crh` writes three decimals where the five columns hold them, else two. `write_crh` and `write_crt` check that the rounded model is still valid (a layer top of 0.0001 would be written as 0.000, the top of the first layer; a CRT grid spacing of 4e-5 as 0.0000). Negative station elevations are written as their magnitude with `-` in column 86, which the reader honours. Codes (station, network, component, channel, location, remark, model name) are blank-padded to their fields, so trailing blanks are padding: `"IP "`, a blank component `" "` or SEED location `"  "` and a model name `"GEY model "` are written as given and read back trimmed. A code with a control character anywhere (a CR or LF would end the record early: a station `"S1\n"` wrote two lines, which the reader refused) is an error.
- Tests: `formats::files::tests::writers_round_trip` (cases found by the `crust_models` fuzz target), `formats::files::tests::padded_codes_are_padding`, `formats::files::tests::control_characters_are_refused`, `tests/hypoinverse/test_hypoinverse_bindings.py::test_writers_take_padded_codes`, `test_writers_refuse_control_characters`, `test_fuzz_writers` (which compares the trimmed code).

## Kept as in the original

These are oddities of the original that are kept because they are part of the method, and that the tests account for:

- Fix codes on the terminator follow `hyphs.for` (lines 809-839): `-`, `X` and `O` fix the depth; `X` and `O` fix the epicenter, which is released when the trial has no epicenter; `O` fixes the origin time only when a trial time is given, otherwise only the depth is fixed (as the original, which clears both `HYPOFIX` and `ALLFIX`); a fixed hypocenter at depth 0 is moved to 0.001 km and a fixed origin time of 0 s to 0.001 s. Tests: `locate::tests::fix_rules`, `formats::dataset::tests::fix_rules`, `tests/locate.rs::fix_modes`.
- With trials from the archive header (`H71` mode 3) `hyphs.for` never sets `DEPFIX`, so a fix code on the terminator is ignored; `TrialSource::Header` does the same, and per-event fixes come only from `TrialSource::Terminator`. Tests: `formats::dataset::tests::header_trials_and_letters`, `tests/differential.rs::layered_header_trial`.
- Nearly horizontal direct rays (sine above 0.9999) in `hytrh.for` are replaced by a ray along the top of the source layer with a zero depth derivative, and the reach of direct rays uses `1.000001 - sin^2`. For sources just below a layer top far from the stations the time can be late by up to 0.1 s at 100 km, and the zero depth derivative can stall the depth at an interface. The properties `random_models_match_brute_force` and `sources_below_a_layer_top_match_brute_force` skip rays with a sine above 0.995; `tests/locate.rs::recovers_random_hypocenters` allows the solution to stay within twice its errors.
- The direct ray is found to within 0.02 km of the station (up to 0.007 s). Near the crossover distance between the direct ray and a head wave both have nearly the same time, so the branch chosen can differ between the two programs (a "branch flip": the takeoff angle jumps across 90 degrees while the residual stays within 0.02 s).
- Distance weighting uses the second closest weighted station, residual weighting is applied twice per iteration (`NRES=2`), and weights are normalized to a mean of 1 over the readings counted by the last residual pass.
- The trial epicenter for an event without one is 0.005 degrees north and west of the earliest weighted P station, and the trial origin time 2 s before its arrival.
- A trial value of 0 in the archive header or terminator means "not given"; a terminator latitude below 0.4 degrees without a longitude is ignored (an old instruction field). In a catalog a latitude or longitude of 0 is a position. Test: `tests/hypoinverse/test_hypoinverse_api.py::test_no_epicentre_and_stopped_far`. With `fix_depth`, `locate` holds a catalog depth at or above the model top at the top; the original holds an event of depth 0 at ZTR. Test: `test_a_fixed_depth_above_the_model_is_held_at_its_top`.
- The iterations (`hyloc.for`) stop at the first depth where the RMS no longer changes, which can be a local minimum. In hyp2000 1.41 as in the port, shallow events started at 5 km depth then stay kilometres too deep, most of them without a remark: for 20 made-up events at 0 to 300 m (14 stations, P and S picks with noise of 0.05 and 0.1 s) the median depth error is 8.4 km in hyp2000 and 8.3 km in the port. The location is kept as the original's, and the guide says to try a start at 500 m, which finds the right depth (median error 0.1 km). Test: `tests/hypoinverse/test_hypoinverse_api.py::test_shallow_events_need_a_shallow_start`.

## Differential tests

`tests/testone.rs` and `tests/differential.rs` compare with `hyp2000` built from `vendor/hypoinverse` (`$SEIS_BIN_DIR/hyp2000`, run with `@file`, `LOC`, `STO`). The oracle part is skipped (with a message) when `SEIS_BIN_DIR` is unset, and fails when `SEIS_ORACLE` is on (the switch rule of AGENTS.md, Testing). A missing `hyp2000` in `SEIS_BIN_DIR` skips the same way. `testone_matches_reference_archive` always compares with the archive shipped with the original (`testone.arc2`), and `tests/differential.rs` always checks every synthetic event of the 30-event cases against the known truth (located in both modes, within max(3 km, 3 ERH) of the true epicenter).

The synthetic cases (`tests/common/synth.rs`) write station, delay, phase and command files with this crate's writers from seeded synthetic data (`seis_core::rng::Rng::for_stream`), read them back with this crate's readers and locate them with both programs. Picks are rounded to 0.01 s, stations to 0.01 minutes and models to the precision of the original's formats, so both programs see identical inputs.

Readings are compared on the union of both programs' weighted readings: a reading is skipped only when both weights are below 0.1, and a reading weighted by Rust that the original does not list fails the event. Each case asserts at least 28 of 30 events compared (9,900 of 10,000 in the large cases) and at least 80 % of the readings compared. Its diverged events (below) and branch flips may exceed the counts of the last run (listed in the case's `Limits` and below) by 20 %, and at least by 2, for changes of arithmetic (another libm or compiler) that send a few borderline decisions the other way. All differences are NaN-aware (a NaN on one side is a failure).

Tolerances per event and per reading, with their reasons:

| Quantity | Default | Legacy | Reason |
|---|---|---|---|
| Epicenter | 0.1 km | 0.05 km | archive precision 0.01 minutes (0.019 km), single precision, and (default) the 0.005 s truncation bias of calculated times times a slowness of about 6 km/s |
| Depth below model top | 0.1 km | 0.1 km | archive precision 0.01 km plus the same bias; in legacy mode, the original's single-precision depth steps near layer tops |
| Depth below sea level | depth + 0.005 km + datum tolerance | same | the original rounds the datum to metres |
| Datum | 0.5 m | 0 | rounding to whole metres |
| Origin time | 0.015 s | 0.01 s | archive precision 0.01 s plus (default) the 0.005 s truncation bias |
| RMS | 0.006 s | 0.006 s | archive precision 0.01 s (rounded, so 0.005) plus single precision |
| ERH, ERZ, error axis lengths | 0.015 km + 3 % | same | archive precision 0.01 km; errors scale with the RMS; not compared on events with a branch flip (the other branch has another depth derivative) |
| Error axis directions | 3 degrees | same | integer degrees in the archive; compared only for axes whose lengths differ by more than 10 % (otherwise the direction is not defined) |
| Weighted P, S counts | 2 | 1 | readings whose weight is near 0.1 (the counting threshold) on the residual taper |
| Gap | 2 degrees | 1 degree | integer azimuths in the original |
| Closest distance | 0.6 km | 0.6 km | printed as an integer km in the summary |
| Residual | 0.025 s | 0.03 s | archive precision 0.01 s plus the 0.005 s truncation bias; in legacy mode truncation jumps by 0.01 s times the P/S factor near a hundredth |
| Weight | 0.04 | 0.02 | archive precision 0.01; weights on the residual taper change by up to about 5 per 0.01 s of residual, after normalization |
| Distance | 0.1 km | 0.1 km | archive precision 0.1 km |
| Takeoff, azimuth | 2 degrees | 2 degrees | integer degrees in the archive; branch flips are counted and not compared |
| Delay | 0.006 s | 0.006 s | archive precision 0.01 s |
| Remark | equal | equal | |

A takeoff difference is counted as a branch flip only when the angles lie on opposite sides of 90 degrees, the residuals agree within 0.02 s, and the branch is ambiguous in the model: rays at the reading's distance plus or minus 0.5 km and depth plus or minus 0.1 km do not all leave on the same side of 90 degrees. For a CRT table the side of each of these rays follows from the table's horizontal-ray distances (`KDHR`), interpolated by the test itself, so that the crate's own up/down decision cannot excuse its flips. For the other models the rays are this crate's, and an original takeoff within 5 degrees of 90 also counts; their branches are chosen by travel time, and the original's own residual confirms that the two times agree. Mirroring all takeoff angles (180 minus the angle) fails the tests, and so does moving the CRT branch switch by 2 % (`travel::table::tests::branch_switches_at_horizontal_ray`, and the caps of `table_crt_large`).

The fixed-depth and fixed-hypocenter cases use RMS 0.012 s, residual 0.03 s and weight 0.12 (legacy: weight 0.03), because the trials are 1 to 1.5 km from the truth: residuals are large, weights lie on the residual taper, and with a fixed origin time the truncation bias stays in every residual.

Events outside these tolerances are "diverged" (accepted and listed) only when the network geometry agrees (weighted P and S counts within 3, the gap within 15 degrees and the closest distance within its tolerance plus the epicenter shift), no reading is unmatched, and either

- Rust's RMS is lower than the original's by more than the RMS tolerance, Rust's hypocenter is no farther from the true one than the original's plus the epicenter tolerance, and the two are within 3 km horizontally and 5 km in depth (a better minimum; the remark may differ), or
- the two are within 1.5 km horizontally, 2 km in depth and 0.1 s in origin time, with the same remark, Rust's RMS at most 1.2 times the original's plus the tolerance, and either a branch flip explains the difference or ERH and ERZ agree within 40 % plus the tolerance.

The default mode starts a free trial depth near a layer top below it ("A free trial depth near a layer top starts below it"), so where a case has such trials the default mode is compared with a second run of the original, with those trials moved to where the default mode starts (`Case::at_default_starts`). Legacy mode is compared from the trials as given.

The bounds are absolute so that a poorly constrained event (large ERH or ERZ) cannot widen them. Such events have discrete decisions (moving back after an RMS increase, the convergence test, a ray branch at a crossover or layer top, a singular value near the `EIGTOL` cutoff, a reading crossing the 0.1 weight threshold) that went the other way. An event outside both rules passes only when one of the causes of "Large cases" explains it: a predicate, checked per event, that the event shows the cause, has finite outputs and differs only in the way the cause predicts. Explained events count as diverged; any other difference fails the test.

Last run (30 events per case; matched/diverged including explained, then branch flips, default then legacy): `wrapper_layered_sal` 25/5 and 27/3, 28 and 20 flips (many stations lie near the 26 km crossover); `layered_pos_delays_weighting` 26/4 and 27/3, 4 and 1; `layered_fixed_depth` 29/1 and 29/1, none; `layered_fixed_hypocenter` 29/1 and 30/0, none; `layered_header_trial` 27/3 and 27/3, 14 and 11; `gradient_crl` 30/0 and 30/0, none; `gradient_crv` 30/0 and 30/0, 2 and 0; `gradient_crl_matches_original_crv` 30/0, none (default only); `table_crt` 30/0 and 29/1, none; `catalog_trial_layered` 30/0 and 30/0, 4 and 2. With 10,000 events: `table_crt_large` 9,855/145 and 9,953/47, 75 and 25; `catalog_trial_layered_large` 9,782/218 and 9,799/201, 727 and 594. `testone` is within the legacy tolerances in legacy mode (78 readings) and the default tolerances in default mode (79 readings), with no branch flips.

Explained events of the 30-event cases:

- `layered_pos_delays_weighting` event 23 (default mode, cause `EarlyStop`) is poorly constrained with outliers. The original oscillates between depths of about 5 and 2.5 km, with an air-quake correction every other iteration, and stops at iteration 16 (4.05 km, RMS 0.22 s). Default-mode Rust stops at iteration 10 at the other end of the cycle (2.49 km, RMS 0.25 s, 24 instead of 22 weighted readings, which moves the gap). The result depends on where the oscillation stops. Legacy-mode Rust follows the original's path and stops at the same iteration and depth.
- `layered_header_trial` event 27 (both modes, cause `LayerTop`): at iteration 2 the smallest singular value is 0.021, just above `EIGTOL` (0.012), and the step along it is amplified by 1/(0.021 + 0.006), so the single-precision original steps the depth by -0.33 km to 6.04 km and Rust by -0.60 km (legacy -0.42 km). At 6.04 km, just below the 6 km layer top, the depth column is nearly degenerate: the smallest singular value is 0.008, below `EIGTOL`, in both programs (Rust started at the original's solution computes the same 0.008 and drops it too). The original therefore stops adjusting the depth (`NFREE` 3, remark `-`, RMS 0.07 s, ERZ 10.2 km), while Rust, 0.2-0.3 km higher, keeps four free parameters and reaches 3.16 km (true depth 3.37 km) with RMS 0.023 s. The eigenvalue rule is the original's; the difference is where an ill-conditioned step lands.

### Large cases

Rare discrete divergences need more events than the 30 of a case to show. `table_crt_large` is `table_crt` with 10,000 events (its first 30 are those of `table_crt`). `catalog_trial_layered_large` is the setup of the seis wrapper on data like those of `seis.test`: independent P and S layered models of the testing model (SAL, a layer top at 4 km), P and S at every station at sea level, events at 6-14 km and header trials a few km from the truth (`catalog_trial_layered` is its first 30 events). The large cases take about 400 MB and 5-25 s each, so they run only with `SEIS_SLOW_TESTS` on (the switch rule of AGENTS.md, Testing). They need the oracle: without it they skip, or fail with `SEIS_ORACLE` set. This prints every explained event with its cause:

```text
SEIS_SLOW_TESTS=1 SEIS_BIN_DIR=build/reference/seis/bin \
  cargo test --release -p seis-hypoinverse --test differential large -- --nocapture
```

None is a defect of the port: `DueSouth` follows from a deliberate difference (the azimuth of a station due south), and each other cause is a discrete decision of the original's method that the two programs, with slightly different arithmetic, take differently, both ways. The causes are `Cause` in `tests/common/synth.rs`; the event numbers are those of the last run, as examples. Every cause requires finite Rust outputs (hypocenter, statistics, errors, singular values, and every column of the weighted readings) and a Rust gap and closest distance that are those of its own weighted readings. The causes that move the hypocenter also require weighted counts within 3, no reading weighted by Rust only, and the original's gap and closest distance as Rust's azimuths and distances of the readings the original weights predict them (within 15 degrees, and the closest-distance tolerance plus the epicenter shift): moving the hypocenter changes the weights of readings on the residual taper. Setting the gap of an explained event to NaN fails the test.

- `LayerTop`: depth trapped at a layer top (`catalog_trial_layered_large` default 328, 1124, 1409, 5253, 6135, 6288, 6697, 7212; legacy 1176, 1947, 4221, 5748, 5797, 6288, 6697; `layered_header_trial` 27 at the 6 km layer top). As the depth steps across the layer top the depth derivatives change discontinuously and the smallest singular value falls toward `EIGTOL`; whichever program first finds it below `EIGTOL` stops adjusting the depth (remark `-`, ERZ about 9 km) near the top, while the other moves on. Predicate: exactly one program has remark `-`, its depth is within 0.75 km of a layer top (up to 0.56 km in the last run) and its ERZ is the larger, the other's remark is blank, and the hypocenters are within 3 km horizontally and 5 km in depth. The programs trap about the same number of events: in `catalog_trial_layered_large`, 114 legacy and 117 original events have remark `-` within 0.75 km of the 4 km layer top, and from the default mode's starts 97 Rust and 103 original events.
- `PoorDepth`: a poorly resolved depth (`catalog_trial_layered_large` default 2179, 3294, 5372, 7160, 8031, 9149; legacy 1637, 3294, 7160, 7968, 8805, 8929). Events at the edge of or outside the network (gaps of 107-208 degrees) have a smallest singular value of 0.02-0.11 and ERZ of 0.5-5 km; the RMS hardly changes with depth, so the two programs stop up to 1.5 km apart (less than ERZ) with the same RMS, and ERZ, which changes quickly with depth there, differs by more than 40 %. Predicate: the same remark and RMS (within its tolerance), depths within the larger ERZ and 2 km, epicenters within 1.5 km and origin times within 0.1 s, and Rust's smallest singular value at most 0.15 (well-resolved solutions have 0.2-0.4).
- `EarlyStop`: Rust stops at a non-minimum (`catalog_trial_layered_large` default 3496, 9181; `layered_pos_delays_weighting` 23, at the end of an oscillation). `hyloc.for` ends the iterations when the RMS changes by less than `DRQT` (0.001 s) between two iterations, even when the RMS is well above its minimum. In event 9181 default-mode Rust stops after 5 iterations at 10.40 km with RMS 0.038 s, while the original goes on to 7.95 km and RMS 0.03 s (true depth 9.03 km). In event 3496 (trial 4.10 km, start of both 4.50 km) it stops after 6 iterations at 9.89 km with RMS 0.036 s, while the original goes on to 9.30 km and RMS 0.02 s (true depth 9.08 km) and legacy mode, from the same start, to 9.39 km. Predicate: the converse of the better-minimum rule: the original's RMS is lower by more than the tolerance, its hypocenter is no farther from the truth than Rust's, the two are within 3 km horizontally and 5 km in depth, and Rust's remark is blank.
- `WeightThreshold`: a reading on the 0.1 weight threshold (`table_crt_large` 7550, default mode). Station S006 has a 0.51 s residual on the residual-weighting taper; Rust's weight is 0.1014, the original's 0.09 (its residual is 0.006 s larger, from the truncation of calculated times). Only readings weighted at least 0.1 count toward the gap, so the gaps are 55 and 74 degrees with everything else equal. Predicate: everything but the gap is within the tight tolerances, a reading is weighted at least 0.1 by one program only, and the gap of Rust's azimuths of the readings the original weights at least 0.1 is the original's.
- `DueSouth`: the original's zero azimuth for a station due south (`catalog_trial_layered_large` 1993, both modes; see "Azimuth of a station due north or south"). Predicate: as `WeightThreshold`, with the azimuths of readings the original places due south (its azimuth 0, Rust's station within the epicenter tolerance of due south) set to 0 and allowed to differ.

### Reference inputs and the stop test

The seis reference wrapper (`seis.test.reference.hypoinverse`) writes what the original reads with the decimals below, which are its choice within the files' formats, while the port takes the catalog's values in full:

- pick times on the phase cards to 0.01 s;
- the trial in the archive header (`H71 1 3 3`, read by `hyphs.for` with `FORMAT (12X,F4.2,I2,A1,F4.2,I3,A1,F4.2,F5.2)`): origin time to 0.01 s, latitude and longitude to 0.01 minute (18 m), model depth to 0.01 km;
- the CRH models (`hycrh.for`, `2F5.2`): velocities and layer tops with as many decimals as five columns hold, three below 10 (km/s, km) and two above, since an explicit decimal point overrides the two implied ones; the case-study runs below wrote two (0.01 km/s, 0.01 km);
- station coordinates to 0.0001 minute, which `hysta.for` stores in 0.01 minute (as legacy mode rounds them), and elevations to whole metres.

On the well-resolved events of `tests/oracle_tests/test_hypoinverse.py` these roundings stay within its tolerances. A poorly resolved depth is another matter: the RMS hardly changes with depth and the steps shrink slowly. From iteration 5 (`ITR` above `ITRDIS` and `ITRRES`, 4, so after both weightings have started), `hyloc.for` (lines 416-419) ends the iterations when the RMS differs from the last iteration's by less than `DRQT` (0.001 s) or the last step was shorter than `DQUIT` (0.04 km), provided the depth has been freed (after a step shorter than `DXFIX`, 7 km) or is fixed for the event (`DEPFIX`); or after `ITRLIM` (20) iterations (remark `#`), provided the RMS is less than `RBACK` (0.02 s) above its smallest so far (else it backs up toward that solution first). `locate.rs` has the same rule in both modes; `tests/stop_test.rs::the_stop_waits_for_the_free_depth` checks the depth condition: with `DXFIX` 0 the depth is never freed, and every event of a synthetic case runs to the iteration limit (remark `-`, the depth held) in both modes and in the original, although its RMS settles within a few iterations; with the depth fixed for the event, the same events stop before the limit. A rounding, or a deliberate difference of the default mode, that moves one RMS change across 0.001 s ends the location one or more steps away. Two case studies (seis_studies) found differences beyond the Python oracle's tolerances (50 m horizontally, 100 m in depth, 0.015 s) this way. `tests/stop_test.rs` holds the files the wrapper wrote in both (for Delta with another model, below), with the original's archives and iteration counts. It checks that legacy mode stops at the original's iteration on them, within the legacy tolerances, and where the port stops from the trials in full and in default mode:

- Case study 10 (Bingham Canyon, 2013-04-04 15:10, 7 P picks): the trial is at 10.82 km, the steps aim above the model top, and three air-quake halvings (`DZAIR` 0.5) bring the depth to 1.35 km, just above the 1.4 km layer top, where it is unresolved (a fourth singular value of 4e-7, remark `-`). From the header's trial the RMS falls by 0.0014 s at iteration 5, after a step of 1.35 km, and the original goes on: it stops at iteration 7, after a step of 0.02 km (RMS 0.25 s). From the catalog's trial, 0.005 s, 0.004 minutes and 2 m from the header's, it rises by 0.0007 s at iteration 5, and legacy mode stops there (RMS 0.29 s), 0.13 s later and 0.15 km away horizontally (0.03 km in depth). The original is as sensitive: from the 81 header trials within one unit (0.01 s, 0.01 minute, 0.01 km) of the study's, it ends at the RMS 0.29 s solution after 5 iterations in 48 and at the RMS 0.25 s solution after 7 or 8 in 33. `bingham_canyon_trial_precision_decides_the_stop`.
- Case study 08 (Delta, 2023-10-18 16:29, M4.2; the 11 P picks of the originals' chain, which seis's legacy picker reproduces, on the first 20 of the model's 21 layers; the closest station 53 km away, ERZ 3.2 km), measured on the study's files (seis_studies): once the damping is halved (iteration 13) the depth steps shrink, to 0.1 km at iteration 19. Located from the catalog's trial on the model's velocities in full (four decimals in km/s; the CRH files round them by up to 5 m/s), the port differed from the original by up to 171 m in depth and 0.025 s. On the files the original read, legacy mode is within 4 m and 0.005 s of it and stops at the original's iteration 19, where the original's RMS falls by 0.0005 s; from the catalog's trial (on the CRH model), legacy mode stops at iteration 20, 0.12 km deeper. On the same files the default mode's RMS falls by 0.002 s at iteration 19; it goes on to the iteration limit, iteration 21 (remark `#`, where its RMS changes by 0.0008 s), 0.16 km deeper and 0.023 s earlier than the original. With truncated calculated times and integer azimuths alone (the other legacy roundings off), the port stops at iteration 19 as well (measured with a temporary switch, 2026-12-19); either alone does not. The original also moves with its model: CRH velocities written to three decimals, as the wrapper now writes them, end its location at 30.82 km instead of 30.67 km. It is as sensitive to its trial: from the 81 header trials within one unit of the study's it stops at iteration 19 in 11, at 20 in 40 and at 21 in 30, between 30.66 and 30.90 km (independent review, 2026-12-19). The study's model is the one of HypoDD's example 2 (`hypoDD.inp`, labelled CONCORD-CALAVERAS, the NCSN's Concord-Calaveras model, which the NCSS's documentation credits to Klein, personal communication, 1991), which seis does not redistribute; the test holds the study's station and phase files with the CRH files the wrapper writes for the model of `seis.examples.make_synthetic` instead. There the steps shrink to 0.031 km before iteration 8, below `DQUIT`, and the original and both modes stop there (the original and legacy mode at 9.27 km, the default mode 0.02 km shallower); from the catalog's trial legacy mode goes on to iteration 10, 0.03 km deeper. `delta_trial_precision_moves_the_stop`.

Neither is a defect of the port: on identical files legacy mode follows the original's iterations in both, and the default mode's exact times and azimuths are deliberate differences. It need not on every event: on Delta's picks in 23 seis P models (layered and gradient-like, 2026-12-19), legacy mode stopped at another iteration than the original in 6. In two of them the original's RMS change at the deciding iteration was within 2.5% of `DRQT`, a margin of the size of the single-precision differences; in the other four the margins were 9-96%. The cause is the difference between single and double precision, amplified by the truncations ("Single precision in the original").

The comparison behind this (2026-12-23) uses the RMS, hypocenter, times and azimuths of every iteration, printed by both programs. "Apart" means beyond the Python oracle's tolerances (50 m horizontally, 100 m in depth):

| Same files, legacy mode against | Files | Same iteration | Apart |
|---|---|---|---|
| the original | 81 header trials each of case study 08 (two sets of picks) and 10 | 188 of 243 | 32 |
| the original, its truncated times and azimuths and its ray derivatives given to the port | the same | 243 of 243 | 0 |
| the original in double precision | the same | 236 of 243 | 4 |
| the original in double precision with exact angle constants | the same | 243 of 243 | 0 |
| the original | case studies 01, 14 and 19 (3,001 events) | 2,190 | 247 |
| the original in double precision with exact angle constants | the same | 2,995 | 2 |

In every trial that ended apart, a truncated time or azimuth differed first. The six events of the last row that stop elsewhere are two with a station due south ("Azimuth of a station due north or south") and four with a time within 2e-6 s of a hundredth, which the resolution of epoch seconds (2e-7 s) decides.

Events far outside their network amplify such differences by themselves. Of the 3,844 solutions of case study 02's 32 configurations, 3,040 stop at the original's iteration (420 are apart) and 3,829 at that of its double-precision build with exact constants (13 apart). In the 18 that differ from that build, every travel time of iteration 1 is the same in both programs and the residuals differ by at most 2e-7 s, the resolution of epoch seconds. With residuals on the steep part of the residual taper the difference can grow a thousandfold in one iteration, until a time falls on the other side of a hundredth, or, in one event 220 to 280 km from its stations, the stop test itself does.

A comparison with the original of a poorly resolved event is fair only on the inputs as the original reads them (the trial and the model at their file precision, not only the pick times), and only legacy mode can be expected to stop where the original does; the default mode may stop a step or two away.

### Golden results

`tests/golden.rs` runs seven synthetic data sets of 100 events: CRH with an S model; CRH with a P/S ratio, the testone weighting and station delays, with free depths, header trials and fixed depths; CRT; CRL; CRV. Each runs in the default and the legacy mode (14 case-modes), and each run checks three things:

- **One thread equals all threads**, bit for bit (FNV-1a digests of every column). Always asserted.
- **Tolerance pins**, always asserted, of every value of every column, element by element, against the fixtures `tests/data/golden/<case>.txt.gz` (one gzip-compressed text file per case, both modes, floats as shortest round-trip decimals):
  - the integer columns (status, invalid pick, datum stations, weighted and valid counts, iterations, free parameters), the remark and quality letters and the stopped-far and skipped-pick flags, exactly;
  - the 17 event float columns (origin time, hypocenter, depths, datum, statistics, trial depth, and the error axes, covariance and singular values row by row) and the 8 pick float columns (about 3,000 rows a case), 400,632 values in all, NaN matching NaN, within `1e-7 + 1e-13 * |value|`. The test asserts that every tolerance is below 1e-6.
  - Origin times are pinned relative to each event's first pick time (an exact difference of under a minute) within 5e-7 s. The origin time itself is computed near the epoch, 1.6e9 s, where one ulp is 2.4e-7 s: a libm difference that rounds the time the other way moves it by one ulp, which the tolerance covers with a margin. A change of 1e-6 s fails it.

  The fixtures hold 6.5 MB of text, 2.36 MB compressed (`flate2`, a dev-dependency). `SEIS_GOLDEN_PRINT` follows the same rule as `SEIS_GOLDEN_EXACT` (the switch rule of AGENTS.md, Testing): `SEIS_GOLDEN_PRINT=0` or an empty value leaves the fixtures alone.
- **Exact digests** of every column, bit for bit. Asserted only when `SEIS_GOLDEN_EXACT` is on (the switch rule of AGENTS.md, Testing) on linux x86-64. Otherwise a mismatch prints `note: <case>: exact digest differs` (to stderr, also without `--nocapture`) and the test passes on the pins. Set on another platform, it prints `note: exact check skipped on this platform`.

The digests were generated from the crate before the kernel optimizations (commit 0893d745) and have not changed since, also through the migration onto the shared core, but for the default mode of `crh_header_trial`: four of its trials are near a layer top and now start below it. A change meant to keep the results bit for bit is proven to do so only by a run with `SEIS_GOLDEN_EXACT=1` on linux x86-64. A change meant to alter results rewrites the fixtures and prints new digests (`SEIS_GOLDEN_PRINT=1`, see the test's documentation), and says why they moved.

Exact digests depend on the math library: `sin`, `cos`, `tan`, `asin`, `atan`, `atan2`, `cosh` and `ln` (geometry, rays and the gradient models) may differ in the last bit between libms and between code paths of one libm, and the iterations carry those bits into every later value. Measured 2026-12-14 on x86-64 over every pinned value (glibc, release build, all 14 case-modes):

| math library | exact digests changed | integer, letter, flag and NaN pins | largest change of a float value | largest change of an origin time |
|---|---|---|---|---|
| glibc, default (FMA) path | 0 of 14 | unchanged | 0 | 0 |
| glibc without FMA (`GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`) | 10 of 14 | unchanged | 1.8e-11 (a gap) | 0 |
| OpenLibm (`LD_PRELOAD` of Julia 1.12's `libopenlibm.so`) | 14 of 14 | unchanged | 1.7e-9 (a covariance entry of 49 in `crh_header_trial`, 3.4e-11 relative) | 0 |
| OpenLibm and glibc without FMA | 14 of 14 | unchanged | 1.7e-9 | 0 |

No iteration count, remark, quality letter or weighted count changed. The iterations amplify last-bit differences (up to 3.4e-11 relative in the covariance of a poorly constrained event) but did not flip a discrete decision in these cases. Another platform could flip one (a convergence test, a singular value at `EIGTOL`). The integer pins then fail, and the case must be investigated, not the tolerance widened. The tolerance is at least 60 times the largest measured change.

Each of these changes of any one column fails the pins, in every case and mode (`pins_catch_changes`, whose changes are those of `seis_testsupport::pins::assert_catches_changes`):

- 1e-6 added to its first or its last finite value, or an integer, letter or flag changed;
- +1e-6 and -1e-6 on two values, which leaves its sum unchanged;
- a value turned NaN;
- its rows reversed, or two unequal values swapped;
- double swaps that leave a position-weighted sum unchanged: rows `i, i + d` and `k, k + d` with values `a, b` and `b, a` at least 1e-4 apart, 82 in the 14 case-modes.

Changes to the engine were caught as well. These were tried by hand on `locate.rs` with the sampled pins and reverted, and run without `SEIS_GOLDEN_EXACT`; each changed a value by at least 1e-6, which the pins of every value also catch:

- Starting every trial 1e-6 km deeper (`ev.locate(&trial, z0 + 1e-6)`) failed the trial depth, depth, model depth, ERZ and error axis pins.
- Adding 1e-6 to the latitude of event 50 failed `latitude[50]`.
- Reversing the event order of the results before `Locations::collect` failed the integer pins (counts, iterations) and the float pins.
- Swapping the latitudes of events 0 and 1 failed `latitude[0]`.
- Swapping the first two pick rows of events 0 and 1 failed the pick pins.
- Reversing each event's pick rows failed the pick pins.

Adding 1.0 to every `pick_distance` in `result.rs` failed `pick_distance[0]` with `SEIS_GOLDEN_PRINT=0` and with `SEIS_GOLDEN_PRINT=` (empty), and left the fixtures unchanged.

A CI job may set `SEIS_GOLDEN_EXACT=1` on a linux x86-64 runner once its digests match; every other platform relies on the pins.

## Migration onto the shared core (2026-12-14)

Hypoinverse now uses the shared layer:

- **Rust crate.** `seis_core::time` (`days_from_civil`, `civil_from_days`, `epoch_seconds`) for archive minutes in `formats/fortran.rs`; `seis_core::geo` (`wrap_dlon` in `utm.rs`, `normalize_longitude` in `locate.rs`); `seis_check` for the station, pick and event counts, the event offsets and the values in `config.rs` and `input.rs` (`HypoError::Check`). The golden digests did not change: the crate's results are bit for bit those of before.
- **Bindings.** `common.rs`: `view`, `view_opt`, `value_error`, `same_len`, `limit`, `Addresses`, `Columns`, `MAX_ROWS` and `detach` (every rayon call).
- **Python.** `seis.core.tables` (`to_tables`, `new_rows`, `output_results`, `check_input`), `select` (`preferred_origins`, `phase_picks`, `join_stations`), `params.Defaults`, `checks.as_1d`, `times` and `warnings`. The catalog is read once into event tables, and the picks, stations and trials are columns; the origins and arrivals go back through `output_results`. The reference wrapper reads the catalog and writes its results through the same code.

The pick-weight rule of `seis.core._relative` (`time_weight` when finite, else 1) does not apply: Hypoinverse weights picks by weight codes from their uncertainties, as before.

A before/after run compared the catalog API and the reference wrapper on adversarial catalogs. The pre-migration package was the `src/seis` tree of the merge's parent (8956b5b^1, with its own `_catalog.pick_table`), run against the same extension. Two sets of catalogs:

- 20 catalogs (18 through the reference wrapper): duplicate picks, repeated pick resource ids, and picks shared between events; missing stations (DataFrame and Inventory); several origins, dangling preferred origins, no origin, and origins without a depth or time, or with a zero epicenter; a preferred origin of another event; NaN and infinite uncertainties (default and custom thresholds); events and picks without resource ids, and repeated events; S picks without P, picks without times and phase hints; legacy mode with several trial depths, a CRH model, fixed depths, no catalog trials, and 40 noisy events.
- 29 catalogs (all also through the reference wrapper): no events, no picks, every event failing; stations across the antimeridian, at longitudes beyond 180 or with 360 added, NaN or infinite coordinates and elevations, station-level DataFrames, a repeated inventory epoch; times before 1970 and at a leap second; picks with no location code or network, lowercase phase hints, other phases, a far pick; uncertainties with only an upper or a NaN lower or upper; the same event object listed twice; 200 events.

The comparison canonicalized every new origin (time in ns, latitude, longitude, depth, uncertainties, quality counts, comments and arrivals), the errors and the warnings. After core round 4, 41 of the 49 catalogs through the API (15 of the 20 and 26 of the 29) and 13 of the 18 of the first set through the reference wrapper were identical, bit for bit. (The 29 were then run through the API twice by mistake; the reference wrapper's run of them is below.) The input catalog was unchanged in every run. The differences were all listed below:

- the preferred origin of another event, picks without ids, events without ids, a NaN station latitude, and the same event object listed twice: intended;
- a repeated pick resource id: the same locations, with core's `DataSkippedWarning` in place of a `DuplicatePickWarning`;
- two uncertainty catalogs with an explicit NaN in a `QuantityError` field (`uncertainty=nan` with lower and upper given; a lower with `upper_uncertainty=nan`): NaN now counts as missing. With `None` in place of each explicit NaN, the three uncertainty catalogs are identical through both paths.

Since core round 5, core's `epoch_seconds` is exact, and moves about a quarter of present-day pick times by one ulp (2.4e-7 s). Rerun on the same catalogs (the cases above left out of the sizes), the port's locations move by up to one ulp of the origin time (256 ns), 7e-9 degrees and 1.9 mm of depth (legacy mode and the 200-event catalog); no count, arrival or warning changed. Bit for bit, 0 of the 20 and 6 of the 29 are identical to the parent's through the API, and all 49 are identical to those of the tree before the canonical pick order was tried and reverted (below), so these moves are the only difference besides those listed. Through the reference wrapper (its files hold times to 0.01 s) every location is unchanged: 23 of the 27 catalogs of the second set that it takes (two use settings it does not have: legacy mode and several trial depths) are identical; the others are three of the cases above and an antimeridian catalog on which hyp2000 fails in both versions (a time-out, now a segmentation fault). In the first set only the order of the arrivals changed (below).

Behaviour that changed:

- **Inputs and outputs.** `locate` and the reference wrapper take ObsPy or obsplus pydantic catalogs or events, or event tables. They return the input's kind (no keyword changes the return type) and never change the input (the former `inplace=` was removed).
  - Before, both took only ObsPy catalogs and returned a deep copy. Now results share unchanged objects with the input; deepcopy to edit them. Every output event is an event of its own with its own lists (an unlocated event equals its input event), and shares its picks, older origins and other objects with the input.
  - The settings, the weight thresholds and the models are checked before the catalog is read.
  - obsplus pydantic catalogs hold times to the microsecond, so their locations differ from those of the same ObsPy catalog by up to 0.5 microseconds of pick time.
  - Tests: `tests/hypoinverse/test_hypoinverse_catalog.py::test_input_kinds_agree`, `test_tables_with_events_interleaved`, `test_input_is_unchanged`, `test_checks_come_before_the_catalog_is_read` (a catalog whose `.events` and `__iter__` fail).
- **Preferred origins** are looked up within the event (`select.preferred_origins`), else the event's last origin.
  - Before, ObsPy resolved a preferred origin id of another event's origin to that origin. Its time then skipped the event's picks, and the event was not located.
  - Test: `test_preferred_origin_of_another_event_is_not_used`.
- **Picks without resource ids** get a content id from `to_tables`, and their arrivals link to them.
  - Before, all such picks shared the key `"None"` when stations were counted, so the used and associated station counts missed one station (15 instead of 16 in the comparison). The locations were the same.
  - Test: `test_picks_without_ids_are_linked`.
- **Events without resource ids** get a content id (`smi:local/seis/tables/event/<digest>`).
  - Located events carry it in the output, and warnings name it. Events that are not located are returned as they were, without an id.
  - Test: `test_events_without_ids_get_one`.
- **Repeated events** (an event and its copy) are located alike. Warnings name the copy `x#2`; before, it was `x`.
  - The same event object listed twice gives two output events with one new origin each. Before, the output's deep copy kept them one object, which got both new origins.
  - Test: `test_repeated_events_are_located_alike`.
- **Repeated pick resource ids.** `to_tables` keeps the first pick of a repeated resource id (a pick appended as a copy) and leaves the others out, with core's `seis.warnings.DataSkippedWarning`; the event is located as without the copy.
  - Before, the copy reached the pick table and was left out as a second pick of its channel and phase, with a `DuplicatePickWarning`. The locations are the same; the warning differs.
  - Test: `test_repeated_pick_id_uses_the_first`.
- **Stations without coordinates.** A channel without a finite latitude and longitude has no coordinates, in every program of seis: its picks are left out with a `MissingStationWarning`, as for a channel missing from the inventory.
  - This replaces the earlier rule (2026-12-14), by which only a NaN latitude meant "no coordinates", and an infinite coordinate or a NaN longitude was a `ValueError`.
  - A finite coordinate out of range is still a `ValueError`; a missing elevation is sea level, with a warning.
  - Tests: `test_a_channel_without_coordinates_is_missing` here, and `test_a_station_without_coordinates_is_left_out` and `test_a_coordinate_out_of_range_is_an_error` for every program (`tests/core/test_program_contract.py`).
- **Uncertainties** follow the shared rule (`seis.core.select.derived_uncertainty`) since the API audit (2026-12-16): the uncertainty where given, else the mean of lower and upper, else the one bound given; NaN means full weight (code 0). A pick with an infinite or negative uncertainty is left out with a `PickSkippedWarning`, as NonLinLoc leaves it out. Hypoinverse itself reads weight codes, not uncertainties, so the rule is seis's own, in `legacy` too. In catalogs ERH and ERZ are one-sigma uncertainties (confidence level 68.27), except the placeholder of a parameter not solved for (`hysol.for`: variance 999 km², printed 31.61 km), which the catalog leaves empty (`seis.locate.hypoinverse._catalog.solved`; test `tests/hypoinverse/test_hypoinverse_catalog.py::test_unsolved_depth_has_no_uncertainty`).
  - Before (the rule of the previous seis API, `_catalog.pick_uncertainty`): a negative uncertainty met the first threshold and got full weight, an upper bound alone was ignored (full weight), a lower bound alone was halved (a missing upper counting as 0), and an infinite one got code 4.
  - The first threshold at or above the uncertainty wins, above all of them code 4. `weight_thresholds` must be 1 to 4 finite, non-negative values in increasing order (codes 0-3; before, only their dimension was checked, and unsorted thresholds assigned codes out of order).
  - A confidence level of a pick's uncertainty converts it to one standard deviation (`seis.core.select.pick_errors`) before it meets the thresholds. Test: `test_weight_codes_are_of_standard_deviations`.
  - ERH and ERZ, the largest projections of the principal standard errors (`hysol.for`), are recorded so that consumers needing a standard deviation get them back: ERZ at the one-sigma confidence level (68.27, `depth_errors.confidence_level`), ERH without a level, as 68.27 % of a horizontal uncertainty is 1.5 standard deviations.
  - `locate` gives Hypoinverse one P and one S reading of a station, the first listed (`seis.core.select.first_picks`), while a phase file may hold a card for each channel, all of which the crate takes. A station without an elevation is at sea level.
  - Tests: `test_nan_and_infinite_uncertainties` (fails with the old rule), `test_bad_weight_thresholds`, `test_errors_are_one_sigma`.
- **Warnings.** They are the kinds of `seis.warnings`.
  - Tests: `test_shared_filters_catch_hypoinverse_warnings`.
- **Defaults.** Those of `Config::default`, which are Hypoinverse's (`hybda.for`) but for a trial depth of 5 km (its own is 7 km) and a reading error of 0.10 s (0.15 s). In Python the options have them in the signature of `locate`, the other parameters in `SETTINGS`, by Hypoinverse's own names.
  - The reference wrapper has the defaults of `locate`.
  - Tests: `tests/core/test_api.py`, `test_reference_takes_the_ports_defaults`, `tests/hypoinverse/test_hypoinverse_api.py::test_settings`.
- **Bindings.**
  - The rayon work (`locate`, `CrustModel.ray`, `trial_datums`) runs on seis's pool via `common::detach`. That pool shrinks instead of panicking when threads cannot start.
  - `CrustModel.ray` counts its rows with `common::rows_checked`: more than `common.MAX_ROWS` (2^25) rows are refused only when no input holds its rows in memory (every input broadcast, with a zero stride). An array in memory allows any number, since the output is no larger than it. Before, `MAX_PICKS` (10^7) applied to every input.
  - Some error messages changed: length mismatches (`depth has 3 elements but distance has 2`), size limits, and inputs that are not one-dimensional. Offset errors still name the argument and the rows: `picks.event_offsets[2]: must be the number of rows 2, got 1`.
  - Tests: `tests/hypoinverse/test_hypoinverse_bindings.py::test_misaligned_and_odd_strides_are_rejected`, `test_offset_errors_name_the_argument`, `input::tests::pick_validation`, `test_rays`, `test_writer_validation`, `test_thread_count_does_not_change_results`, `test_parallel_work_runs_on_the_seis_pool` (`seis.test.assert_runs_on_seis_pool` over every rayon entry point and the catalog API, 1 and 3 threads).
- **Reference station file.** The reference wrapper writes the station file from the `stations` it is given (`seis.core.stations.StationLookup`, for each picked channel), not from the port's station table, so the differential tests check the port's station handling. Halving the elevations of `_catalog._channels` fails 4 of the 12 cases of `tests/oracle_tests/test_hypoinverse.py::test_matches_reference`.
- **Pick order.** The Python API orders each event's picks as the phase cards of a Hypoinverse phase file: one card per channel, in the order the channels first appear among the event's picks in the catalog (for event tables, table row order), with its P before its S. The reference wrapper writes the same cards in the same order (`Inputs.card_starts` mirrors the engine's rule, and an S that does not fit its P's card is a card of its own on both sides; before, the wrapper wrote such an S before its P). Two rules depend on the order of the cards, in the original and in the port alike: the reference minute of the six-minute window is the first card's (its P's minute, if it has one); and of equally early weighted P picks the trial starts below the last (`hytrl.for`). At equal distances the depth datum takes the first channel, where the original's choice is its heapsort's (see "Depth datum" above). Reordering an event's picks can therefore change its location, and so can the engine's sums, in the last bits. Tables may interleave the picks of several events: that order does not matter.
  - A canonical order (by channel and phase) was tried and reverted: it changed those choices, not only roundoff (review, 2026-12-14). Catalog order of the picks themselves was then used for a round, which let an S listed before its P on the same channel anchor the window where the original (the card's minute is the P's) does not (review, 2026-12-14).
  - The arrivals keep the catalog's pick order, through the reference wrapper too (whose arrivals were in hyp2000's output order).
  - Tests: `tests/hypoinverse/test_hypoinverse_catalog.py::test_tables_with_events_interleaved` (5 interleavings, bit for bit), `test_picks_are_read_as_phase_cards`, `test_arrivals_keep_the_catalog_order`; `tests/oracle_tests/test_hypoinverse.py::test_reference_minute_is_the_first_cards`, `test_reference_minute_is_the_p_of_the_first_card`, `test_trial_station_is_the_last_of_equal_earliest_p` (the port and hyp2000 on both orders of the same picks), `test_reference_arrivals_keep_the_catalog_order`.
- **Text as Arrow.** The binding returns text (the readers' codes, `locate`'s `remark` and `quality`) as pyarrow `large_string` arrays, moved from Rust without a copy, and every text input (`write_stations`, `write_delays`, `write_archive`) takes them back, as well as pandas `str` Series, lists and numpy `U` arrays (core's `common::Strings`; missing values are refused). The public readers return pandas `str` arrays wrapping the binding's, without a copy. Before, readers returned lists that Python converted to numpy `U`, and `locate` returned the letters as bytes viewed as `U1`.
  - Tests: `tests/hypoinverse/test_hypoinverse_bindings.py::test_text_is_arrow_and_round_trips`, `test_outputs_are_moved_not_copied`, `test_testone_files_round_trip`, `test_archive_round_trip`, `tests/hypoinverse/test_hypoinverse_api.py`.
- **Internals removed.** `_catalog`'s `StationLookup`, `pick_table`, `Arrival`, `Solution`, `make_origin`, `attach` and its own `warn` helper are gone, in favour of the tables path; `_catalog.collect` now returns columns.

## SI base units at the Python boundary (2026-12-16)

The Python API (`seis.locate.hypoinverse`, its `formats` and `seis._seis.hypoinverse`) takes and returns SI base units: depths, distances, errors, step and distance limits (`trial_depths`, `dquit`, `dxfix`, `dzmax`, `dxmax`, `d2far`, `full_weight_distance`, `discu1`) in m, velocities in m/s, the ray derivatives `dtdr` and `dtdz` and the CRT reducing slowness `redv` in s/m. The crate, its golden and differential tests, and Hypoinverse's files (archive, CRH, CRT, commands) stay in km, km/s and s/km. Station elevations, depth datums and `ielmin` were already metres in both. The binding (`crates/seis-py/src/hypoinverse.rs`) converts at the boundary with `crate::common::units`: settings and `DEFAULTS` as they are read and written (`Metres`, the trial-depth list), `CrustModel` constructors and `parameters()`, ray inputs per element, the `trial_model_depth` input (read from the caller's array without a numpy copy into a Rust-owned km array, one value per event), the location columns before they move into numpy, and the archive columns as they are read and written. The CRT table's `kdhr` and `kt` stay the file's integer codes (`kdhr` in units of 100 m). `eigtol` keeps the scale of Hypoinverse's derivative matrix (an origin-time column with no unit, spatial columns in s/km). The catalog comment now gives the model depth in m (`Hypoinverse model depth 2450.000 m, depth datum 710.000 m`) and the principal errors in m. The reference wrapper converts its metres to km where it writes the phase and command files and back where it reads the archive. m to km is a division by 1000, which keeps the whole-metre values of the tests exact; the oracle tolerances are unchanged, now written in m (50 m horizontal, 100 m depth). Tests: `tests/hypoinverse/test_hypoinverse_bindings.py` (`test_models`, `test_rays`, `test_settings`, `test_read_archive_known_values`, `test_inputs_are_not_copied`), `tests/hypoinverse/test_hypoinverse_api.py::test_origin_table_reads_missing_comments`, `tests/io/test_io_models.py::test_crh_with_a_vp_vs_ratio`, `tests/oracle_tests/test_hypoinverse.py`.
