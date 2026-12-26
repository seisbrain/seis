# Porting notes: seis-catalog

Completeness magnitudes and b-values come first, then [declustering](#declustering), all written from papers. The [planes of events](#planes-of-events) and the [faults that events lie on](#faults) are ported from two programs and come last.

The methods are written from the papers: the b-value of Aki (1965) and Utsu (1966), its form for grouped magnitudes by Tinti and Mulargia (1987), the standard deviation of Shi and Bolt (1982), the completeness magnitudes of Wiemer and Wyss (2000), Cao and Gao (2002) and Woessner and Wiemer (2005), and b-positive by van der Elst (2021). There is no original program. SeismoStats 1.0.1 (AGPL-3.0) is the oracle of `tests/oracle_tests/test_catalog.py`: its results were compared, and its source files were not opened.

The papers of Aki and of Utsu were read in full. The formulas of the others were taken from open papers that restate them: Marzocchi and Sandri (2003, Annals of Geophysics 46, 1271-1282) for Shi and Bolt and for Tinti and Mulargia, Mignan and Woessner (2012, CORSSA, doi:10.5078/corssa-00180805) for the completeness magnitudes, and Lippiello and Petrillo (arXiv:2306.09574) for b-positive.

## Deliberate differences

1. **The uncertainty of binned magnitudes.** Shi and Bolt's formula, `ln 10 b^2 s` with `s` the standard error of the mean magnitude, is the derivative of Aki's estimate for continuous magnitudes times `s`. seis takes the derivative of the estimate it uses, that for grouped magnitudes: `s / (ln 10 x (x + bin))` with `x` the mean above the cutoff. It is larger by `(sinh u / u)^2`, `u = b ln 10 bin / 2`: 0.4 % for b = 1 in bins of 0.1, 12 % in bins of 0.5, where Shi and Bolt's covers the true b in 62 % of catalogs instead of 68 %. For magnitudes that follow the law it is Tinti and Mulargia's asymptotic error. SeismoStats uses Shi and Bolt's as printed. Tests: `uncertainty_agrees_with_tinti_and_mulargia`, `test_the_uncertainty_covers_the_truth_as_often_as_it_should`, `test_b_value` (which takes the factor off).
2. **The a-value.** `a = log10 n + b (Mc - bin / 2)`: the events of the lowest bin start at its lower edge, as in Utsu's estimate of b, so a does not depend on the bins. CORSSA and SeismoStats take `log10 n + b Mc`, which is `b bin / 2` larger: with bins of 0.5, 10^a is 1.8 times the true number of events above magnitude 0. Tests: `grouping_and_rounding_do_not_matter`, `test_known_b_value_and_a_value`, `test_b_value`.
3. **Magnitudes are grouped by seis.** SeismoStats expects magnitudes already rounded to the bins it is told. seis groups any magnitudes into bins centred on the multiples of the bin width, with those on an edge in the upper bin (to 1e-4 of a bin, as 2.35 / 0.1 is not quite 23.5). Test: `edges_and_cutoffs`.
4. **The range of b-value stability.** The mean is over the cutoffs from the tested one up to, not including, the end of `stability_range`: 5 for 0.5 and bins of 0.1, 3 for bins of 0.2. SeismoStats divides by the same number, but at some cutoffs (1.7 in bins of 0.1, for one) it sums one b-value more, as the end of its range is then rounded up; the instability it reports there is wrong. seis asks for all the cutoffs of the range, so the highest cutoffs are not tested. Tests: `cutoffs_in_the_stability_range`, `test_completeness_magnitude` (2294 cutoffs in bins of 0.01, 0.1 and 0.2, with SeismoStats's surplus value added where it has one).

## The correction of maximum curvature

Wiemer and Wyss (2000) take the fullest bin itself. The default adds 0.2 to it, as SeismoStats does, because simulations need it: with 2000 events and a gradual fade-out, b from the fullest bin on is 5 % too small and its 95 % interval holds the truth in 40 % of the catalogs, against 1 % and 93 % with 0.2. The about page has the table; `test_the_default_correction` repeats the comparison. SeismoStats names Woessner and Wiemer (2005) for the value. Only the abstract of that paper was read, which has 0.2 as the mean underestimate of former techniques in the Landers aftershock sequence, not as a correction for every catalog.

## Performance

Rust is not needed for speed here: the work is a few sums over the magnitudes. These functions are serial, so results do not depend on the number of threads, and on bins they do not depend on the order of the events either, as the sums are of integers.

## Declustering

`decluster.rs` is written from publications. No code was ported. Two programs are the oracles of `tests/oracle_tests/test_catalog.py`:

- CLUSTER2000 (`cluster2000x.f`, U.S. Geological Survey) for the links. Its page states no terms, so `scripts/build_reference.sh` downloads and builds it, and its source was not read. gfortran refuses line 387, where it compares two logicals with `.eq.`; `cmake/cluster2000/CMakeLists.txt` replaces that operator blindly. The copy of Reasenberg's routines in ISOLA is another one and is not used.
- bruces 0.5.0 (PyPI, BSD-3-Clause) for the windows and the nearest neighbours, not for links.

Sources read, and what was taken from them:

| Source | For |
|---|---|
| van Stiphout, Zhuang and Marsan (2012, CORSSA, doi:10.5078/corssa-52382934) | the windows' formula (equation 1) and the table of Gardner and Knopoff (1974) reprinted there; Reasenberg's look-ahead time (equation 4) and standard settings (Table 3) |
| Luen and Stark (2012, doi:10.1111/j.1365-246X.2012.05400.x) | the variants of window methods |
| Werner and others (arXiv:0910.4981) | the source radius and the limit of 30 km of the links |
| arXiv:1903.07075, arXiv:2012.09053 | the order of linking and merging; that `xmeff` is the completeness magnitude |
| Baiesi and Paczuski (arXiv:cond-mat/0309485), Zaliapin and others (arXiv:0712.1303), Zaliapin and Ben-Zion (2013) | the nearest neighbours; the two normal distributions |

Not read: Gardner and Knopoff (1974) and Reasenberg (1985) themselves.

### Found by running CLUSTER2000

The sources differ or are silent on these. Each was settled with made-up catalogs in which one thing changes, then checked on 1600 random ones.

1. **Reach.** Event `i` is linked to a later one within `rfact r(M_i) + r(M_1)`, `M_1` being the largest magnitude in the cluster of `i`, and never beyond 30 km for the sum. (CORSSA's summary, after Molchan and Dmitrieva, 1992, has the factor of 10 on the largest event and 1 on the last.)
2. **Distance** is between hypocentres.
3. **Limits** of time and distance include the limit itself.
4. **Look-ahead time.** `taumin` for the largest event of a cluster and for those before it. It is computed once, when the turn of event `i` comes, while the reach follows at once when a link gives its cluster a larger event.
5. **Settings.** `taumin` 2 days, `taumax` 10 days, `p1` 0.99, `xk` 0.5 and `xmeff` 1.5 are built in. The smallest magnitude that it asks for only rejects events.

### Deliberate differences

1. **Main shocks of equal magnitude.** The first in time; CLUSTER2000 keeps the one that was in the cluster first, which depends on the order of links. Test: `links_join_clusters`.
2. **An event in no cluster** reaches `rfact r(M)`. CLUSTER2000 adds the radius of magnitude 0, 11 m.
3. **Distances** are on a sphere of 6371 km, not the ellipsoid (up to 0.7 %). CLUSTER2000 can reduce them by the errors of locations; seis does not.
4. **All latitudes and dates.** CLUSTER2000 reads southern latitudes as northern ones, and gives some pairs of events across the end of a year a wrong time. The oracle test stays north and within one year.
5. **Windows** of main shocks only. bruces gives aftershocks windows of their own, as linked-window methods do. The oracle test accepts an event that only bruces removes if it is in the window of an aftershock.
6. **Years** of the nearest-neighbour distance have 365.25 days; those of bruces are calendar years, up to 0.2 % off.

Depths are optional: with one missing, the distance is that of the epicentres. Events at the same time are never each other's parent.

`test_links` compares the catalogs whose clusters are the same with all distances 1 % larger and, for differences 2 and 3, 1 % and `0.25 / rfact` smaller. That is 390 of 600, and all agree.

### Performance

The nearest neighbours are found by comparing all pairs, on all threads: 0.05 s for 10,000 events and 5 s for 100,000 on 24 threads (64 s on one), without the reading of the catalog. A bound on the logarithm from the bits of the numbers, about 15 lines more, was ten times as fast with the same result (0.5 s) and is left out as long as nobody waits for it. Each event is a unit of work, so results do not depend on the number of threads. Windows and links look at most at the events of the next 3 years and 10 days, and are serial: 0.6 s each for 100,000 events with the reading.

## Planes of events

`planes.rs` ports `fault_network.py` of hypo_fault_imaging 0.1.1 (Sandro Truttmann, GPL-3.0, https://github.com/sandrotruttmann/hypo_fault_imaging), the program of Truttmann, Diehl and Herwegh (2023, doi:10.1029/2023JB026352): the samples of the locations, the neighbours, the rules for a plane and the 80 % of the samples. The rest of the program (classification, focal mechanisms, stress, plots) isn't ported, and neither are the files of others that it brings along: `spherecluster`, `spherical_stats.py` and the conversion to an auxiliary plane, which were not read.

### Deliberate differences

1. **Kent's distribution** of the normals (from the package `sphere`) is replaced by the main axis of their orientation tensor and by the angle about it that holds 95 % of them. Its `kappa` and `beta` are cut to whole numbers there, and set to -999 and then to the largest in the catalog where the fit fails. Mean normals agree within the scatter of the samples.
2. **`min_events`** is 8 by default instead of 5; [the about page](../../docs/about/catalog.qmd) has the numbers.
3. **Rounding.** The program rounds the mean location error to whole metres before it is squared for the smallest middle eigenvalue, and strike and dip to whole degrees. seis rounds nothing.
4. **Times.** The program writes origin times with `%H:%H:%S`, so the minutes are lost, and compares differences cut to whole hours. seis takes seconds.
5. **The resultant length** `R/N`, which the program divides by all samples, also those without a plane, isn't given. `plane_fraction` and `normal_uncertainty` tell the two apart.
6. **Coordinates** are Earth-centred, on WGS84, where the program takes metres east, north and down of a flat Earth. `errors_have_their_directions` and `a_plane_without_errors` check them.
7. **Location errors** are an ellipse in any direction for the epicentre. The program's are along the axes.
8. **A mean location error below a millimetre** counts as one, so that events on an exact line are not a plane by rounding errors.

### Random numbers and memory

Sample `s` of the seed has a stream of its own (`Rng::for_stream(seed, s)`), drawn in the order of the events, and every result has a place of its own, so results don't depend on the number of threads. They depend on the order of the events and on which are given, by as much as on the seed.

The planes of all samples are kept for the mean and the cone: 32 bytes each, up to 336 MB. A larger catalog is done in blocks of events. Every block moves all events again in the same way, which costs little beside the search. The table below has the memory of whole runs, which also holds Python (150 MB) and what the threads work with.

### Performance

`PointGrid::within` of `seis-core` visits the events within a distance without putting them in order, in the 27 cells around one.

Measured through Python with 1000 samples, on a machine that had other work:

| Events | Within reach of each | Threads | Time | Peak memory of the process |
|---|---|---|---|---|
| 314 (St. Léonard) | 17 | 1 | 0.4 s (the original: 83 s) | |
| 10,000 | 9 | 1 | 10 s | 494 MB |
| 10,000 | 9 | 8 | 1.8 s | 661 MB |
| 100,000 | 82 | 8 | 53 s | 846 MB |

## Faults that events lie on {#faults}

`faults.rs` ports `clustering.py` and `utils.py` of FaultNVC 0.2.0 (Geological Survey of Japan, AIST, Open-File Report 759, https://www.gsj.jp/publications/pub/openfile/openfile0759.html; BSD-3-Clause, `LICENSE-FAULTNVC`), the program of Sawaki and others (2025, doi:10.1029/2024JB030233): the normal at each event, the ratio of 1.25 that the events around it need, the distance, the plane through each group and its sides. The paper was not read, as it could not be downloaded; the program and its manual were.

`hdbscan.rs` is written from Campello, Moulavi and Sander (2013, doi:10.1007/978-3-642-37456-2_14), not from the package `hdbscan` that FaultNVC calls, whose source was not opened. The trials follow Hennig (2007, doi:10.1016/j.csda.2006.11.025). R's `fpc` has them under the GPL and was not opened.

### Deliberate differences

1. **Trials.** FaultNVC returns every group. seis repeats the search with halves of the events, moved within their location errors, returns only the planes that 80 % of the trials find again (`min_plane_fraction`), and says how sure the orientation and the events of each are. Without the trials, a random cloud of 500 events has about four planes. Tests: `test_planes_that_too_few_trials_find`.
2. **Flat planes only.** `min_planarity` holds for the events of a plane too, as in `event_planes`. FaultNVC leaves that to the user.
3. **Links of equal length** are joined at the same time, as Campello and others have it, so the order of the events doesn't matter, except that two at the same place and time can swap their `membership`. The package joins them one after the other. So an event with links of the same length to two groups is in one of them there, and here in neither: that is one event in 4 of the 21 planes that were compared. So a group of just `min_events` can be one for the program and not here, as at St. Léonard with 15 neighbours. Tests: `as_defined`, `test_the_order_of_the_events_does_not_matter`.
4. **No `cluster_selection_epsilon`**, which joins groups below a distance that has no unit. The example of FaultNVC uses 0.3 to put one fault together that is otherwise in four pieces.
5. **One number, `min_events`,** for the fewest events of a group, the neighbour that makes a place dense, and the fewest events for a normal. FaultNVC has three. As the event itself is not counted as a neighbour, a catalog (or a trial) of just `min_events` events has one neighbour too few, and the farthest is taken. Tests: `the_smallest_group`, `the_smallest_fault`.
6. **Events far from the others of a group** are not on its plane. In Campello and others, and in FaultNVC, a group has every event that is in it when it splits from the others. Between faults that are far apart that happens at a low density, so scattered events are in it too, most of them farther off the plane and beyond its ends than any of its own. In 20 catalogs of three faults with 510 events together and 60 scattered ones, both programs made the largest fault 1.8 times as long and 2.3 times as wide as it is. seis takes only the events of at least a third (`LEAST_DENSITY`) of the density that half of the group have, and the fault is then 1.02 times as long and 1.09 times as wide (all from the first event to the last). With a half instead, faults whose events are denser in the middle came out shorter than they are, and with a quarter some scattered events stayed. `as_original` of the binding leaves out this rule, the next and the last, for the comparison with FaultNVC. Tests: `scattered_points_near_a_group`, `as_defined`, `test_scattered_events_do_not_make_a_fault_larger`, `test_faults_with_few_events_at_their_ends`.
7. **One fault alone.** All events can be one group, which Campello and others and FaultNVC leave out. Its events are those of at least half the density that half of all events have, and its excess of mass is what they have above that. A third as above would let scattered events spoil the plane of a small fault: with 50 events and 25 scattered ones it was found in 33 % of made-up catalogs, and in 85 % with a half. It is taken if that is at least the excess of the groups within it, its events are flat (`min_planarity`), and the median of their squared distances from the plane is at most twice (`MAX_THICKNESS`) the median variance of the events around one across theirs, or a ten-thousandth (`FLAT`) of the middle eigenvalue. The last is for made-up events without scatter, which the curvature of the Earth keeps off their plane. So a thick zone passes when the events around one are nearly as thick as it is, as at Anzère with 50 neighbours of 420 events; `thickness` shows that. The rule on distances is for two faults that meet: without it, 85 % of square faults that cross at 45 degrees and 80 to 100 % of bent ones became one plane, and none with it. Tests: `one_group`, `as_defined`, `test_a_fault_alone`, `test_events_exactly_on_a_fault`, `test_two_faults_do_not_become_one`.
8. **Coordinates** are Earth-centred, on WGS84, where FaultNVC takes a flat Earth.
9. **The size of a plane** is that of a rectangle which its events fill evenly: √12 times their standard deviation along the strike and the dip, about their mean (Ouillon and others, 2008, doi:10.1029/2007JB005032). In FaultNVC it reaches from the first event to the last, so one stray event or the location errors make it larger. In made-up catalogs of three faults with 10 % scattered events the median sides were 0.99 times the true length and width, and 1.01 and 1.07 from the first event to the last; with location errors of 200 m instead of 50 m 1.00 and 0.99, and 1.13 and 1.40. Tests: `known_faults`, `test_the_size_of_a_plane`.
10. **Location errors** are taken off the covariance of the events of a group before its plane is fitted: the mean of their covariances, or as much of it as leaves no variance below 0 (`added`). FaultNVC doesn't know of them. A depth error larger than the horizontal ones otherwise makes the dip too steep. In a trial they are taken off twice, as the located events have them once and the trial adds them again. A group is a plane only if its variance along both larger axes is more than twice that of the errors. Events along a line have only their errors along one of these: the middle axis, or the largest if they scatter farther than the line is long. A fault narrower than about 3.5 depth errors can be missed with them. `as_original` leaves all of this out, and errors of 0 change nothing. `event_planes` has no such correction: `max_separation` cuts its events off by their located positions, so on a fault larger than that the dip would come out too small. Tests: `errors_come_off`, `nothing_comes_off_without_errors`, `errors_along_a_plane_only`, `test_depths_less_sure_than_epicentres`, `test_a_line_with_unsure_depths`, `test_one_source_with_an_error_ellipse`.

### Random numbers

Trial `t` of the seed has a stream of its own (`Rng::for_stream(seed, t)`): which half of the events, then the errors of these. What the trials count are whole numbers, and the normals are put in order, so results don't depend on the number of threads. The events are first put in the order of their latitude, longitude, depth, time and errors, so results don't depend on the rows of the catalog either, to the last bit. They do depend on the seed: a plane that about `min_plane_fraction` of the trials find is returned with one and not with another. Tests: `order_threads_and_seeds`, `test_the_order_does_not_decide_on_an_unsure_plane`.

### Performance

A search compares all pairs of events twice, once for the neighbour that makes a place dense and once for the spanning tree (Prim's method, which keeps one distance per event). So its time grows with the square of the number of events, and its memory with the number. For the neighbour, up to 32 distances (`MAX_HELD`) are held for every event, which needs each pair only once. For a larger `min_events` the distances of one event at a time are held; that takes as long at about 50, is faster above, and gives the same bits. The trials share the threads, and the first search has one. Test: `memory_does_not_grow_with_min_events`.

Made-up catalogs of nine faults with 10 % scattered events, 200 trials, through Python on a machine with other work:

| Events | 1 thread | 8 threads | Peak memory, 8 threads (Python with the catalog: 125 to 140 MB) |
|---|---|---|---|
| 1,000 | 0.7 s | 0.1 s | 176 MB |
| 10,000 | 26 s | 7.9 s | 266 MB |
| 30,000 | 176 s | 33 s | 296 MB |

The example of FaultNVC (2,300 events, 150 neighbours) takes 0.3 s on 8 threads. FaultNVC needs 0.6 s for one search, besides its start of 1.8 s.

## ETAS

`etas.rs` ports the model of etas 4.1.0 (Leila Mizrahi and others, ETH Zurich, MIT licence in `LICENSE-ETAS`, https://github.com/lmizrahi/etas): the rate of the aftershocks in time, space and magnitude, the reference magnitude half a bin below the completeness magnitude, the distance of unrelated events (100 lengths of the rupture by Wells and Coppersmith, 1994), the events that only trigger others, and the simulation by background and generations of aftershocks. `inversion.py` and `simulation.py` were read. Not opened were the parts for the forecasts of `hermes`, which call SeismoStats (AGPL-3.0), and `etas.oef` with its maps. Not ported are a completeness that varies, a background and productivities without a formula (flETAS), other background terms, 3D, the likelihood of a test window and the plots.

The model and its parameters are in [the about page](../../docs/about/catalog.qmd#etas). In the units of the original, `k` is the integral of its `k0` term over time and the plane, `alpha = a - rho gamma`, `p = 1 + omega` and `q = 1 + rho`.

### Deliberate differences

1. **The search.** The original alternates between the probabilities of the parents and the parameters (expectation maximization), and stops when the parameters change little. seis maximizes the same likelihood directly by Newton's method with its exact first and second derivatives, which takes 10 to 20 steps from any catalog and gives the uncertainties.
2. **The time of the catalog.** The step of the original that finds the parameters takes the *number* of aftershocks of an event in the time of the catalog, and the *density* of their times over all time: `_MStepObjective` has `log G`, with the integral of the decay over the window, and `-log T0`, with that from 0 to infinity, where the two should be the same integral. Aftershocks that are still to come thus count as missing, and `tau` is too short. On its own example it gives a `tau` of 5115 days instead of 11,546, a `p` lower by 0.01 and 340 background events instead of 332. With this mended it finds seis's parameters to 0.02 of their uncertainties (`test_etas_fit`).
3. **The region.** The original expects all aftershocks of an event in the region, also those of events at its edge and outside. seis integrates their density over the region, along its outline (`Region::holds`, tested against random aftershocks in `the_part_of_the_aftershocks_in_the_region_is_right`). The sides are straight in latitude and longitude there too, as for the choice of the events (`corners_on_the_sides_of_a_region_do_not_matter`).
4. **Unrelated events** are at least 50 km apart. Below magnitude 3.6, 100 ruptures are less, and errors of location and small `q` spread aftershocks beyond that. Their part of the integral is left out too. Twice the distance changes no parameter by more than 5 % of its uncertainty (`pairs_farther_apart_do_not_matter`).
5. **Wide distributions of the parameters** before the fit (the about page lists them) keep a catalog without aftershocks from having no best model. The original has limits of the parameters instead.
6. **The background** of a simulation is uniform on the sphere. The original's is uniform in degrees, and so denser towards the poles.
7. **The zones of aftershocks** in a simulation are those of the fit. Where `generate_catalog` of the original is given a `delta_m`, `_generate_aftershocks` passes `simulate_aftershock_radius` the completeness magnitude in place of the reference magnitude half a bin below, so that zones are `exp(-gamma * delta_m / 2)` of those of the fit in area, 6 % less for a `gamma` of 1.2 and bins of 0.1. Its forecasts (`ETASSimulation`) give no `delta_m` and are right. `test_etas_simulations` compares without bins.
8. **Distances and areas** are on a sphere of 6371 km; the original's distances on one of 6378.1 km, and its area on the ellipsoid (0.2 and 0.4 %).
9. **Times of aftershocks** are drawn from the decay without its taper and thinned by it, for the window of the simulation only and with the taper counted from its start (`a_forecast_long_after_an_earthquake_has_few_aftershocks`). The original inverts the decay with the taper numerically, or by an approximation (`approx_times`).

`Params::as_original` turns 3 to 5 off, for the comparison.

### Exactness

The integral of the decay over time is a quadrature by Gauss's rule in the logarithm of `t + c`, summed once over all times that a fit needs, in place of incomplete gamma functions, whose derivatives have no short form. It is exact to 1e-6 (`laws_have_the_right_integrals`), as is that along the outline. Near an event the sides are taken in pieces that differ from the true side by at most 1 % of the distance to the event.

### Random numbers and threads

A simulation is one stream of random numbers and serial. The likelihood is a sum over the events, in blocks of 32 that are added in one order, so that a fit is the same to the last bit for any number of threads (`a_fit_depends_on_the_events_alone`).
