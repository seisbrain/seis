# Porting notes: seis-catalog

Completeness magnitudes and b-values come first, [declustering](#declustering) after them.

The methods are written from the papers: the b-value of Aki (1965) and Utsu (1966), its form for grouped magnitudes by Tinti and Mulargia (1987), the standard deviation of Shi and Bolt (1982), the completeness magnitudes of Wiemer and Wyss (2000), Cao and Gao (2002) and Woessner and Wiemer (2005), and b-positive by van der Elst (2021). There is no original program. SeismoStats 1.0.1 (AGPL-3.0) is the oracle of `tests/oracle_tests/test_catalog.py`: its results were compared, and its source files were not opened.

The papers of Aki and of Utsu were read in full. The formulas of the others were taken from open papers that restate them: Marzocchi and Sandri (2003, Annals of Geophysics 46, 1271-1282) for Shi and Bolt and for Tinti and Mulargia, Mignan and Woessner (2012, CORSSA, doi:10.5078/corssa-00180805) for the completeness magnitudes, and Lippiello and Petrillo (arXiv:2306.09574) for b-positive.

## Deliberate differences

1. **The uncertainty of binned magnitudes.** Shi and Bolt's formula, `ln 10 b^2 s` with `s` the standard error of the mean magnitude, is the derivative of Aki's estimate for continuous magnitudes times `s`. seis takes the derivative of the estimate it uses, that for grouped magnitudes: `s / (ln 10 x (x + bin))` with `x` the mean above the cutoff. It is larger by `(sinh u / u)^2`, `u = b ln 10 bin / 2`: 0.4 % for b = 1 in bins of 0.1, 12 % in bins of 0.5, where Shi and Bolt's covers the true b in 62 % of catalogs instead of 68 %. For magnitudes that follow the law it is Tinti and Mulargia's asymptotic error. SeismoStats uses Shi and Bolt's as printed. Tests: `uncertainty_agrees_with_tinti_and_mulargia`, `test_the_uncertainty_covers_the_truth_as_often_as_it_should`, `test_b_value` (which takes the factor off).
2. **The a-value.** `a = log10 n + b (Mc - bin / 2)`: the events of the lowest bin start at its lower edge, as in Utsu's estimate of b, so a does not depend on the bins. CORSSA and SeismoStats take `log10 n + b Mc`, which is `b bin / 2` larger: with bins of 0.5, 10^a is 1.8 times the true number of events above magnitude 0. Tests: `grouping_and_rounding_do_not_matter`, `test_known_b_value_and_a_value`, `test_b_value`.
3. **Magnitudes are grouped by seis.** SeismoStats expects magnitudes already rounded to the bins it is told. seis groups any magnitudes into bins centred on the multiples of the bin width, with those on an edge in the upper bin (to 1e-4 of a bin, as 2.35 / 0.1 is not quite 23.5). Test: `edges_and_cutoffs`.
4. **The range of b-value stability.** The mean is over the cutoffs from the tested one up to, not including, the end of `stability_range`: 5 for 0.5 and bins of 0.1, 3 for bins of 0.2. SeismoStats divides by the same number, but at some cutoffs (1.7 in bins of 0.1, for one) it sums one b-value more, as the end of its range is then rounded up; the instability it reports there is wrong. seis asks for all the cutoffs of the range, so the highest cutoffs are not tested. Tests: `cutoffs_in_the_stability_range`, `test_completeness_magnitude` (2294 cutoffs in bins of 0.01, 0.1 and 0.2, with SeismoStats's surplus value added where it has one).
5. **Goodness of fit.** The default is 95 %, not the 90 % of Wiemer and Wyss (2000), with which b is 14 % too small in simulations of a gradual fade-out, and 6 % with 95.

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
4. **Look-ahead time.** `tau_min` for the largest event of a cluster and for those before it. It is computed once, when the turn of event `i` comes, while the reach follows at once when a link gives its cluster a larger event.
5. **Settings.** `tau_min` 2 days, `tau_max` 10 days, `p` 0.99, `xk` 0.5 and `xmeff` 1.5 are built in. The smallest magnitude that it asks for only rejects events.

### Deliberate differences

1. **Main shocks of equal magnitude.** The first in time; CLUSTER2000 keeps the one that was in the cluster first, which depends on the order of links. Test: `links_join_clusters`.
2. **An event in no cluster** reaches `radius_factor r(M)`. CLUSTER2000 adds the radius of magnitude 0, 11 m.
3. **Distances** are on a sphere of 6371 km, not the ellipsoid (up to 0.7 %). CLUSTER2000 can reduce them by the errors of locations; seis does not.
4. **All latitudes and dates.** CLUSTER2000 reads southern latitudes as northern ones, and gives some pairs of events across the end of a year a wrong time. The oracle test stays north and within one year.
5. **Windows** of main shocks only. bruces gives aftershocks windows of their own, as linked-window methods do. The oracle test accepts an event that only bruces removes if it is in the window of an aftershock.
6. **Years** of the nearest-neighbour distance have 365.25 days; those of bruces are calendar years, up to 0.2 % off.

Depths are optional: with one missing, the distance is that of the epicentres. Events at the same time are never each other's parent.

`test_links` compares the catalogs whose clusters are the same with all distances 1 % larger and, for differences 2 and 3, 1 % and `0.25 / radius_factor` smaller. That is 390 of 600, and all agree.

### Performance

The nearest neighbours are found by comparing all pairs, on all threads: 0.05 s for 10,000 events and 5 s for 100,000 on 24 threads (64 s on one), without the reading of the catalog. A bound on the logarithm from the bits of the numbers, about 15 lines more, was ten times as fast with the same result (0.5 s) and is left out as long as nobody waits for it. Each event is a unit of work, so results do not depend on the number of threads. Windows and links look at most at the events of the next 3 years and 10 days, and are serial: 0.6 s each for 100,000 events with the reading.
