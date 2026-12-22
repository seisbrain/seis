### Changed

- Every program that takes a catalog uses the same picks: of each event, station and phase (P or S) the first listed, whatever its channel and hint, with one `DuplicatePickWarning` that counts the others (`seis.core.select.first_picks`). Before, Hypoinverse used a reading of every channel, NonLinLoc of every location and phase name (a `Pg` and a `Pn`), `seis.source` and `wf.trim_to` the earliest, and HASH counted every polarity of a station. HASH takes the first P pick that has a polarity. Catalogs with one P and one S pick a station give the results they gave before.
- Picks whose `evaluation_status` is `rejected` are left out by every program that locates, relocates, associates or measures sources with a catalog's picks, with a warning that counts them. They were used.
- Picks without a station code or a time, or whose phase hint names no phase (`?`), are counted in a `PickSkippedWarning`. Most were left out in silence.
- A station without an elevation is taken at sea level by every program that takes a station table, with one `MissingElevationWarning` that counts the stations. A channel without one has that of another channel of its station at the same latitude and longitude. Before, Hypoinverse, HypoDD, Octo and REAL raised, NonLinLoc failed, GrowClust left the station out, and ISOLA, `seis.taup`, `seis.greens` and `seis.source` used sea level in silence.

### Removed

- The keyword `duplicates` of `seis.locate.nonlinloc.locate`, which gives NonLinLoc one pick of each station and phase. `locate_arrays` keeps it.

### Fixed

- Hypoinverse (`seis.locate.hypoinverse.locate`) converts a pick uncertainty with a confidence level to one standard deviation before it gives the weight code, as NonLinLoc does: 0.15 s at 95 % is code 1, not 2.
- Hypoinverse's horizontal uncertainty (ERH) carries no confidence level, which the data model reads as the one standard deviation it is. At 68.27 %, a level of two dimensions, `seis.catalog.event_planes` and other readers divided it by 1.5.
- HypoDD and HASH convert the horizontal uncertainty of a catalog's origins, and HypoDD the depth uncertainty, from its confidence level to one standard deviation: HypoDD's own errors, at 95 %, were read as such. HypoDD only writes these values to its files (`event.dat`, `hypoDD.loc`) and HASH does not use its one, so no location or mechanism changes.
