### Changed

- `seis.locate.hypodd` weights differential times by inter-event distance as the original does. Once an iteration of a cluster has succeeded, WDCC and WDCT taper the weights of the pairs they keep: by (1 − (s/WDCC)⁵)⁵ for cross-correlation data and by (1 − (s/WDCT)³)³ for catalog data. Before, they only removed the pairs beyond them. Relocations with distance cutoffs change. On HypoDD's example 2 the median depth difference from the original drops from 47 m to 2 m, and on example 1 the RMS difference drops from 2.1 / 4.0 m to 0.3 / 0.4 m (issue #37).
- The warning about dropped differential times (`seis.warnings.DifferentialTimeSkippedWarning`) of `seis.locate.hypodd.relocate` and `relocate_tables` also names differential times with a weight above 0 but below 1e-5, which were dropped without one.
- The HypoDD reference wrapper (`seis.test.reference.hypodd`) writes its inputs in full (`.17g`), within the line lengths hypoDD and ph2dt read, and gives hypoDD its own event file rather than ph2dt's, which rounds coordinates to 1e-4 degrees. Only origin times, magnitudes and catalog errors, which pass through to the output alone, are still rounded.

### Fixed

- In an iteration set with any cutoff on (WRCC, WDCC, WRCT or WDCT), `seis.locate.hypodd` now removes the data of either type whose weight is below 1e-5 for the rest of the run, as the original does. Before, it removed them only within the data type of a residual cutoff.
- `seis.locate.hypodd.ph2dt_differential_times` uses picks of weight 0 at the default `min_weight` of 0, as ph2dt does: their pairs take places among the `max_observations` of a pair and count as links. Before, picks with weights below 1e-5 were never used.
- `seis.locate.hypodd` numbers clusters of equal size as hypoDD does, so `cluster=k` of `relocate_arrays` (CID k) relocates the same cluster. Before, the cluster with the earliest event in the catalog came first. `io.read_inputs` returns the events in the order of their ids, so the same holds for a run read from its files.
- The SVD solver of `seis.locate.hypodd` holds the cluster's mean shift with the original's weight (1 for shifts in km and s). Locations and errors change where the data hold the centroid weakly: for three events of the Crandall Canyon study by up to 25 m in depth, where they now agree with hypoDD to its printed digits; their horizontal errors drop by 6%.
- A differential time whose weight is below 1e-5, which `seis.locate.hypodd` does not use, no longer fails its two events when its time is not finite.
