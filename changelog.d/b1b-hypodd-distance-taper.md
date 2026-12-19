### Changed

- `seis.locate.hypodd` weights differential times by inter-event distance as the original does: once an iteration of the run has succeeded, WDCC and WDCT taper the weights of the pairs they keep, by (1 − (s/WDCC)⁵)⁵ for cross-correlation data and (1 − (s/WDCT)³)³ for catalog data. Before, they only removed the pairs beyond them. Relocations with distance cutoffs change: on HypoDD's example 2 the median depth difference from the original drops from 47 m to 2 m (issue #37).
