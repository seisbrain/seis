### Changed

- `seis.locate.growclust.relocate` with a layered model: without `tt_ddep` and `tt_ddel`, the steps of the travel-time tables shrink with the network's width below 25 km, to 20 m in depth and 40 m in distance at the least. With 500 and 1000 m, relocation made the depths of a network 2 km wide worse than before.
- `seis.greens.hspec96.compute` refuses a call at ten times as much work as before, about three hours of one core.

### Fixed

- Stores that `seis.greens.compute_for_pairs` makes for other depths or distances, with one `max_frequency` and `sampling_rate`, have equal leads, so that `seis.greens.concat` joins them.
