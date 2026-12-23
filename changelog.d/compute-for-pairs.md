### Added

- `seis.greens.compute_for_pairs()` computes a store for the sources and stations you have: give it the distance and depths of each pair and the highest frequency you need, and it chooses the distances, depths, band and start of the traces that `seis.greens.hspec96` is asked for. `seis.source.isola.moment_tensors()` chose them so before, and still does, with the same results.

### Changed

- `seis.source.isola.moment_tensors()` refuses a `velocity_model` with a fluid layer (vs 0) before it looks at any event, with a `ValueError` that says so; it was a `GreensStoreError` at the first event.

### Removed

- `DISTANCE_SPACING`, `GEOMETRY_SPACING` and `SHALLOW_DEPTH` of `seis.source.isola.core`: the docstring of `seis.greens.compute_for_pairs()` has the spacings.
