### Added

- `seis.source.isola.moment_tensors` gives a `SearchEdgeWarning` for solutions whose best trial source or time shift is at an end of the search, naming the ends.

### Fixed

- `seis.source.isola.moment_tensors` without `store=` computes a store with a grid of depths, not one depth for each station, so that stations of many elevations and burial depths no longer stop with a `GreensStoreError` (#138). At high sampling rates it computes a narrower band where the full one is too large.
