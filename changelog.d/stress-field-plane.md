### Fixed

- `seis.source.satsi.stress_field` no longer stops with an internal error where a cell with neighbours has thousands of mechanisms on the same plane, as given or as a bootstrap sample draws them. It raises a `ValueError` that names the cell and the reason.
