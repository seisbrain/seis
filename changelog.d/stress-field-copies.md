### Fixed

- `seis.source.satsi.stress_field` no longer stops with an internal error where a cell with neighbours has very many copies of one mechanism (30,000 in one case). It raises a `ValueError` that names the cell and the reason.
