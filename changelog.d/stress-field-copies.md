### Fixed

- `seis.source.satsi.stress_field` no longer stops with an internal error where a cell with neighbours has very many copies of one mechanism (30,000 in one case). Such a cell determines no stress, so it has NaN and a warning, unless the cells it is connected with decide.
