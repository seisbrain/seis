### Fixed

- `locate.catalog_differential_times` names the columns of the origins that are missing or empty, in an `EventSkippedWarning`, where fewer than two events have a time, latitude, longitude and depth. Before, its table was empty without a word.
