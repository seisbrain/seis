### Added

- `seis.core.EventTables.replace(**tables)` returns new event tables with the tables named replaced, normalized and checked as the constructor does them, and the other tables and `unread` kept.

### Fixed

- scipy is now a declared dependency (seis imports it; it was installed only through ObsPy).

### Changed

- `seis.core.EventTables` are immutable. A table is a fresh copy on every access (`tables.picks`), so editing the frame you got with pandas no longer changes the tables. `tables.picks[col] = values` and `.loc` writes such as `tables.picks.loc[rows, col] = value` used to change the tables; now they change only a temporary copy, and pandas at most warns (`ChainedAssignmentError`). Edit a frame and make new tables with it instead: `picks = tables.picks; picks[col] = values; tables = tables.replace(picks=picks)`. Assigning a table (`tables.picks = picks`) or any other attribute raises `AttributeError`. The constructor keeps copies of the frames it is given, so editing those afterwards does not reach the tables either.
