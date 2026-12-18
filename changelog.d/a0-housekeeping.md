### Fixed

- scipy is now a declared dependency (seis imports it; it was installed only through ObsPy).

### Changed

- `seis.core.EventTables` gives a fresh copy of a table on every access (`tables.picks`), so editing the frame you got with pandas (`.loc` writes, new columns) no longer changes the tables; the constructor keeps copies of the frames it is given. To keep an edit, build new tables.
