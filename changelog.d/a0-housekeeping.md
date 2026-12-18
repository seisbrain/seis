### Fixed

- scipy is now a declared dependency (seis imports it; it was installed only through ObsPy).

### Changed

- `seis.core.EventTables` gives a fresh copy of a table on every access (`tables.picks`), so editing the frame you got, `.loc` writes included, no longer changes the tables; the constructor keeps copies of the frames it is given.
