### Changed

- Event tables and pydantic catalogs are written to QuakeML without making ObsPy objects. The files are the same as before, and are written in about half the time. Reading QuakeML into event tables no longer makes ObsPy objects either.
- ObsPy is imported only when an ObsPy object comes in or goes out. `seis.core`, `seis.io`, `seis.taup`, `seis.citations` and the location, association and HASH programs import without it, and run on event tables and station DataFrames without it.

### Fixed

- `sio.write_events` writes a single pydantic `Event` to QuakeML; it raised `TypeError`.
