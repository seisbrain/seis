### Changed

- Event tables and pydantic catalogs are written to QuakeML without making ObsPy objects. The files are the same as before, and are written in about half the time. Reading QuakeML into event tables no longer makes ObsPy objects either.
- `seis.core`, `seis.io`, `seis.taup`, `seis.citations` and the location, association and HASH programs no longer import ObsPy until an ObsPy object comes in or goes out, and run on event tables and station DataFrames without it. StationXML, inventories and waveforms still need it.

### Fixed

- A time with a space and a time zone (`2020-01-01 12:00:00-05:00`), read from QuakeML or given as text to a pydantic event object, is the time it says. It was dropped or read wrongly.
- `sio.read_events` and `sio.write_events` name the formats they know when ObsPy is not installed and the format is unknown.
- `sio.write_events` writes a single pydantic `Event` to QuakeML; it raised `TypeError`.
