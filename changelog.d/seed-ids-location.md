### Fixed

- `seis.Patch.from_timeseries` reads the codes of an id whose location holds a dot: `XX.A.0.0.HHZ` is the location `0.0`. The patch had the ids as names along `channel`, without codes.
