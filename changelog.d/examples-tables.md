### Changed

- The examples (`seis.examples.load`, `make_synthetic`, `make_source`) give their events as `seis.core.EventTables` (`.catalog`) and their stations as a `seis.Inventory` (`.inventory`), and need no ObsPy; they were ObsPy's. `seis.core.to_catalog(ex.catalog)` and `ex.inventory.to_obspy()` give ObsPy's objects. The times of `.truth` are `datetime64[ns]`. The values are the same, times to the nanosecond; the picks and origins have fixed ids.
