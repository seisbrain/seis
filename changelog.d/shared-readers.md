### Changed

- Every function that takes a catalog also takes the path of a file or one table, of picks if it has a column `station`, else of events, which needs no `event_id`; a CSV or Parquet file is such a table. Every function that takes stations also takes a path. `hash.focal_mechanisms("events.xml", "stations.xml", "model.csv")` works, and `catalog.b_value("events.csv", 2.0)`.
- A column that a table lacks or has under another name is an error, the same for every table: "events: there is no column latitude; is it `lat`?".
- `real.io.write_stations` and `read_picks`, and the readers and writers of `hypodd.io`, take the stations that every program takes: `real.io.read_picks` needs their coordinates too, not only their codes. `real.io.write_stations` writes a line for each station, at its first channel.
- `io.write_events(..., "csv")` and `"NLLOC_OBS"`, which ObsPy wrote, are errors: a name means one format, to read and to write. Instead: `core.to_catalog(catalog).write("events.csv", format="CSV")`, likewise `"NLLOC_OBS"`.

### Removed

- `core.tables.check_input`: `object_kind` gives the kind of a catalog.
