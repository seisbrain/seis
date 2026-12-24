### Changed

- Every function that takes a catalog also takes the path of a file or one table, of picks if it has a column `station`, else of events, which needs no `event_id`. Every function that takes stations also takes a path. `hash.focal_mechanisms("events.xml", "stations.xml", "model.csv")` works, and `catalog.b_value(pd.read_csv("events.csv"), 2.0)`.
- A column that a table lacks or has under another name is an error, the same for every table: "events: there is no column latitude; is it `lat`?".
- `real.io.write_stations` and `read_picks`, and the readers and writers of `hypodd.io`, take the stations that every program takes. `real.io.write_stations` writes a line for each station, at its first channel.

### Removed

- `core.tables.check_input`: `object_kind` gives the kind of a catalog.
