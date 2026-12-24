### Changed

- An event id, or another id, that pandas read as a float (`1.0` for an event `1`, in a column with a gap) is refused, as a code is, in event tables, the picks of `select.phase_picks`, differential times, the detections of `detect.associate`, HASH's `sp_ratios` and the fits of `source.source_parameters` and `source.spectral_magnitudes`. Before, it matched no event `1` of another table, and its rows were left out, often without a word. The error says how to read the file: `dtype={"event_id": str}`. An id may stay an integer.
- A differential time without an event id is an error. Before, it was left out with a warning.
- A successful fit without an event id is an error in `source.source_parameters` and `source.spectral_magnitudes`. Before, such fits were averaged as those of one event.

### Fixed

- `source.source_parameters` and `source.spectral_magnitudes` average the fits of each event also where its id is a number in some rows and text in others, as pandas reads a long file. Before, they took fits of other events.
- `detect.associate` takes detections as pandas reads them from a file, with integers as event ids and times as text. Before, it said that they were like events that their detectors don't have.
- `locate.catalog_differential_times` names the columns of the origins that are missing or empty, in an `EventSkippedWarning`, where fewer than two events have a time, latitude, longitude and depth. Before, its table was empty without a word.
- `octo.associate` and `real.associate` count the events at the ends of the depths searched, and Octo those at the edge of the area, in a range of depths shorter than 500 m too. Before, they said only that the range is short.
- `octo.associate` counts no events at the ends of a range of depths shorter than the boxes of its search (1500 m, `min_node_size_location`), as all events then get the depth in its middle. Its `SearchEdgeWarning` says so instead.
