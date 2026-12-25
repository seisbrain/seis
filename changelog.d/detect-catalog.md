### Added

- A table of picks is a catalog: every program takes a DataFrame with the columns `event_id`, `station`, `phase_hint` and `time`, as it took `{"picks": table}`. Another DataFrame is an error that names the columns it lacks and says how to give it. A warning names the columns that are left out, also of a table of seis's own: `phase_picks()` gives a `time_weight`, which only a whole catalog keeps.
- `seis.detect.associate`: the `events` table of the result has a column `is_new`, True for the events that were found. ObsPy objects hold it in `extra`, pydantic ones in a comment, as other fields of seis's own.
- `seis.detect.scan`: a detection has the `event_time` of the known event that it is most like, the `sampling_rate`, the `magnitude_type` of the known magnitudes, and `magnitude_uncertainty_shared`, the part of the uncertainty that all stations have in common.

### Changed

- `seis.detect.associate` takes the catalog in place of the detectors: `associate(detections, catalog)`. It can be the one that the detectors were made of, the same events located since, or a larger one that has them. All of its events are known: those that the detectors were not made of came back as new ones. The result is a copy of the catalog, of the same kind and no longer always event tables, with the new events at its end. It is an error if no event of the catalog has an origin with a time, position and depth, or if there are detections at a station at which it has no pick, and a warning says if the detections are of fewer stations than `min_stations`.
- `seis.detect.associate`: a new event has the picks of the known event that it is most like, moved in time, on their channels. For detectors of one event, the default, only the channels can differ, where another instrument of the station detected the event. With groups the picks were means over the events of a detector: in a made-up swarm of 48 events they move by up to 0.08 s.
- `seis.detect.scan`: detectors without thresholds are an error that names `set_thresholds()`.

### Fixed

- `seis.detect.associate`: where only some events of a group have a magnitude, the uncertainty of the new magnitudes counts these alone. It counted all events of the group, and was too small.
- `seis.detect.associate`: a detection exactly `max_time_difference` before a known event is that event, as one after it was.
- Programs that read no picks see the events that only the picks or amplitudes name in a mapping of tables, and warn if they have no origin. They gave an empty result without a word.
