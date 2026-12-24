### Added

- A table of picks is a catalog: every program takes a DataFrame with the columns `event_id`, `station`, `phase_hint` and `time`, as it took `{"picks": table}`. Another DataFrame is an error that names the columns it lacks and says how to give it.
- `seis.detect.associate`: the `events` table of the result has a column `is_new`, True for the events that were found. ObsPy objects hold it in `extra`, pydantic ones in a comment, as other fields of seis's own.
- `seis.detect.scan`: a detection has the `event_time` of the known event that it is most like, the `sampling_rate`, and `magnitude_uncertainty_shared`, the part of the uncertainty that all stations have in common.

### Changed

- `seis.detect.associate` takes the catalog in place of the detectors: `associate(detections, catalog)`. It can be the one that the detectors were made of, the same events located since, or a larger one that has them. All of its events are known: those that the detectors were not made of came back as new ones. The result is a catalog of the same kind, no longer always event tables. If no event of the catalog has an origin, it is an error.
- `seis.detect.associate`: a new event has the picks of the known event that it is most like, moved in time, on their channels. For detectors of one event, the default, only the channels can differ, where another instrument of the station detected the event. With groups the picks were means over the events of a detector: in a made-up swarm of 48 events they move by up to 0.08 s.
- `seis.detect.scan`: detectors without thresholds are an error that names `set_thresholds()`.
