### Changed

- `seis.detect.make_detectors` makes a detector of each event by default (`min_cc=1.0`, before 0.5). In two days of aftershocks this found three times as many small events, and in small swarms as many as groups do. `min_cc=0.5` gives the groups of before.
- The uncertainty of the magnitudes of new events comes from all known events of an instrument, not from those of one detector. It is too large where these are at several places.
