### Fixed

- `seis.detect.make_detectors` and `associate` leave out picks that the location of an event gave no weight, as the differential times do. A wrong pick of a known event went on to every new event like it.
