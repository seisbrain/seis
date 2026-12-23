### Added

- `seis.detect`: subspace detection, after Detex. `make_detectors()` groups the events of a catalog that look alike at each station and makes detectors of them, `set_thresholds()` sets their thresholds from a number of false alarms a day, `scan()` runs them over records of any length, and `associate()` joins the detections of several stations into new events with picks and magnitudes, which the relocation programs and `seis.catalog` take.
- `seis.examples.make_swarm()`: continuous records of a swarm of small earthquakes, most of them too small to be picked, with the truth.
