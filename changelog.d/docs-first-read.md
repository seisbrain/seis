### Changed

- The tutorial ends with [an earthquake of your own](https://seisbrain.github.io/seis/user-guide/workflow.html#download): events with their picks, stations and waveforms fetched from a data centre into files, and what differs from the example data.
- `MissingWaveformWarning` of the differential times by cross-correlation speaks of records and waveforms, no longer of traces and a stream.

### Fixed

- The install command of the documentation asks for `"seis>=0.0.1"`, which the first release matches; `"seis>=0.1"` did not.
- `seis --help` and `seis test --help` say that `seis test` runs short checks of most programs, not of every one.
- The blocks of the GrowClust and HypoDD guides on cross-correlation times run as they stand. The HypoDD guide says that `solver=None` does not take `DEFAULTS["solver"]`.
