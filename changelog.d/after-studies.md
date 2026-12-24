### Changed

- `locate.invert_velocity_model` has its defaults in the signature. `locate.VELOCITY_DEFAULTS`, `locate.VELOCITY_LIMITS` and `waveform.SLOPE_LIMITS` are gone; the errors name the limits.

### Fixed

- `detect.make_detectors` warns of picks without waveforms only at stations that have records, and no longer passes on a harmless `RuntimeWarning` of SciPy.
