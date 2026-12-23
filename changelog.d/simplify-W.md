### Changed

- `seis.source.isola.moment_tensors`:
  - `window_length` must be given. The default was ISOLA's 1024 samples, lengthened to the farthest station's distance over 2000 m/s, but only as far as the shortest record went, so one short record gave all stations a short window. Write `window_length=60.0` for stations out to 120 km: the error says which length holds the S waves of your event. Stations with shorter records are left out.

### Removed

- `seis.source.isola.WINDOW_SAMPLES`, the length of the default window.
