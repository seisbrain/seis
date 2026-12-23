### Changed

- `seis.source.isola.moment_tensors`:
  - `window_length` must be given. The default was ISOLA's 1024 samples, lengthened to the farthest station's distance over 2000 m/s, but only as far as the shortest record went, so one short record gave all stations a short window. Write `window_length=60.0` for stations out to 120 km: the error says which length holds the S waves of your event. Stations with shorter records are left out.
  - `covariance="noise"` needs a `noise_duration`. It took one to four windows of noise, as much as the station with the least had. Write four times the `window_length` (`noise_duration=240.0` for a window of 60 s) where the records begin that early before the origin time, else less, and the errors come out smaller. Stations without that much noise are left out.
  - Records of several sampling rates in one event are an error. Those of the rate that most stations have were used, so one station could exchange the others. Write `sampling_rate=100.0` to use the records at 100 Hz, or resample them to one rate (`patch.resample()`).
  - Of several sensors at a station, the first by location and channel code is used, `HH` before `HN`, whatever the order of the files. The first in the input was used, so the result changed with it, and the others were named in a `MissingWaveformWarning`. To use another sensor, give only its records.
- `seis.surface.measure_dispersion` leaves no period out for a record too short to tell the noise: `snr` is NaN there, `min_snr` isn't applied, and `uncertainty` leaves the noise out. To ask for a long period took the short ones away. Write `curves.dropna(subset="snr")` for what it gave.
- `seis.greens.seismograms`, its `_arrays` and `basis_` forms and `Store.traces` raise an error where the traces used have several sampling rates and no `sampling_rate` is given. They took the lowest, so that a far station changed the rate of all. Write `sampling_rate=10.0` for that.

### Removed

- `seis.source.isola.WINDOW_SAMPLES`, the length of the default window.
- The `PoorFitWarning` of `seis.source.isola.moment_tensors` for a misfit of more than 1.5 times the noise with `covariance="noise"`, and `seis.source.isola.MAX_NOISE_MISFIT`: it came for the events with the best signal. The stated errors hold the noise only: repeat the inversion with other models and take the spread. That for a variance reduction below `min_variance_reduction` stays.
