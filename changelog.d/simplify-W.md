### Changed

- `seis.source.isola.moment_tensors`:
  - `window_length` must be given. The default was ISOLA's 1024 samples, lengthened to the farthest station's distance over 2000 m/s, but only as far as the shortest record went, so one short record gave all stations a short window. Write `window_length=60.0` for stations out to 120 km: the error says which length holds the S waves of your event. Stations with shorter records are left out.
  - `covariance="noise"` needs a `noise_duration`. It took one to four windows of noise, as much as the station with the least had. Write four times the `window_length` (`noise_duration=240.0` for a window of 60 s) where the records begin that early before the origin time, else less, and the errors come out smaller. Stations without that much noise are left out.
  - Records of several sampling rates in one event are an error. Those of the rate that most stations have were used, so one station could exchange the others. Write `sampling_rate=100.0` to use the records at 100 Hz, or resample them to one rate (`patch.resample()`).
  - Of several sensors at a station, the first by location and channel code is used, `HH` before `HN`, whatever the order of the files. The first in the input was used, so the result changed with it, and the others were named in a `MissingWaveformWarning`. To use another sensor, give only its records.
- `seis.surface.measure_dispersion` leaves no period out for a record too short to tell the noise: `snr` is NaN there, `min_snr` isn't applied, and `uncertainty` leaves the noise out. To ask for a long period took the short ones away. Write `curves.dropna(subset="snr")` for what it gave.
- `seis.greens.seismograms`, its `_arrays` and `basis_` forms and `Store.traces` raise an error where the traces used have several sampling rates and no `sampling_rate` is given. They took the lowest, so that a far station changed the rate of all. Write `sampling_rate=10.0` for that.
- `seis.greens.hspec96` and `seis.greens.qseis` start and end their traces by one rule, so stores of one request to both can be joined. By default they start, as with QSEIS before, four periods of the lowest `max_frequency` before the first P arrival (with hspec96 it was a twentieth of the longest trace, too little for low frequencies). Both end their traces 1.25 times the time of the slowest wave after the first P arrival; with QSEIS it was after the origin time, and low frequencies were cut off while the S waves passed. A `lead` of less than one period is an error, and so is a `duration` that isn't longer than the lead, as no wave is in it: with a low `max_frequency`, write a longer `duration` or the `lead` you had, if it is long enough.
- `seis.greens.compute_for_pairs`, and `seis.source.isola.moment_tensors` without a `store`:
  - The store holds frequencies to four times `max_frequency` (`freqmax`), or to two periods before the first arrival if that is more, and at most a quarter of the sampling rate. It went to a quarter of the sampling rate unless hspec96 refused that. For higher frequencies, give a higher `max_frequency`.
  - hspec96 is asked once, on the distances that the depth of the sources asks for, and what it refuses is an error. It was asked again for distances further apart, with a `CoarseStoreWarning`, and for a lower band. Its work limit is 1e10 evaluations instead of 4e9.
  - The distances are at most a tenth of the shortest S wavelength at `max_frequency` apart, not an eighth: that is the spacing above which `seismograms` warns.
  - The `duration` of `compute_for_pairs` counts from the first P arrival. It counted from the start of the traces, which depended on the band.

### Added

- `max_frequency` of `seis.greens.seismograms`, its `_arrays` and `basis_` forms: the highest frequency that you use the seismograms to. The `CoarseStoreWarning` and the `ShortSourceWarning` are then about the band below it: give it with a store of `seis.greens.compute_for_pairs`, which chooses its grid for that band.

### Removed

- `seis.source.isola.WINDOW_SAMPLES`, the length of the default window.
- The `PoorFitWarning` of `seis.source.isola.moment_tensors` for a misfit of more than 1.5 times the noise with `covariance="noise"`, and `seis.source.isola.MAX_NOISE_MISFIT`: it came for the events with the best signal. The stated errors hold the noise only: repeat the inversion with other models and take the spread. That for a variance reduction below `min_variance_reduction` stays.
- `seis.greens.hspec96.LEAD_FRACTION`: `LEAD_PERIODS` and `MIN_LEAD_PERIODS` have taken its place.
