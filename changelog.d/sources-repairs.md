### Added

- `seis.source.isola.moment_tensors` says more of what makes a solution doubtful:
  - A `ShortWindowWarning` for a window that ends before the S waves at some stations.
  - A `PoorFitWarning` with `covariance="noise"` where the misfit is more than 1.5 times the noise (`MAX_NOISE_MISFIT`): the stated errors hold the noise only, and are then far too small.
  - The three stations that fit worst, in the comment and in the `PoorFitWarning`.
- `seis.taup.travel_times` counts the pairs of an event and a station without an arrival of any phase asked for in a `PhaseSkippedWarning`. The first arrivals of local events are `p` and `s`, not `P` and `S`.

### Changed

- Densities that are all below 50 kg/m³, those in g/cm³, are a `ValueError` in every program that takes them, `seis.source.fit_spectra` included ("density: must be in kg/m³ (2700, not 2.7), got at most 3.3"). They gave an Mw 2 too low without a warning. Densities that are missing or 0 in other rows of `fit_spectra_arrays` don't hide them. A TauP profile in km/s is refused as other models are.
- `seis.source.isola.moment_tensors`:
  - The default window, ISOLA's 1024 samples, is lengthened to the farthest station's distance over 2000 m/s, as far as all records go. At 100 Hz, 1024 samples end before the S waves. Give `window_length=1024 / rate` for the old one. The `"toeplitz"`, `"nonstationary"` and `"noise"` covariances keep 1024 samples.
  - The median of the record before the origin time is removed. An offset leaked into the band. Missing samples don't count in it. Of several records that hold the window, whatever their order, one without missing samples is used, then the one with the most samples before it.
  - The errors of the centroid's depth and time are at least the spacing of the grid over √12, and not given where one value was searched. They were as small as 5e-26 m.
  - Of stations with records of several sampling rates, those of the rate that most have are used, not those of the first station's; stations without a position, or with components at several, don't count. The `MissingWaveformWarning` of the stations left out gives the reason of each, and names the other sensors (location code or instrument letter) of a station that has several.
  - A station of weight 0, or without a component to use, in `station_settings` counts for nothing. It counted in the magnitude's `station_count`.
  - A `store=` whose source depths do not cover the trial depths plus the stations' elevations is said so, before the inversion.
- `seis.source.fit_spectra`: where the interval of t* reaches 0, Q has no upper bound: `quality_factor_upper` is `inf`, and `source_parameters` leaves the fit out of the average of Q, before it looks for outliers; the average is NaN where no fit of the event bounds it. The interval was ended at a t* of 0.001 s, as in SourceSpec, so a smaller t* had a negative `quality_factor_upper` (-8245 beside a Q of 14,245), and one of 0 an infinite negative one.

### Fixed

- `seis.source.spectra` left a channel out when the first of two overlapping records had missing samples in its windows and the other had none. It gave no combined spectrum of an instrument when one component also had a record at a higher rate, and that came first.
- `seis.source.fit_spectra` gave a negative `radius_upper`, and could give a negative `stress_drop_lower`, for a corner frequency below the band whose interval reaches 0. The radius has no upper bound then (`inf`).
- `seis.source.hash.focal_mechanisms` failed with a `KeyError` for a missing `sp_ratio` (`pandas.NA`) in a column of one of pandas's nullable types. It is skipped with a `RatioSkippedWarning`, as NaN is. Text, dates and time spans in the column are a `ValueError` that names it; text was skipped.
- A missing `use_z`, `use_n` or `use_e` in the `station_settings` of `seis.source.isola.moment_tensors` means the default, True, whatever the column's type. `pandas.NA` was an error that named neither the table nor the column, and `None` left the component out without a word.
- `seis.source.isola.moment_tensors` gave a `CoarseStoreWarning` for a `store=` that is fine enough for `freqmax`, as it judged the nodes at the store's highest frequency.
