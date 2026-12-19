### Changed

- `seis.greens.CoarseStoreWarning` fires when the nodes interpolated between are more than a tenth of the shortest S wavelength apart (it was a quarter, where interpolation loses up to 29 % of the amplitude), and `seis.greens.ShortSourceWarning` for triangles and boxcars shorter than 2/`max_frequency` (it was 1/`max_frequency`).
- Whole-space stores computed before this release hold the old sampling (see Fixed): compute them again.

### Fixed

- `seis.greens.wholespace` places S at its true time. It put each far-field pulse on the nearest sample, up to half a sample off, which @F@. The errors of finite sources now fall with the square of the sampling interval instead of in proportion to it.
- Velocity and acceleration seismograms of `seis.greens` keep their amplitude. They were central differences of the displacement, which lost 6.5 % (velocity) and 12.6 % (acceleration) at a tenth of the sampling rate, and 36 % and 59 % at the default `max_frequency` of `hspec96` and `qseis`. They now follow the derivatives of the source time function. The velocity of a step source is still a central difference.
