### Changed

- `seis.greens.CoarseStoreWarning` fires when the nodes interpolated between are more than a tenth of the shortest S wavelength apart (it was a quarter, where a pulse of that frequency midway between nodes loses up to 29 % of its amplitude), and `seis.greens.ShortSourceWarning` for triangles and boxcars shorter than 2/`max_frequency` (it was 1/`max_frequency`).
- Whole-space stores computed before this release hold the old sampling (see Fixed): compute them again. Their `manifest["engine_version"]` is empty, that of new ones `"2"`, and their ids differ.

### Fixed

- `seis.greens.wholespace` places S at its true time. It put each far-field pulse on the nearest sample, up to half a sample off. At 50 Hz and below 5 Hz, seismograms were up to 9.6 % of their peak off the exact solution for a 0.2 s triangle and 8.5 % for a 0.5 s boxcar; they are now within 1.8 % and 1.5 %. The errors of finite sources now fall with the square of the sampling interval instead of in proportion to it.
- Velocity and acceleration seismograms of `seis.greens` for finite sources lose less amplitude at high frequencies. They were central differences over two samples of the displacement, which lost 6.5 % (velocity) and 12.5 % (acceleration) at a tenth of the sampling rate, and 36 % and 60 % at the default `max_frequency` of `hspec96` and `qseis`. They now convolve with differences of the source time function over one sample, which lose 1.6 % and 3.2 %, and 10 % and 19 %. The velocity of a step source is still the central difference.
