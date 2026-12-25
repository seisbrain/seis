### Added

- `seis.source.hash.focal_mechanisms` with a `velocity_model` fills in the `azimuth` and the `takeoff_angle` of the arrivals that lack them: those of the rays that HASH used, of its first trial. Rays that a catalog has stay as they are.
- `spectral_level` (m·s) in the table of `seis.source.fit_spectra`: the level at low frequencies of the fitted displacement spectrum, to draw the fit on the spectrum.
- `magnitude_bin` in the result of `seis.catalog.b_value`: the bin it used.
