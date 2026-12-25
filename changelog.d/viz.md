### Added

- `seis.viz` (`from seis import viz`) draws what seis reads and computes, each function on one matplotlib axes that it returns: `map_events` and `section` for catalogs, tables of events and location samples (without their column `event_id`), `records` with picks and synthetic seismograms, `magnitude_frequency` with the line of `catalog.b_value`, `dispersion` for curves and images, `response` for instruments, `stereonet` for focal mechanisms with their first motions, planes and stresses, `source_depth` for the fit of a moment tensor at each trial depth, and `spectra` for spectra with their fits. It needs matplotlib: `pip install 'seis[viz]'`.
- The table of `source.fit_spectra()` has the `n` and `gamma` of the fitted shape.
