### Added

- `seis.catalog.fit_etas`: the ETAS model of background events and aftershocks, fitted to a catalog in a region. It gives the parameters with their uncertainties, and for each event the probability that it is a background event, its most probable parent and the number of its aftershocks. It warns of the parameters that a region much larger than the seismicity gives.
- `seis.catalog.simulate_etas`: random catalogs of the model, on their own or as the continuation of a catalog, for forecasts, which can start at the time of the main shock.
