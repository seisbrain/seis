### Added

- `seis.viz` (`from seis import viz`) draws what seis reads and computes, each function on one matplotlib axes that it returns: `map_events` and `section` for catalogs, tables of events and location samples (without their column `event_id`), `records` with picks and synthetic seismograms, `magnitude_frequency` with the line of `catalog.b_value`, `dispersion` for curves and images, and `response` for instruments. It needs matplotlib: `pip install 'seis[viz]'`.
