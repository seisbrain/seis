### Added

- `seis.catalog`: statistics of catalogs. `completeness_magnitude` estimates the magnitude from which a catalog is complete, by maximum curvature, goodness of fit or the stability of b; `b_value` gives the b-value with its uncertainty and the a-value, by maximum likelihood for binned or continuous magnitudes; `b_positive` gives the b-value from the positive differences between successive events, without a completeness magnitude. Each takes any catalog seis reads, and has an `_arrays` form for numpy arrays.
- `seis.core.select.preferred_magnitudes`: one magnitude for each event, as HypoDD's input and `seis.catalog` take it.
