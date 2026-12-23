### Fixed

- A missing value in a table column of a nullable or Arrow type (`pd.NA`) means the same as NaN. A `preferred` column of integers or floats with missing values was refused with a `ValueError`.
