### Fixed

- A missing value in a table column of a nullable or Arrow type (`pd.NA`) means the same as NaN. A `preferred` column of integers or floats with missing values was refused with a `ValueError`; so were station delays (`delays` of `seis.locate.hypoinverse.locate` and `seis.locate.nonlinloc.locate`) with a missing `p_delay` or `s_delay`, also one given as None. In columns of Python objects, `pd.NA` was refused too in the events table of `seis.locate.growclust.relocate_tables` and in the station tables of `associate_tables` of `seis.associate.octo` and `seis.associate.real`.
