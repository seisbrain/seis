### Changed

- `seis.locate.hypodd.relocate`, `relocate_tables` and `relocate_arrays` raise `ValueError` for a station that the differential times use and that has no elevation. They put it at sea level silently. Give the elevation, 0 for sea level; files in HypoDD's formats that leave it out still mean 0.
