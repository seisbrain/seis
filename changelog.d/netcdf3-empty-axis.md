### Fixed

- Writing a patch with an axis of no samples to NetCDF 3 (what seis writes without h5netcdf) raises a `ValueError` that names the axis and asks for NetCDF 4. It wrote a file that could not be read back.
