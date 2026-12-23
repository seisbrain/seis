### Changed

- The compiled extension is a sixth smaller: release builds leave out the names of its functions. A panic still gives its file and line. `CARGO_PROFILE_RELEASE_STRIP=none` keeps the names, for a backtrace or a profiler.
- Several refusals of a bad argument read alike in every program, such as `sampling_rate must be positive and finite, got -1.0`. The kind of error is as before, except that `seis.greens.qseis` refuses a 3D velocity model with `ValueError`, as the other programs do.

### Fixed

- `seis.taup`'s warning about events without a usable origin points at the line that called it.
