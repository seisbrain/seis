### Added

- `seis.Patch` and `seis.Spool`: n-dimensional arrays of samples with labelled dimensions, for networks and distributed acoustic sensing (DAS), and collections of them. They have DASCore's names and semantics and run on the Rust crate dasrust, without DASCore or ObsPy. `seis.spool(...)` reads miniSEED, SAC and common DAS files, whose samples are read when first used, with one patch for each continuous recording of a miniSEED file, and takes ObsPy streams and DASCore patches and spools; `seis.get_coord(...)` makes coordinates. Patches convert to and from DASCore, xarray and ObsPy. `seis.read`, `seis.Trace` and `seis.Stream` do not change.

### Fixed

- Times given as big-endian `datetime64` arrays (dtype `>M8[ns]`) are read as the times they are. `seis.core.times` took the bytes in the machine's order, so every function that takes an array of times read wrong ones without an error.
