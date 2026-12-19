### Added

- `seis.Patch` and `seis.Spool`: n-dimensional arrays of samples with labelled dimensions, for networks and distributed acoustic sensing (DAS), and collections of them. They have DASCore's names and semantics and run on the Rust crate dasrust, without DASCore or ObsPy. `seis.spool(...)` reads miniSEED, SAC and common DAS files, whose samples are read when first used, and takes ObsPy streams and DASCore patches and spools; `seis.get_coord(...)` makes coordinates. Patches convert to and from DASCore, xarray and ObsPy. `seis.read`, `seis.Trace` and `seis.Stream` do not change.
