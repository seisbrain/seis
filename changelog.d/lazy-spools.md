### Added

- The processing steps of a `seis.Spool` wait: each checks its arguments and returns at once, and the samples of a patch are read and computed when they are used, so a spool can hold more files than the memory does. `spool.backend` says so (`"lazy"`), and `spool.set_backend("numpy")` computes each step at its call, as a `seis.Patch` does unless it comes from a spool or is set to `"lazy"`.
