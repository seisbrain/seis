### Fixed

- Hypoinverse (`seis.locate.hypoinverse`) refuses velocities in km/s in every kind of `CrustModel`, gradients included, for P and for S, and in `locate_arrays` too. The check no longer copies the travel times of a table.
- NonLinLoc (`seis.locate.nonlinloc`) takes the picks it uses that have the same time by station and phase, so their order in the table no longer moves an event. Of repeated picks of a station and phase the first listed still counts. Results change only for events with picks at exactly the same time.
