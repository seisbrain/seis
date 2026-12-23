### Fixed

- Hypoinverse's `LocalMinimumWarning` checks each of its two other starting depths for itself. Where the one with the lowest RMS was too close or had lost readings, an event kilometres too deep was not named although the other start showed it. The locations are the same as before.
- Hypoinverse (`seis.locate.hypoinverse`) refuses velocities in km/s in every kind of `CrustModel`, gradients included, for P and for S, and in `locate_arrays` too. The check no longer copies the travel times of a table.
- NonLinLoc (`seis.locate.nonlinloc`) takes the picks it uses that have the same time by station and phase, so their order in the table no longer moves an event. Of repeated picks of a station and phase the first listed still counts. Results change only for events with picks at exactly the same time.
