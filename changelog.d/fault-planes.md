### Added

- `seis.catalog.fault_planes`: the faults that the events of a relocated catalog lie on, by the method of Sawaki and others (2025). It gives strike, dip, place and size of each, and which event is on which, and how sure each of these is.
- `seis.catalog.compare_planes`: the angle between planes found from hypocentres and the nearer nodal plane of the focal mechanism of the same event, and how close the planes are to failure in a stress from `seis.source.satsi`, that of `stress_tensor` or a row of `stress_field`.
