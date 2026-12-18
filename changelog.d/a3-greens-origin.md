### Fixed

- Green's-function sources from an event without a preferred origin use its last origin, as the rest of seis does, not its first (`seis.greens.seismograms` and `seis.greens.basis_seismograms` with ObsPy events). An origin without a time is refused with a `ValueError` naming the event (it raised `TypeError`, or wrote "None" as the origin time).
- A centroid origin (`origin_type="centroid"`, as `seis.source.isola` writes it) is the middle of a triangle or boxcar source time function: `seis.greens.seismograms` starts the function half its duration before the centroid time, not at it. ISOLA's results modelled with their centroid were late by half the source duration.
