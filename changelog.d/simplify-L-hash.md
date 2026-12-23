### Changed

- `seis.source.hash.focal_mechanisms`: a `depth_uncertainty` or `takeoff_uncertainty` that is given counts for all events. It counted only for origins and arrivals without their own, without a word. Leave it out to use the catalog's own, and 1000 m or 10 degrees where it has none. To fill gaps with another value, write it into the origins' `depth_uncertainty`.
