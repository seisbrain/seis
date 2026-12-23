### Changed

- `seis.source.hash.focal_mechanisms`: a `depth_uncertainty` or `takeoff_uncertainty` that is given counts for all events. It counted only for origins and arrivals without their own, without a word. Leave it out to use the catalog's own, and 1000 m or 10 degrees where it has none. To fill gaps with another value, write it into the origins' `depth_uncertainty`.
- `seis.source.hash.focal_mechanisms`: a pick counts as impulsive unless its `onset` says otherwise, with S/P ratios and without. Without them it counted as emergent, with half the weight. Results change only for events where some picks state an onset and others don't: write `emergent` where that is meant.
