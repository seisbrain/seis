### Changed

- `seis.source.hash.focal_mechanisms`: a `depth_uncertainty` or `takeoff_uncertainty` that is given counts for all events. It counted only for origins and arrivals without their own, without a word. Leave it out to use the catalog's own, and 1000 m or 10 degrees where it has none. To fill gaps with another value, write it into the origins' `depth_uncertainty`.
- `seis.source.hash.focal_mechanisms`: a pick counts as impulsive unless its `onset` says otherwise, with S/P ratios and without. Without them it counted as emergent, with half the weight. Results change only for events where some picks state an onset and others don't: write `emergent` where that is meant.
- `seis.source.hash.focal_mechanisms` warns only of depths that the catalog marks as fixed (`operator assigned`), no longer of those that many events share or that are at the top of the velocity model. For other fixed depths give `depth_uncertainty=5000.0`.
- `seis.catalog.event_planes` and `fault_planes` warn only of depths that the catalog marks as fixed (`operator assigned`), and name the events. A depth that many events share gives no warning any more: leave out such events where it was fixed.
