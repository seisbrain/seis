### Added

- `seis.source.hash.focal_mechanisms` gives a `PoorFitWarning` for mechanisms from depths that no location found: of the depth type `operator assigned`, exactly the depth of many other events, or at the top of the velocity model or above it, as depths in km are that were read as metres. Such depths gave wrong mechanisms of grades A and B without a word. A depth uncertainty of 5000 m or more lets the grade show it, and gives no warning.
- `seis.source.hash.focal_mechanisms` gives a `PoorFitWarning` for events whose S/P ratios misfit their mechanism by far more than `sp_noise`, as P/S ratios or logarithms do. They can give a wrong mechanism grade A. Not with `legacy_hash_v12`, whose misfits are those of a wrong mechanism.

### Changed

- With S/P ratios, `seis.source.hash.focal_mechanisms` uses the polarities of picks without an `onset`. It left them out as emergent, without a word, so a catalog that states no onset got a mechanism of grade D for every event. Polarities of `emergent` picks are left out as before, and without ratios nothing changes.
