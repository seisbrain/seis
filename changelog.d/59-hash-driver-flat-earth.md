### Added

- HASH's notes (About HASH, and deviation 22 in `crates/seis-hash/PORTING.md`) record that `seis.source.hash` computes station distances and azimuths on the WGS84 ellipsoid, while HASH's sample drivers 2 to 4 compute them on a flat earth (111.2 km per degree). This explains part of the differences from the drivers' mechanisms. `legacy_hash_v12` does not change the distances or azimuths. A test pins the geodesic and the size of the difference.
