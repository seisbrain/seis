### Added

- The `SearchEdgeWarning` of `octo.associate` also counts the events at the edge of the area searched. An event beyond the `margin` came out there, 10 to 60 km off, mostly without a word.

### Changed

- The default `horizontal_spacing` of `real.associate` is a fifth of `search_radius` and now at most 4 km. With a radius of 40 km it was 8 km, and `max_rms` left out a third of the events between stations 50 km apart. Runs with a radius above 20 km take longer: 4 times at 40 km, 20 times at 100 km. `real.legacy.associate` keeps the fifth.
