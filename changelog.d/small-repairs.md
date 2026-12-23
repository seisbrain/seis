### Changed

- `pick.polarity` passes over S picks without a warning. It warns where no pick is a P pick.

### Fixed

- `locate.invert_velocity_model` gave events without a place (NaN) where the coordinates of a station were grossly wrong. That is an error now.
