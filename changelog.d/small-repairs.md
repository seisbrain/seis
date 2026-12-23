### Changed

- `pick.polarity` passes over S picks without a warning. It warns where no pick is a P pick.
- Rejected picks (`evaluation_status`) are left out of every program without a warning, as somebody rejected them on purpose.
- `wf.reject_windows` leaves loud windows out without a warning; it still names channels whose samples are all the same or not all finite.

### Fixed

- `locate.invert_velocity_model` gave events without a place (NaN) where the coordinates of a station were grossly wrong. That is an error now.
