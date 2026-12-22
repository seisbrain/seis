### Fixed

- NonLinLoc travel-time grids (`nll.travel_time_grids`): a station exactly on the edge of a 3D model is always inside it, as in Grid2Time. For some grids the conversion from metres to kilometres put it a rounding error outside, and it was left out with a `GridFailedWarning`.
