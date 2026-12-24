### Changed

- `seis.locate.nonlinloc.locate` and `travel_time_grids` space their travel times by the network's width without `grid_spacing`: a fiftieth of it, at least 20 m and at most 500 m, as before from 25 km up. With 500 m, events a few hundred metres under a network 2 km wide came to lie above the ground. Legacy mode, `grid_mode="3D"` and stations at one place keep 500 m.
