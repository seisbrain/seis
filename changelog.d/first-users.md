### Changed

- `horizontal_uncertainty` is filled by every program that states errors of an epicentre: for the ellipses of NonLinLoc, HypoDD and `invert_velocity_model` it is the longer half-axis. Until now their column was empty, or held the values of an earlier origin.
- HypoDD: the warning about events that were not relocated begins with how far the rest of the cluster moved, and says what to do about it.
- `pick.ar_aic()` and the triggers: the error about a window with too few samples gives the shortest one in seconds, and the one about `freqmax` the Nyquist frequency.
- `locate.invert_velocity_model`: the S delays no longer have to average 0. With the velocities held, one that differed much from the others came out wrong, with a small uncertainty. Without P or S picks the uncertainty of that phase in the `attrs` is NaN. Two layers that end with the same velocity have exactly the same: by a difference in the last digit Hypoinverse refused about one in eight such models.
- `seis.examples.make_swarm()`: the waves start at the true arrivals. Until now their middle was there, so good picks came 0.15 s before the truth.
- Guides: which results are catalogs and which tables, what `pick_uncertainty` means in each program, where `legacy` is, picking at 40 samples a second and two earthquakes in one window, what Parquet does not hold, and small earthquakes close to the stations.
