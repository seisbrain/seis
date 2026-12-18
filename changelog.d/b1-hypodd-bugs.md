### Fixed

- HypoDD rejects impossible dates such as 31 February (the original rolls them over into the next month).
- `seis.locate.hypodd.relocate_arrays` reports a cluster as failed, with a message, when none of its events was relocated; an event that lost its data because the events it was linked to were removed gets the new status 10, "no linked events left", instead of "all data removed by the cutoffs".
- HypoDD's 95% horizontal error ellipse now holds 95% for uncorrelated east and north errors (it held 85.4%): its semi-axes, and `horizontal_uncertainty`, grow by 2.4477/1.96 = 1.249, and are NaN unless both errors are known.
