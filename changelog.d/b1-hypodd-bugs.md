### Fixed

- HypoDD rejects impossible dates such as 31 February (the original rolls them over into the next month in hypoDD.reloc and keeps them in hypoDD.loc), and the readers of `seis.locate.hypodd.io` name the file, the line and the date.
- `seis.locate.hypodd.relocate_arrays` reports a cluster as failed, with a message, when none of its events was relocated; an event that lost its data because the events it was linked to were removed gets the new status 10, "no linked events left", instead of "all data removed by the cutoffs" (which stays the status of an event whose last data the cutoffs removed while it still had partners).
- HypoDD's 95% horizontal error ellipse now holds 95% for uncorrelated east and north errors (it held 85.4%): its semi-axes, and `horizontal_uncertainty`, grow by 2.4477/1.96 = 1.249, and are NaN unless both errors are known.
- The Conventions page and the uncertainty docs say that a horizontal ellipse's confidence level is its coverage in two dimensions (HypoDD's 95%, NonLinLoc's 68.27%), and the standard deviation conversion converts it as such; Hypoinverse's horizontal uncertainty, labelled 68.27% as one quantity, is listed as a known departure.
