### Fixed

- HypoDD rejects impossible dates such as 31 February (the original rolls them over into the next month).
- `seis.locate.hypodd.relocate_arrays` reports a cluster as failed, with a message, when none of its events was relocated; an event that lost its data because the events it was linked to were removed gets the new status 10, "no linked events left", instead of "all data removed by the cutoffs".
