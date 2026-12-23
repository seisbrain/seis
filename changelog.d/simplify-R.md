### Changed

- HypoDD: SVD is the default solver for any number of events; before, more than 50 events were solved with LSQR. A cluster of more than 200 events is now an error: give `solver="lsqr"` and choose its damping, the last column of `iterations` ([how](../docs/user_guide/hypodd.qmd#large-clusters)). `relocate_arrays`, whose default was LSQR, takes SVD too.
