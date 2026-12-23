### Changed

- HypoDD: SVD is the default solver for any number of events; before, more than 50 events were solved with LSQR. A cluster of more than 200 events is now an error: give `solver="lsqr"` and choose its damping, the last column of `iterations` ([how](../docs/user_guide/hypodd.qmd#large-clusters)). `relocate_arrays`, whose default was LSQR, takes SVD too.
- HypoDD: `min_obs=8` replaces `min_obs_cc` (0) and `min_obs_ct` (8): pairs with at least this many differential times, of either kind, link events into clusters. Groups that nothing links are no longer relocated as one cluster by default when there are only correlation times. Write `min_obs=4` for `min_obs_cc=4` or `min_obs_ct=4`, and the sum of the two where both kinds are given. `hdd.io.read_inputs` gives `min_obs` too.
