### Fixed

- `UnlinkedGroupsWarning` is no longer raised for HypoDD iterations without cutoffs that have negative type weights (`iterations`): the solver uses these with their size, so they link events as positive ones do. In iterations with a cutoff it removes such data, and the warning stands.
