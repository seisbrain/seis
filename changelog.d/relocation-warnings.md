### Added

- `grow.relocate` and `grow.relocate_tables` count the events they do not relocate in a `LocationFailedWarning`, with the reasons. The result table has them in the column `reason`, and the events of the catalog in a comment.
- `sw.DifferentialTimeSignWarning`, by GrowClust and HypoDD: the cross-correlation times run against those that the starting locations predict, as with a reversed sign.
- `sw.UnlinkedGroupsWarning`, by HypoDD: groups of events that no differential time links were relocated as one cluster, as with cross-correlation times only and the default `min_obs_cc` of 0.
