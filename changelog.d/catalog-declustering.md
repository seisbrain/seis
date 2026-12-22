### Added

- `seis.catalog`: declustering. `decluster_windows` (Gardner and Knopoff's windows), `decluster_links` (Reasenberg's links) and `decluster_nearest_neighbors` (Zaliapin and Ben-Zion's nearest neighbours, which can find their threshold themselves, and warn where it may mean nothing) give a table with the cluster of each event and whether it is the main shock. Each takes any catalog seis reads.
