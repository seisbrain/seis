### Changed

- `seis.source.satsi.stress_field` takes about a third of the time for more than 1000 cells: about 15 s instead of 45 s for 10,000 cells with 99,000 mechanisms and 1000 bootstrap samples (6 threads). Its results there move by less than 1e-8 in the tensors and 1e-5 degrees in the angles, by which the old ones missed the exact solution. Up to 1000 cells every result keeps its bits.
