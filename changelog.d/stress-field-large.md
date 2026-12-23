### Changed

- `seis.source.satsi.stress_field` takes about a third of the time for more than 1000 cells: about 15 s instead of 45 s for 10,000 cells with 99,000 mechanisms and 1000 bootstrap samples (6 threads). With the damping chosen by default, its results there move by less than 1e-7 in the tensors and 1e-4 degrees in the directions of the axes, SHmax, the misfit angles and the uncertainties; only the azimuth of a nearly vertical axis can move by more (4e-3 degrees in one case). Up to 1000 cells every result keeps its bits.
