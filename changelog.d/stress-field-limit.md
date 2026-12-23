### Fixed

- `seis.source.satsi.stress_field` gave an uncertainty of about 70° for SHmax in ordinary volumes with two conjugate sets of faults, where 4° is right. It took their mechanisms for those of one fault, which it draws all together. The mean of the unit moment tensors has to be 0.87 long for that now, not 0.75. The mechanisms of one fault are still told with errors of 10°, but no longer with 15°: the uncertainty of such a cell is then too small.
