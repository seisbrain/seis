### Fixed

- `seis.source.satsi.stress_field` gave an uncertainty of about 70° for SHmax in ordinary volumes with two conjugate sets of faults, where 4° is right. It took their mechanisms for those of one fault, which it draws all together. The mean of the unit moment tensors has to be 0.87 long for that now, not 0.75. One fault is still told with errors of 5°, and with 10° only if it is a plain single fault. Otherwise the uncertainty of such a cell is now too small.
