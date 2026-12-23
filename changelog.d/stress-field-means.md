### Changed

- `seis.source.satsi.stress_field` averages the bootstrap samples of its cells in parallel. That saves a tenth of the time or less: 0.2 to 4 s of about 50 s for 10,000 cells with 99,000 mechanisms. The results keep their bits.
