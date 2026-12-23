### Changed

- `seis.source.satsi.stress_field` averages the bootstrap samples of its cells in parallel. The results keep their bits. With 10,000 cells the gain in time is within the noise.
