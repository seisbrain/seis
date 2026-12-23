### Fixed

- `seis.Spool.chunk` along a dimension other than `time` keeps sections of other spacings apart (dasrust #75). Patches whose steps were up to 5 % apart joined on one even grid, without a warning: of 1,000 channels 1 m apart and 1,000 that follow 1.04 m apart, the one recorded at 1,000 m was labelled 1,019.99 m. They now stay two patches with their own labels, as do any whose labels one even spacing would move by more than a fifth of a step. Whole numbers join as before, with their own labels where no even spacing fits them.
