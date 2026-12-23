### Fixed

- `seis.Spool.chunk` along a dimension other than `time` moves no label by more than one step, as along `time`. Patches whose steps were up to 5 % apart joined on one even grid, without a warning: of 1,000 channels 1 m apart and 1,000 that follow 1.04 m apart, the one recorded at 1,000 m was labelled 1,019.99 m. They now stay two patches with their own labels, as do any whose channels one even spacing cannot label within a step (dasrust #75).
