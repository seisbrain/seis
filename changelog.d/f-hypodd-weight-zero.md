### Fixed

- `seis.locate.hypodd` with LSQR damps as hypoDD does in an iteration set that gives one data type the weight 0 and has no cutoff. The original counts those data in the number of data that scales the damping; seis did not, and damped too much (39 m RMS horizontally and 35 m in depth after one iteration on hypoDD's example 1 with its cross-correlation data at weight 0). The errors of the SVD solver count them in the degrees of freedom, as the original's do, and become smaller in such a set. Those data are also rows of `residuals` (weight 0) and counted in the results' numbers and RMS of differential times, as in hypoDD.res and hypoDD.reloc. The default iteration sets have no weight 0 and give the same results.
- An iteration of `seis.locate.hypodd` repeated without its air quakes removes the data whose weight is below 1e-5 for the rest of the run, also in a set without a cutoff, as the original does.

### Changed

- The documentation of `seis.locate.hypodd.ph2dt_differential_times` says what its default `min_weight` of 0 does with the picks a locator rejected (weight 0): beside a good pick they give differential times of weight 0.5, which relocation uses. `min_weight=1e-5` leaves them out, also before GrowClust, which does not read the weights.
