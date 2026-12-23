### Removed

- `seis.locate.hypodd` no longer takes `lsqr_errors`: LSQR's own standard errors, given as 95% errors, held the true location in 0 to 5% of the events of made-up clusters. The errors of a relocation with LSQR are missing; `solver="svd"` (up to 200 events) and GrowClust's bootstrap (`n_bootstrap`) give errors.
