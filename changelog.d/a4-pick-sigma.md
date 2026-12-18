### Fixed

- NonLinLoc (`seis.locate.nonlinloc.locate`) and polarity analysis (`seis.pick.polarity`) convert a pick uncertainty with a confidence level to one standard deviation, as HASH does. A 95% half-width of 0.196 s now counts as 0.100 s. Uncertainties without a level, or at a one-sigma level as catalogs round it (68.27, 68.3), are unchanged.
- A confidence level so close to 0 or 100 that its normal quantile is 0 or infinite in double precision (within about 1e-14 % of either) makes the uncertainty invalid: NonLinLoc leaves the pick out with a `PickSkippedWarning`, polarity analysis leaves it unchanged, and HASH fails the event as for an infinite uncertainty. A level just below 100 raised `statistics.StatisticsError`.
