### Fixed

- NonLinLoc (`seis.locate.nonlinloc.locate`) and polarity analysis (`seis.pick.polarity`, method `"pugh"` with the picks' own uncertainties) convert a pick uncertainty with a confidence level to one standard deviation, as HASH does. A 95% half-width of 0.196 s now counts as 0.100 s. Uncertainties without a level, or at a one-sigma level as catalogs round it (68.27, 68.3), are unchanged.
- HASH converts an uncertainty at any confidence level strictly between 0 and 100, those just inside the edges included, so a standard deviation falls as its level rises. Before, HASH raised `statistics.StatisticsError` at a level just below 100, and gave infinities of either sign with a `RuntimeWarning` at a level within about 1e-14 % of 0. An uncertainty of 0 (not given) stays 0 at any level.
