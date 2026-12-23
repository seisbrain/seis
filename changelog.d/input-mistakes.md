### Changed

- Picks of weight 0, such as those a locator rejected, are not used by `seis.locate.catalog_differential_times`, `seis.waveform.correlation_differential_times` and `seis.locate.hypodd.ph2dt_differential_times`, whose `min_weight` is 1e-5 by default, not 0. Beside a good pick they made differential times, which HypoDD used at half weight and GrowClust in full: with 30 of 960 made-up picks 3 s late, GrowClust relocated 13 of 30 events, now 29. `min_weight=0` gives ph2dt's results with MINWGHT 0.
