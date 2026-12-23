### Changed

- Picks of weight 0, such as those a locator rejected, are not used by `seis.locate.catalog_differential_times`, `seis.waveform.correlation_differential_times` and `seis.locate.hypodd.ph2dt_differential_times`, whose `min_weight` is 1e-5 by default, not 0. Beside a good pick they made differential times, which HypoDD used at half weight and GrowClust in full: with 30 of 960 made-up picks 3 s late, GrowClust relocated 13 of 30 events, now 29. `min_weight=0` gives ph2dt's results with MINWGHT 0.

### Fixed

- `seis.source.isola.moment_tensors` skipped an event when one station had missing samples (NaN) in the window ("data must be finite"). They end a record, as a gap does: the station is left out and named in the `MissingWaveformWarning`.
- `seis.locate.hypoinverse.locate` with `fix_depth=True` held an event with a catalog depth at or above the top of the model, such as a blast at depth 0, at `trial_depth` (5 km). It is held at the top. A free depth starts at `trial_depth` as before.
