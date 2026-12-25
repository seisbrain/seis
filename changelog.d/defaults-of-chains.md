### Changed

- The defaults fit together, so that `trigger` or `filterpicker`, `ar_aic`, `refine`, `octo.associate` or `real.associate`, and a locator find the events of a small network without an option set but REAL's `search_radius` (`legacy` too, whose options are the same):
  - `octo.associate`: `min_picks` is 8, as for REAL (it was 10). Where events are dense this finds more false ones, which picks shifted at random show (see the guide).
  - `octo.associate` and `real.associate` search to a `depth_max` of 40 km, as NonLinLoc's grids go (they searched to 50 and 20). REAL takes twice as long for that.
  - `pick.ar_aic`: `frequency_max` is 15 Hz (it was 20) and `s_order` 6 (it was 8). It needs 35 samples a second in place of 45, and picks P better in records with little noise, but somewhat worse in noisy ones.
