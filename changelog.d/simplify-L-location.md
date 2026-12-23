### Changed

- `seis.locate.hypoinverse.locate`: a `trial_depth` that is given counts for every event, also with `fix_depth=True`. It was used only for events without a depth in the catalog, without a word, unless `use_catalog_trial=False` was given too. Without a `trial_depth` an event starts at its own depth, else at 5000 m, as before, so `DEFAULTS["trial_depth"]` is None. To start only the events without a depth somewhere else, locate them in a call of their own.
