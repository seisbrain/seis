### Changed

- Errors about a parameter have one form: its name, the rule it broke and the value given, as `max_distance: must be finite and positive, got 0` (before, `max_distance must be positive and finite, not 0` in some functions).
- Warnings say "left out" for the events, picks and differential times that a program did not use (before, "skipped" or "dropped" in HypoDD, HASH and NonLinLoc).
