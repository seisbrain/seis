### Changed

- `pick.polarity` expects the onset at the pick: the default of `pick_offset` is 0, not 1. Refined picks of waves above 10 Hz no longer get the polarity of the second swing.
- `pick.polarity` takes a pick uncertainty below one sample as one sample. Fewer picks in noise get a polarity at low sampling rates.
