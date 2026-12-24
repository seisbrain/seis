### Changed

- `pick.polarity` expects the onset at the pick: the default of `pick_offset` is 0, not 1. Refined picks of waves above 10 Hz no longer get the polarity of the second swing.
- `pick.polarity` takes a pick uncertainty below one sample as one sample. Fewer picks in noise get a polarity at low sampling rates.
- `pick.trigger` and `pick.characteristic` take out the median of each record first. An offset, as in raw counts, no longer hides arrivals from the STA/LTA methods.
- `pick.characteristic` is NaN while the averages warm up, not 0.
- `pick.model_pick`, `model_detection` and `model_characteristic` warn where NaN samples leave the model without a window, and for how many seconds.
- `pick.polarity` takes, of two records that overlap, one that holds all it needs around the pick: it looked for the noise alone, and could take one that begins too late.
- The docs say that FilterPicker's `uncertainty` is no standard deviation, which onsets `pick.refine` suits, that a positive polarity is up, and which letters the horizontals have in `phases`.
