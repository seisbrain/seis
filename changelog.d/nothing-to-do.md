### Changed

- A program that is given no events, no picks or no waveforms gives its empty result, with the same columns and a warning. So one quiet hour does not stop a loop over many. Before, some raised an error, some warned, and some said nothing. What gives numbers or a model (`catalog.b_value`, `catalog.fit_etas`, `locate.invert_velocity_model`, `satsi`) stops with an error.
- `hypodd.relocate` with an empty table of differential times gives the catalog as it was, with a `LocationFailedWarning`; `waveform.correlation_differential_times` gives an empty table where no two events have enough pairs of picks. Both were errors.
- `isola.moment_tensors` stops with the error where the band, the window or the seismograms of the store suit none of the events. Before, it warned and gave the catalog back without a mechanism.
