### Changed

- Functions that give back several things at once name them: `found = catalog.fault_planes(events)`, then `found.planes` and `found.members`. So do `catalog.fit_etas`, `catalog.simulate_etas`, `surface.invert_dispersion`, `satsi.stress_tensor`, `satsi.stress_field`, `locate.invert_velocity_model` and `waveform.local_slopes`. The order is the same, and `planes, members = ...` works as before.
