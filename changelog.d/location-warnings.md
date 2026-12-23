### Changed

- `seis.locate.nonlinloc` refuses a `sigma_time` that `gau2` replaces, as it does in the EDT methods by default: it was ignored. Give `gau2=False` with it. `nll.io.read_control_inputs()` gives `sigma_time=None` where the file's `LOCGAU2` replaces it.
- The `LocationFailedWarning` of NonLinLoc's rejected events names the side of the search grid where each has its best point, and the setting to raise.
- NonLinLoc warns of locations whose RMS residual is over 3 times the pick and model errors (`PoorFitWarning`), as events outside the search grid can have, and of those with much of their probability at a side of the grid (`SearchEdgeWarning`).
- Hypoinverse's `locate()` tries two more starting depths for each event with a free depth, and a `LocalMinimumWarning` names the events that end over 1 km away with a clearly lower RMS. The locations are the same as before.
