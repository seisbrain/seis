### Added

- `seis.source.satsi.stress_field` finds the stress tensors of many groups of focal mechanisms in one inversion: the cells of a grid in space, depth and time, or groups of your own. The stresses of neighbours are drawn together, by default as strongly as predicts best the slips of mechanisms left out, and the uncertainties include how far a stress may lie from its neighbours'. Periods between `time_breaks` are not drawn together, so that a change with time keeps its size; `damp_time=True` does, for a stress known to be steady.
