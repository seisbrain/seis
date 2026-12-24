### Fixed

- HypoDD: an event that badly linked times move thousands of kilometres is left out, with a comment that says so. Until now its whole cluster failed (#237).
- HypoDD: an event that fewer than 4 differential times hold at the end is not relocated, as place and time are four unknowns. It was reported as relocated, wherever it had gone (#237).
