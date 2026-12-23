### Fixed

- HypoDD (`seis.locate.hypodd`): a differential time that is NaN or infinite fails both its events, whatever the order of the rows. Where one event had two such times, the event at the other end of the second row was still relocated, so reordering the rows changed which events were relocated and moved the others. Results change only for tables with two or more such times that share an event.
- `UnlinkedGroupsWarning` is no longer raised for HypoDD iterations with negative type weights (`iterations`), which the solver uses with their size and which link events as positive ones do.
