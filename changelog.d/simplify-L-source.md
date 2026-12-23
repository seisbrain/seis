### Removed

- `seis.source.spectra` and `seis.source.wood_anderson` no longer look for clipped records: the option `clip_samples` of both and the class `ClippedWarning` are gone. Removing the response hides clipping, so the check found next to nothing in the usual order. Run `seis.source.clipped_traces` on the raw counts and leave out what it marks, before you remove the response.
