### Fixed

- `chunk` along another dimension than time kept only the first of patches that overlap: of the spectra of several events, which count from 0 in each patch, those of the first event were left, without a warning (#204). Patches that overlap there are now an error; `concatenate(spectrum=None)` puts them in one patch. Sections of a cable that overlap, which were joined, are to be cut with `select()` first.
