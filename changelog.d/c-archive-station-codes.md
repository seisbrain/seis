### Fixed

- `hypo.io.write_archive` refuses a station code that is empty, blank in its first four characters, or starts with `$`, with a `ValueError`. An empty code wrote a line that ends the event, so the file could not be read back, and the line of a code with a `$` was skipped without a word when the file was read, with its picks.
