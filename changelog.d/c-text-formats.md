### Fixed

- GrowClust's fixed-column files read a number with an exponent and no decimal point as Fortran does: the field's implied decimals apply before the exponent, so `12D2` in an `f4.2` field is 12 (it read as 1200).
- GrowClust's station lists and fixed-column files count columns in characters, as HASH's and Hypoinverse's do, so a line with a character outside ASCII keeps its columns (each byte of the character took one).
- The text readers of `seis-growclust`, `seis-hypodd`, `seis-nonlinloc`, `seis-real` and `seis-core`'s grid headers also end a line at a lone CR, the classic Mac OS line end (`seis_core::text::lines`). This reaches Python in the files that a NonLinLoc control file includes (`INCLUDE`), which Rust reads; elsewhere seis's Python readers decode every line end to `\n` first.
- The bindings of `seis.greens` (with `hspec96` and `qseis`), `seis.waveform`'s correlations, `seis.pick` and the instrument responses refuse a strided or broadcast array of more than 2²⁵ values with a `ValueError` that names it. They copied it first, so a broadcast array of a few bytes could ask for terabytes and abort the process. `seis.greens` also takes at most 2²⁵ points, source terms, source-receiver pairs and samples per trace in one call, whatever the arrays.
- `wf.correlation_differential_times` no longer fails for a trace whose last sample at the slower rate falls on the trace's end (31 samples at 100 Hz compared at 80 Hz).
- `nll.io.read_hyp` names the event and the phase of a ray quality outside 0 to 10, and GrowClust's readers name the columns of a bad number.
- TauP's sums of negative zeros are 0.0, as numpy's are (they were -0.0).

### Changed

- A tab in a fixed-column number is read in the same way by the HASH, GrowClust and Hypoinverse readers: blank at either end of the field, and an error inside the number. HASH's readers ignored a tab inside a number, and Hypoinverse's refused one after it. Hypoinverse's phase cards still refuse it, as a blank after a number is a zero there. Likewise other Unicode white space inside a number is an error (HASH ignored it).
- Numbers in GrowClust's files are read as gfortran reads them: an exponent may have a sign and no letter (`1.2-1`), and two signs (`++1`), which read as 1, are an error. A number too large for a float is an error, not an infinity.
- The Rust GrowClust driver writes each output to a temporary file and renames it over the old one, as seis's Python writers do (a symbolic link is replaced, not followed), and skips a byte order mark in its inputs.
- NonLinLoc and REAL text columns are Arrow-backed, as elsewhere: `nll.io.read_obs`, `read_obs_inputs` and the `phases` of `read_hyp` return pandas `str` arrays, not lists (compare with `list(...)`, or with `==` value by value), and the programs' text columns (stations, phases, instruments and so on) also take pyarrow arrays and pandas `str` Series. A missing value among them raises a `ValueError` that names the argument, and so does a column that is not a sequence of `str`: numbers are not turned into text, and an iterator must be made a list first.
- `wf.correlation_differential_times` interpolates traces of different sampling rates in Rust (the Lanczos kernel `seis.greens` uses), not with ObsPy's `lanczos_interpolation`. The values agree within 1e-12 of the trace's size.
