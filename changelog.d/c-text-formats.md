### Fixed

- GrowClust's fixed-column files read a number with an exponent and no decimal point as Fortran does: the field's implied decimals apply before the exponent, so `12D2` in an `f4.2` field is 12 (it read as 1200).
- GrowClust's fixed-column files count columns in characters, as HASH's and Hypoinverse's do, so a line with a character outside ASCII keeps its columns (each byte of the character took one).
- The text readers of `seis-growclust`, `seis-nonlinloc`, `seis-real` and `seis-core`'s grid headers also end a line at a lone CR, the classic Mac OS line end (`seis_core::text::lines`). Only the Rust crates and the private bindings were affected: seis's Python readers decode every line end to `\n` first.
- The Green's function bindings (`seis.greens` with a whole space, `hspec96` and `qseis`) refuse a strided or broadcast array of more than 2²⁵ values with a `ValueError` that names it. They copied it first, so a broadcast array of a few bytes could ask for terabytes and abort the process.
- TauP's sums of negative zeros are 0.0, as numpy's are (they were -0.0).

### Changed

- A tab in a fixed-column number is read in the same way by the HASH, GrowClust and Hypoinverse readers: blank at either end of the field, and an error inside the number. HASH's readers ignored a tab inside a number, and Hypoinverse's refused one after it. Hypoinverse's phase cards still refuse it, as a blank after a number is a zero there.
- NonLinLoc and REAL text columns are Arrow-backed, as elsewhere: `nll.io.read_obs`, `read_obs_inputs` and the `phases` of `read_hyp` return pandas `str` arrays, not lists (compare with `list(...)`, or with `==` value by value), and the programs' text arguments also take pyarrow arrays and pandas `str` Series. A missing value among them raises a `ValueError` that names the argument.
- `wf.correlation_differential_times` interpolates traces of different sampling rates in Rust (the Lanczos kernel `seis.greens` uses), not with ObsPy's `lanczos_interpolation`. The values agree within 1e-12 of the trace's size.
