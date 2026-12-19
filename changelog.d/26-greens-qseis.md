### Added

- `seis.greens.qseis`: Green's-function stores of a layered, attenuating half-space by Wang's reflectivity method, a Rust rewrite of QSEIS 2006a with the original as a test oracle. `compute` returns a `greens.Store` whose traces start one `lead` before their first P arrival (`p_times`); `compute_arrays` returns the arrays. The guide is under Synthetics, beside hspec96; the About note lists the deviations from QSEIS.
- `seis.warnings.WavenumberCapWarning`: `seis.greens.hspec96.compute` and `compute_arrays` name the depth pairs whose static displacement hspec96's low-frequency wavenumber cap leaves inaccurate. These are forces on or within a few hundred metres of a free surface, recorded at the surface, and receivers level with the source. Such statics can be off by tens of percent or more. `compute_arrays` returns the flags as `cap_limited`, and the hspec96 About note gives the measured errors under "Known limits".

### Changed

- `seis.greens.hspec96` (unless `legacy_hspec96`) pads its FFT as `seis.greens.qseis` does: to at least 128 periods of `max_frequency` (up to 65,536 samples), and to each trace's settling time. A short trace now costs as much as a padded one, and a request that was within the work or memory limit can now exceed it (lower `max_frequency` then). The block records `max_frequency` as given; before, it was snapped to the FFT grid (0.9375 Hz for 1.0 at 60 samples of 0.1 s).

### Fixed

- `seis.greens.hspec96` short traces wrapped in what came after them. A 10 s trace in a crust was 3 % of its peak off a 256 s one at 10 and 20 km, and 174 % at 50 km; it is now within 0.32 %.
- `seis.greens.hspec96` cut a long trace's wavenumber sum short for a source and receiver several kilometres apart in depth, as its cap did not depend on their separation. At 3 km, 450 s traces of forces 8 km apart in depth with `alp = ln 2` were 11 % off the same traces at the default `alp`; they are now within 0.11 %.
- `seis.greens.hspec96` lost accuracy with the source and receiver at one depth. It now fits its wavenumber trends in forms that hold there. In a whole space, every basis trace 100 m from the source is within 0.2 % of its scale of the closed form, across the arrivals and in its static; with hspec96's forms the arrivals were up to 4.3 % off and the static of TSS 3.3 times its scale.
- `seis.greens.hspec96` took the first P arrival of a source and receiver on one interface along the interface's lower side only, also where the upper side is faster. 40 km apart on the bottom of a 7.5 km/s lid over 5 km/s, it is 5.33 s, not 8 s. The default start of such a trace, and the check that a trace does not start after its first arrival, follow it.
