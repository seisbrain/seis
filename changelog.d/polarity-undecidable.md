### Fixed

- `seis.pick.polarity` measures picks whose polarity is `"undecidable"`, as network catalogs mark picks without a clear first motion. It kept that label as a polarity of the pick, so that only `overwrite=True` replaced it ([#140](https://github.com/seisbrain/seis/issues/140)).
- `seis.pick.polarity` of the pick table of event tables (`tables.picks`) replaces the probabilities of an earlier call in the picks' comments, as it does in a catalog. They stayed beside the new `p_up` and `p_down`.
