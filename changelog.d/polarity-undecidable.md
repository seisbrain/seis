### Fixed

- `seis.pick.polarity` measures picks whose polarity is `"undecidable"`, as network catalogs mark picks without a clear first motion. It kept that label as a polarity of the pick, so that only `overwrite=True` replaced it ([#140](https://github.com/seisbrain/seis/issues/140)).
