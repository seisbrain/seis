### Changed

- `seis test` checks the Green's functions too: the whole space against a closed form, QSEIS and hspec96 against each other.

### Fixed

- The `DepthClampedWarning` of `seis.taup`'s catalog functions points at the call, not at the one before it, and a profile whose `discontinuity` column is all missing gives no pandas warning.
