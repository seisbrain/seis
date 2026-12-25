### Changed

- A setting at its default is never an error. `settings=dict(hash.SETTINGS)`, changed where you like, is taken by every function of the package: a setting that the run doesn't use, or that belongs to another function, is refused only if you changed it.
- The docstring of every function with `settings` has a line for each: name, default, unit and what it does. The guides link to it, and no longer have tables of their own. Some descriptions were wrong or incomplete in the tables: `vred` of hspec96, `tint` and `SAnum` of REAL, `time_before` of Octo, `threshold` of `catalog.decluster`.
