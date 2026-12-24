### Changed

- A setting of a program given as a keyword, such as `grow.relocate(..., hshiftmax=5000.0)`, is an error that says that it goes in `settings`.
- `locate.catalog_differential_times` takes `min_obs`, as the other programs with differential times do. It was `min_observations`.
- Every program takes a layered velocity model whose tops are called `top`, as in the tables for Green's functions, or `depth`.
