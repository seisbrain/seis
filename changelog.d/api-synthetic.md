### Changed

- Synthetic waves have the simple form of the programs. `greens.hspec96.compute` and `greens.qseis.compute` take the same eight options (`source_depths`, `distances`, `receiver_depths`, `sampling_rate`, `duration`, `components`, `max_frequency`, `lead`), and the other parameters of each program go in `settings={...}` by its own names, in SI units; `SETTINGS` of each has their defaults ([hspec96](../docs/user_guide/hspec96.qmd#settings), [QSEIS](../docs/user_guide/qseis.qmd#settings)). So do the rare options of `greens.seismograms`, `greens.basis_seismograms` ([table](../docs/user_guide/greens.qmd#settings)) and `simulate.specfem2d.simulate` ([table](../docs/user_guide/specfem2d.qmd#settings)). **`duration` of a store of Green's functions now counts from the first P wave, not from the start of the traces:** take off the `lead` to get the same traces. All other numbers are the same. What to write:

  | Before | Now |
  |---|---|
  | `duration=60.0` of `greens.hspec96`, `qseis` and `wholespace` | `duration=60.0 - lead`; without `lead` that is 4 / `max_frequency`, by default 16 samples of the lowest rate (2 in `wholespace`) |
  | hspec96: `xleng`, `xfac`, `alp`, `causal_q`, `reference_frequency`, `top_boundary`, `bottom_boundary` | the same names in `settings` |
  | hspec96: `reduction_velocity` | `vred` in `settings` |
  | QSEIS: `slowness_window`, `wavenumber_sampling`, `aliasing_suppression`, `filter_surface_effects`, `flat_earth` | `slw`, `sample_rate`, `supp_factor`, `isurf`, `sw_flat_earth_transform` in `settings` |
  | QSEIS: `gradient_resolution=(a, b, c)` | `vp_res`, `vs_res`, `ro_res` in `settings` |
  | `greens.hspec96.compute(..., legacy_hspec96=True)`, `greens.qseis.compute(..., legacy_qseis=True)` | `greens.hspec96.legacy.compute(...)`, `greens.qseis.legacy.compute(...)` |
  | QSEIS: `sw_algorithm`, `wavelet_duration_samples` | `sw_algorithm`, `wavelet_duration` in `settings` of `greens.qseis.legacy.compute` |
  | `seismograms`: `interpolation`, `channel_prefix`; `basis_seismograms`: `interpolation` | the same names in `settings` |
  | `basis_seismograms`: `stf_sampling_rate` | `source_sampling_rate` |
  | `seismograms(..., max_frequency=f)` | leave it out: it only chose the warnings |
  | SPECFEM2D: `section(..., bottom=)`, `Section.bottom` | `max_depth` |
  | SPECFEM2D: `time`, `channel_prefix`, `max_memory` of `simulate` | the same names in `settings` |
  | `DEFAULTS` of `greens`, `greens.hspec96`, `greens.qseis`, `simulate.specfem2d` | the signatures, and `SETTINGS` |

- A store of `greens.compute_for_pairs` records the `max_frequency` it was asked for, up to which it is good, in place of the higher one its traces go on to.
- `greens.hspec96.compute` refuses `reference_frequency` with `causal_q=False`, and `greens.qseis.compute` `vp_res`, `vs_res` and `ro_res` without `sw_flat_earth_transform`: they had no effect. So does `simulate.specfem2d.simulate` `channel_prefix` with a cable or a grid.
- `greens.seismograms` no longer warns that a source time function is too short for the store. It is as good as with a step: up to the store's `max_frequency`.
- `greens.wholespace.compute` records a quarter of the sampling rate as the store's `max_frequency`, as the other engines do, not a tenth, so ISOLA takes the store up to there. The samples are the same, a few percent weak above a tenth of the rate and 19 % at a quarter.
- The default `duration` of `greens.hspec96.compute` with `vred` goes on as long after the P wave as without it.

### Removed

- `greens`: `seismograms_arrays`, `basis_seismograms_arrays`, `compute_arrays` and `check`, `layered_block`, `rate_groups`, `qseis.p_times`, and the constants of the store format. Gradients within the layers of a model for QSEIS, which only `compute_arrays` took, went with it: cut them into layers.
- `max_frequency` of `greens.wholespace.compute`: it only labelled the store, whose exact traces have no band.
