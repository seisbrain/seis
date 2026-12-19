### Fixed

- `waveform.cluster` lags have xcorr's sign: `lag` of `wf.cluster` and `wf.cluster_arrays` is the delay of the second trace behind the first, positive when it arrives later, as in `wf.correlation_differential_times` (it had the opposite sign).
- GrowClust mean residuals are observed minus predicted: `mean_res_p` and `mean_res_s` in the `summary` of `grow.relocate_arrays` are the mean observed less predicted `dt` (they had the opposite sign).
- `seis-hypoinverse`'s readers (`read_archive`, `read_crh`, `read_crt`, `read_stations` and `read_delays`) also end a line at a lone CR, the classic Mac OS line end, like every other seis reader (they read such a file as one line). Only the Rust crate and the private binding were affected: `seis.locate.hypoinverse.io` decodes every line end to `\n` first.
- The docs of `hypo.locate_arrays`'s `singular_values` and of `eigtol` say what they are: singular values of the weighted derivative matrix as Hypoinverse scales it, with an origin-time column that has no unit and spatial columns in s/km. No SI unit applies to them, so they keep Hypoinverse's values and meaning (a listed departure on the Conventions page). Nothing else changes.
- `nll.io.read_hyp` refuses a file whose `TRANSFORM` is `GLOBAL` with a `ValueError` naming the transform. Such a file's x and y are degrees, and they were read as km and scaled by 1000.

### Changed

- NonLinLoc velocity, slowness, depth and length grids read in SI: `sio.read_grid` gives `VELOCITY` grids in m/s, `SLOWNESS` in s/m, `VEL2` in m²/s², `SLOW2` in s²/m², and `DEPTH` and `LENGTH` in m (`attrs["units"]` says so). `sio.write_grid` takes them in SI and writes NonLinLoc's km units. A grid of one of these types whose `attrs["units"]` names another unit, such as one that an earlier version saved to NetCDF in km/s, is refused with a `ValueError`. These grids are read into memory in the file's float type, not memory-mapped. Travel-time, angle and every other grid type are mapped as before, and `sio.read_velocity_model` gives the same m/s as before.
- 3D velocity models (`core.velocity.check_velocity_grid`) also take `VELOCITY` grids for `vp` and `vs`, now that those are in m/s.
- NonLinLoc's search summary is in SI: in the `search_info` of `nll.locate_arrays` and the origin comments of `nll.locate`, `smallestNodeSide` is in m, and `oct_tree_integral` and `scatter_volume` are in m³ (they were in km and km³).
