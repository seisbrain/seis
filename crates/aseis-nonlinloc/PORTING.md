# Porting notes: NonLinLoc

Port of the core of NonLinLoc 7.1.07 (A. Lomax and contributors, GPL-3; vendored in `vendor/nonlinloc`): Vel2Grid for 1D layered models, Grid2Time, NLLoc with the oct-tree and grid searches, and the NonLinLoc file formats. All numbers are computed in `f64`. The Python layer is `aseis.nonlinloc` (bindings in `crates/aseis-py/src/nonlinloc.rs`).

## Scope

Ported:

- `TRANS`: `NONE`, `SIMPLE`, `SDC`, `AZIMUTHAL_EQUIDIST` (`src/projection.rs`), also parsed from the `TRANSFORM` lines of grid headers and hyp files.
- Vel2Grid: `LAYER` models with gradients; `VGTYPE P/S`; `VGGRID` with `VELOCITY`, `VELOCITY_METERS`, `SLOWNESS`, `VEL2`, `SLOW2`, `SLOW2_METERS` and `SLOW_LEN` (`src/velocity.rs`).
- Grid2Time: `GTMODE GRID3D/GRID2D ANGLES_YES/ANGLES_NO` with two solvers (below), an independent fast-marching solver (the default) and Podvin-Lecomte finite differences (Grid2Time's method), and take-off angles (`CalcAnglesGradient`). Stations, and the phases of one call, run in parallel under a working-memory budget (`src/fmm/`, `src/plfd/`, `src/grid2time.rs`, `src/angles.rs`).
- NLLoc (`src/locate/`):
  - `NLLOC_OBS` observations, `LOCPHASEID`, `LOCQUAL2ERR`, `LOCGAU`, `LOCGAU2`, `LOCANGLES`, `LOCDELAY` and `LOCEXCLUDE`.
  - `LOCMETH`: `EDT`, `EDT_OT_WT`, `EDT_OT_WT_ML` and `GAU_ANALYTIC`, with the arrival-count limits, station-distance limits and the three duplicate-arrival modes.
  - `LOCSEARCH`: `OCT` and `GRID`.
  - 2D/3D travel-time and angle interpolation from borrowed `f32` or `f64` grids.
  - Outputs: maximum-likelihood hypocentre and origin time; expectation, covariance, 68% ellipsoid and ellipse, the QuakeML confidence ellipsoid; the scatter sample and (opt-in) the pdf (oct-tree leaves or the grid-search likelihood grid); RMS, gaps, station counts and distances; the Vp/Vs estimate; per-arrival predicted times, residuals, weights, distances, azimuths and take-off angles. Events run in parallel.
- Formats: grid `.hdr`/`.buf` (all grid types, `FLOAT` and `DOUBLE`, angle grids), `.scat`, `NLLOC_OBS`, control files (parse and write back), and the `NLL_FORMAT_VER_2` hyp format (write; parse single and multi-event files) (`src/io.rs`, `src/obs.rs`, `src/control.rs`, `src/hyp.rs`).

Not ported:

- Programs: GMT plotting (Grid2GMT), Vel2Grid3D, PhsAssoc, Loc2ssst/SSST and double difference (NLDiffLoc, Loc2ddct), format converters, Time2EQ, Time2Angles, LocSum, GridCascadingDecimate and the other grid utilities.
- Control statements: `LOCSEARCH MET`; `LOCMETH` methods other than the four above (`L1_NORM`, `OT_STACK`, `GAU_TEST`, ...); `LOCSEARCH OCT` with `useStationsDensity` ≠ 0 (rejected); the `LOCMETH` `VpVsRatio` S-from-P grids and `mean_cell_velocity` options; `LOCSTAWT`, `LOCELEVCORR`, `LOCTOPO_SURFACE`, `LOCALIAS`, `LOCINCLUDE`, `LOCMAG`, `LOCCMP`, `LOCPHSTAT`, `LOCTIME`, `LOCFILES` options and `MaxNum3DGridMemory`. Unknown statements are kept as text by the control-file parser.
- Search and grid options: priors, `LOCGRID MISFIT`, the `SAVE` switches (statistics are always computed).
- Projections: `LAMBERT`, `TRANS_MERC`, `GLOBAL` (`MapProjection::parse` returns an error).
- Other inputs and outputs: velocity formats other than `LAYER`, multi-source and plane-wave Grid2Time sources, observation formats other than `NLLOC_OBS`, magnitudes (written as `Mamp -9.90 0 Mdur -9.90 0`).

## Travel-time solvers

`TimeGridOptions::solver` (Python `solver=`) selects `"fmm"`, an independent fast-marching solver (the default), or `"plfd"`, Podvin-Lecomte finite differences, the method of the original's Grid2Time; both take the same inputs and give the same outputs, and both are validated against the C Grid2Time and analytic solutions. The default stays fast marching because it is the more accurate solver on most models of `tests/accuracy.rs` (23 of 43 rows, against 15 for Podvin-Lecomte), although Podvin-Lecomte is 6-8 times as fast in 3D and never less accurate than Grid2Time (see the accuracy table and the Podvin-Lecomte section below).

### Fast marching (`src/fmm/`)

Built from the published literature:

- fast marching ordering: Sethian (1996), PNAS 93, 1591-1595; Sethian (1999), *Level Set Methods and Fast Marching Methods*;
- multiplicative factorization of the point-source singularity: Fomel, Luo & Zhao (2009), J. Comput. Phys. 228, 6440-6455; Treister & Haber (2016), J. Comput. Phys. 324, 210-225 (doi:10.1016/j.jcp.2016.08.012). Updates are factored where every upwind node's `tau` is within a factor 2.5 of the cell slowness (a front centred on the source) and unfactored second-order Godunov updates elsewhere (fronts refracted through much faster or slower cells, e.g. head waves);
- second-order upwind differences where two upwind nodes are known: Sethian (1999); Rickett & Fomel (1999), SEP-100. A second-order stencil is used only where its far cell has the slowness of the cell the update goes through (within 5%, `INTERFACE_JUMP`): across an interface the time has a kink, the one-sided second-order difference overstates the gradient, and the node comes out early. Without this rule (`INTERFACE_JUMP = f64::INFINITY`) the first nodes above a fast layer were up to 0.12 s early on whole grids (`layered_whole_grid_cases`: contrast 1:5 2D, source 6 km, −0.1222 s; low-velocity layer 3D, −0.0522 s; the accuracy table below gives both with the rule). Smooth gradients keep second order only while the slowness changes by less than 5% per cell: in steep gradients (v = 1 + 0.3z at 1 km spacing, v = 1.5 + z at 0.5 km) the stencils fall back to first order and fast marching is less accurate than Grid2Time (the `steep gradient` rows below);
- exact source-cell initialization and one level of local refinement around the source (×4, radius 4 cells, 2 halo cells): Rawlinson & Sambridge (2004), Geophys. J. Int. 156, 631-647. The refined times stay correctable by edge paths from outside the refined grid, so a path around a slow body that leaves the box is found (`fmm::tests::paths_leaving_the_refined_box`);
- cell slowness as in NonLinLoc's `SLOW_LEN` grids, with through-cell updates and an edge-path bound (a node is never later than its neighbour plus the fastest cell along the edge), which carries head waves along interfaces.

Storage and ordering: each node holds one float32, its factor `tau = T / d` with the accepted flag in the sign bit, and `T = tau d` is formed in double precision where needed; the output times are formed in place. Storing `tau` rather than float32 times keeps a constant factor exactly constant: with times stored and `tau` formed as `T / d`, the times' rounding, differenced and multiplied by `d`, put errors of 3e-5 relative into homogeneous grids (`fmm::tests::homogeneous_random_sources`, the saved proptest case). Nodes are accepted from a 4-ary heap of `(time, node)` keys with decrease-key (a 4-byte heap index per node); ties break by node index, so the acceptance order is deterministic. The heap holds the front, typically under 0.05 entries per node (0.048 at 101×101×41, 0.020 at 241×241×81, 0.013 at 401×401×121), and at most one entry per node (its capacity never grows beyond that), so the working memory is 8 bytes per node plus at most 8. A lazy heap (lowered nodes pushed again) gave the same times and speed in 4 fewer bytes per node, but its duplicates are unbounded on strongly heterogeneous models (2.5 million entries on a 151³ grid of random fast cells), which the memory budget could not bound. A -0 slowness gives +0 factors and times, since the sign bit is the accepted flag and heap keys order by bits (`fmm::tests::negative_zero_slowness`); slowness large enough to take times or factors past the float32 range is rejected. Times are single precision, as in NonLinLoc's time grids; angles are computed from them and packed (0.1°) as the original does.

2D grids (`GRID2D`) are solved on the station's plane alone (`fmm::fast_marching_2d`, `src/fmm/plane.rs`): the 3D scheme with a zero term across the plane, through the plane's two cells around each edge, and along the edge. Grid2Time solves a slab of two planes; with this scheme the second plane, accepted before the first where a front refracts, would feed back into the station's plane. Against exact layered first arrivals (`layered_time` in `tests/accuracy.rs`: the direct ray by bisection on the ray parameter and every head wave along a faster interface; the solver converges toward it at first order), the plane and a two-plane slab differ only near a low-velocity layer, by up to 0.006 s either way. The plane takes 0.0079 s on 401×121 nodes; the slab took 0.0283 s, timed on an earlier version of the solver.

Accuracy against exact solutions (0.5 km grids unless the case says `h 1`), for all three solvers on the same models (`tests/accuracy.rs`, which runs the C Grid2Time from `ASEIS_BIN_DIR`; signed error = computed − exact, s, min / max; the smallest largest |error| of each row, within 1e-4 s, in bold):

| Case | C Grid2Time (min / max) | fast marching | Podvin-Lecomte |
| --- | --- | --- | --- |
| contrast 1:5 | **0 / +0.0468** | -0.0481 / +0.0109 | **0 / +0.0468** |
| two-layer 3D, source 0.25 km above | 0 / +0.0428 | **-0.0190 / +0.0167** | -0.0031 / +0.0224 |
| gradient 3D | -0.0002 / +0.0591 | **-0.0151 / +0.0171** | -0.0072 / +0.0428 |
| gradient 3D surface corner | -0.0083 / +0.0582 | **-0.0141 / +0.0266** | -0.0100 / +0.0490 |
| two-layer 3D, source 1.00 km above | -0.0043 / +0.0349 | -0.0227 / +0.0262 | **-0.0063 / +0.0227** |
| gradient 2D | -0.0032 / +0.0408 | **-0.0222 / +0.0327** | -0.0098 / +0.0351 |
| low-velocity layer | -0.0092 / +0.0191 | -0.0202 / +0.0196 | **-0.0092 / +0.0169** |
| two-layer 3D, source 2.00 km above | -0.0079 / +0.0300 | -0.0186 / +0.0269 | **-0.0080 / +0.0242** |
| contrast 1:5, source 0.25 km above | -0.0124 / +0.0789 | **-0.0207 / +0.0250** | -0.0177 / +0.0423 |
| steep gradient 1 + 0.3z 3D, h 1 | -0.1099 / +0.2749 | -0.3037 / +0.2103 | **-0.1245 / +0.1205** |
| steep gradient 1 + 0.3z 2D, h 1 | -0.1127 / +0.3029 | -0.2936 / +0.4210 | **-0.1230 / +0.2959** |
| two-layer 3D, source 2.25 km above | -0.0085 / +0.0279 | -0.0187 / +0.0253 | **-0.0090 / +0.0234** |
| contrast 1:5, source 0.25 km below | 0 / +0.0175 | **0 / 0** | 0 / +0.0094 |
| source in fast layer, near corner | 0 / +0.0221 | **0 / 0** | 0 / +0.0197 |
| steep gradient 1.5 + z 3D | -0.0289 / +0.0475 | -0.0942 / +0.0692 | **-0.0358 / +0.0365** |
| steep gradient 1.5 + z 2D | -0.0313 / +0.2136 | -0.0907 / +0.2306 | **-0.0374 / +0.2129** |
| two-layer 3D, source 2.75 km above | -0.0040 / +0.0258 | **-0.0188 / +0.0224** | -0.0043 / +0.0234 |
| source in slow layer, near corner | -0.0088 / +0.0333 | -0.0197 / +0.0054 | **-0.0093 / +0.0164** |
| homogeneous 3D interior | **0 / 0** | **0 / 0** | **0 / 0** |
| two-layer 3D, source 3.75 km above | -0.0014 / +0.0234 | **-0.0173 / +0.0024** | -0.0014 / +0.0234 |
| homogeneous 3D node | **0 / 0** | **0 / 0** | **0 / 0** |
| homogeneous 3D corner | **0 / 0** | **0 / 0** | **0 / 0** |
| two-layer 3D, source 4.75 km above | -0.0001 / +0.0206 | -0.0138 / +0.0026 | **-0.0045 / +0.0101** |
| homogeneous 3D near edge | **0 / 0** | **0 / 0** | **0 / 0** |
| homogeneous 2D | **0 / 0** | **0 / 0** | **0 / 0** |
| two-layer 3D, source 5.75 km above | 0 / +0.0160 | -0.0114 / +0.0033 | **-0.0006 / +0.0083** |
| low-velocity layer 2D, source 1 km | -0.0046 / +0.0319 | **-0.0157 / 0** | -0.0055 / +0.0303 |
| two-layer 3D, source 8.00 km above | 0 / +0.0076 | -0.0101 / +0.0013 | **0 / +0.0055** |
| two-layer 3D, interface on box face 0+ | -0.0047 / +0.0277 | **-0.0186 / +0.0057** | -0.0058 / +0.0233 |
| two-layer 3D, interface on box face 0- | -0.0054 / +0.0267 | **-0.0186 / +0.0057** | -0.0058 / +0.0233 |
| low-velocity layer 2D, source 4 km | -0.0029 / +0.0329 | **-0.0201 / +0.0067** | -0.0043 / +0.0329 |
| two-layer 3D, interface on box face 1+ | -0.0056 / +0.0282 | **-0.0199 / +0.0057** | -0.0065 / +0.0238 |
| two-layer 3D, interface on box face 1- | -0.0060 / +0.0272 | **-0.0199 / +0.0057** | -0.0065 / +0.0238 |
| two-layer 3D, interface on box face 2+ | -0.0058 / +0.0274 | **-0.0199 / +0.0056** | -0.0065 / +0.0227 |
| contrast 1:5 2D, source 2.25 km | **0 / +0.0224** | -0.0393 / +0.0130 | **0 / +0.0224** |
| two-layer 3D, interface on box face 2- | -0.0062 / +0.0253 | **-0.0199 / +0.0056** | -0.0065 / +0.0227 |
| two-layer 2D | -0.0046 / +0.0203 | **-0.0152 / +0.0050** | -0.0046 / +0.0203 |
| contrast 1:5 2D, source 6 km | 0 / +0.0166 | **-0.0001 / +0.0130** | 0 / +0.0156 |
| low-velocity layer 3D | 0 / +0.0282 | **-0.0151 / 0** | 0 / +0.0282 |
| contrast 1:5 3D, source 6 km | 0 / +0.0124 | -0.0002 / +0.0130 | **0 / +0.0112** |
| crust 2D, source 2 km | -0.0085 / +0.0322 | **-0.0108 / +0.0099** | -0.0088 / +0.0320 |
| crust 2D, source 10 km | -0.0044 / +0.0228 | **-0.0090 / +0.0046** | -0.0068 / +0.0183 |
| crust 3D, source 2 km | -0.0041 / +0.0264 | **-0.0104 / +0.0081** | -0.0043 / +0.0264 |

The `two-layer`, `contrast` (with a source distance), `source in ... layer` and `low-velocity layer` 3D rows compare only nodes in the source's layer; the `2D`, `3D, source ...` and `crust` rows are whole grids. `tests/accuracy.rs` records every value (2% + 1e-4 s margin, both ways) and asserts that Podvin-Lecomte is never worse than Grid2Time, and fast marching never worse except on the rows listed there: the high-contrast and whole-grid 2D (source 2.25 km) 1:5 rows, where the head wave overtakes the direct wave (the early front-crossing bias below), the whole-grid 3D 1:5 row, late by +0.0130 s against +0.0124 s, the low-velocity layer, the two-layer source 8 km above, and the steep gradients. All three converge at first order where wavefronts cross (direct and head wave), Podvin-Lecomte only from 0.5 km spacing down (at 1 km its exactly timed source box covers much of the grid): on the two-layer head-wave case fast marching is early by 0.036, 0.017 and 0.008 s at 1, 0.5 and 0.25 km spacing, Grid2Time late by 0.034, 0.023 and 0.011 s, and Podvin-Lecomte late by 0.017, 0.023 and 0.008 s (`head_wave_convergence`). Second-order updates halve the error (two layers 0.017 vs 0.039 s first order; low-velocity layer 0.020 vs 0.046 s; `second_order_matters`). Take-off angles against analytic rays (degrees, median / p99 / max): homogeneous 0.04 / 0.27 / 0.71 for both; constant gradient 1.69 / 3.85 / 7.27 for Grid2Time, 1.26 / 2.98 / 3.55 for Podvin-Lecomte and 0.07 / 2.35 / 2.56 for fast marching (`take_off_angles`).

Cost of one solve (CPU time, one thread, minimum of 3; C Grid2Time run back to back on the same machine at a load of 2-3):

| Grid | Grid2Time | Fast marching | Ratio |
| --- | --- | --- | --- |
| 3D 101×101×41 | 0.029 s | 0.15-0.16 s | 5.2-5.5 |
| 3D 241×241×81 | 0.33 s | 1.64-1.72 s | 5.0-5.2 |
| 3D 401×401×121 | 1.40 s | 8.3 s | 5.9 |
| 2D 401×121 | 0.0037 s | 0.0079 s | 2.1 |
| 2D 1001×301 | 0.022 s | 0.051 s | 2.3 |

`cargo bench -p aseis-nonlinloc` re-times the port's rows (thread CPU time, the bare solve); the C times, the counter figures and the sixteen-station runs are one-off measurements not scripted in the repository. Fast marching executes about 3 times Grid2Time's instructions per node (heap order, factored second-order solves of several cells per update) and has about 16 times its L1 misses (heap-ordered acceptance scatters over the front, and the ±x neighbours are a y-z plane apart), so a block (two-level) ordering that only improves locality cannot bring it within 2 times. Sixteen stations: see the Podvin-Lecomte section (fast marching 31.5 s on one thread, 6.0 s on 16). Working memory is at most 20 bytes per node per station (typically 12) plus 3.6 MB for the refined grid (`grid2time::station_bytes`); `TimeGridOptions::max_memory` bounds the stations solved at once (finished grids are not counted), and `grid2time_each` hands each grid to a sink (e.g. a file writer) as it finishes.

### Podvin-Lecomte finite differences (`src/plfd/`)

Attribution: the method of P. Podvin's Time_3d (`Time_3d_NLL.c`, "Copyright (C) 1993 Pascal Podvin", incorporated in NonLinLoc by A. Lomax): P. Podvin & I. Lecomte (1991), Finite difference computation of traveltimes in very contrasted velocity models: a massively parallel approach and its associated tools, Geophys. J. Int. 105, 271-284. Time_3d's header says: "Please contact P. Podvin if you intend to use this code for use other than with the NonLinLoc software package". The port implements the method for this NonLinLoc port, written from the paper and from reading Time_3d, not translated; the notice is repeated in the crate's attribution header (`src/lib.rs`).

Method (as Time_3d): cell slowness as in `SLOW_LEN` grids; each node's time is the smallest of the transmitted (1D, 2D, 3D), diffracted and head waves through the cells around it from its timed neighbours, each exact for a locally plane front in a homogeneous cell; a box around the source grows one side (a plane of nodes) at a time, first with the stencils that use the plane behind (explicit step), then with those along the side, scanned in the four in-plane directions that the times call for (implicit step); head waves along a side send the computation back through the earlier planes (reverse propagation) until no time changes. Exact times fill the largest homogeneous box around the source (`HOMOGENEITY` 1e-3, Time_3d's `hs_eps_init`); if it reaches less than `INIT_MIN` = 7 cells from the source on a side inside the grid, the cube reaching 7 cells from the source node on every side (15 nodes per axis, clipped to the grid) is solved on a grid twice as fine first. 2D grids are solved as a slab of two planes, as Grid2Time does.

Design: each side is gathered into contiguous double-precision buffers (its two node planes and the two cell planes around them, `plfd::face::Face`), computed there by direction-specialized (const-generic) scans, and stored back; times are single precision between sides, as in Grid2Time's float grids. Reverse propagation uses an explicit stack instead of recursion, so its depth is not bounded by the call stack. There are no fixed arrays; inputs are validated as for fast marching (shape, source inside the grid, finite non-negative slowness, no subnormals, no times beyond the float32 range; `src/eikonal.rs`) with typed errors, the slowness once per model for all stations of a `grid2time` call, so a bad model is one error of the call. Stations run in parallel; one solve is sequential, so the times do not depend on the thread count.

Differences from Time_3d, each shown by a test:

1. **Straight-ray times near the source** (`EXACT_RADIUS` = 3). Original: `init_point`/`init_nearest`, which time only the source cell's 8 nodes (with that cell's slowness) when the homogeneous box is a single cell. The finite differences continued from that cell are late by about 0.02 s at its neighbours in a 1% per cell gradient, an error carried to the whole grid. The port first times the nodes within 3 cells of the source along straight rays through the cells (`ray_time`; on a cell face the smaller slowness of the cells there). These are upper bounds: the box still grows from the inner box, so its sides and their reverse passes lower them where a refracted path is faster (a source in slow cells just above a fast layer; seeding them as already timed left nodes at the straight-ray time, 1.005 s where a path along the layer takes 0.11 s). Tests: `tests/accuracy.rs` `gradient 3D` (0.0428 s against 0.0591 s for Grid2Time; radius 0, 1, 2, 4 gave 0.0667, 0.0506, 0.0456, 0.0407 s), the layered rows unchanged; `plfd::tests::straight_ray_seeds_are_relaxed`, `plfd::tests::edge_path_bound` (no time exceeds a neighbour's plus the fastest cell along their edge; 9% excess before).
2. **Faces of the homogeneous box grow independently, up to `BOX_RADIUS` = 21 cells once one meets a heterogeneity.** Original: `init_point` grows all faces together, and a face that meets a heterogeneity limits the extent the others test, so they stop soon after; low faces are tested before they move and high faces after. The port tests the cells beyond each face alike and lets the other faces grow; unbounded, a box spanning a wide 2D grid along a layer sent each later side's head waves back through all of it (1775 reverse passes, 5 times the work on 1001×301), so growth is capped. Tests: `tests/accuracy.rs` `two-layer 3D, source 0.25 km above` (0.0224 s; lockstep growth gave 0.0459 s, Grid2Time 0.0428 s); the 2D kernel times below.
3. **A side counts as changed only if a time decreased by more than 8 float32 roundings** (`CHANGE`); every decrease is still stored. Original: `x_side` and the scans count every lowered time, so passes whose only changes are rounding continue the reverse propagation. Tests: `tests/plfd.rs::scheme_matches_original` (59 of 60 models within 4.5e-7 of Time_3d's own scheme), `plfd::tests::times_scale_with_slowness`.
4. **Stencil validity checks accept ties within 8 float32 roundings** (`face::TIE`). Original: `t_2d`, `diff_2d`, `t_3d` compare time differences exactly, so where a stencil is valid in exact arithmetic (equal paths in blocky models) the choice depends on rounding; scaling all slowness by a constant changed times by up to 1.5%. Tests: `plfd::tests::times_scale_with_slowness` (2000 random models from a node scaled by a constant: median relative change 1.3e-7, one model 1.3e-4), `tests/plfd.rs::scheme_matches_original` (1 of 60 models, a layered one, differs from Time_3d by 2.9e-5 because of it; with `TIE` zero all 60 agree within 2.5e-7).

Found in Time_3d by reading (none affects the port):

- `init_nearest` (source on a cell edge parallel to x) passes `distz` (0 there) where `distx` is meant: `init_cell(distz,0.,1.,x,y,z-1)`, so those nodes are timed from a wrong source position.
- `init_nearest` (source on a face normal to z) tests `if (y)` where `if (z)` is meant before `init_cell(..., z - 1)`: with `z = 0` and `y > 0` it writes `t[x][y][-1]`, the last node of the previous row, and with `y = 0` it skips the cell. The port does not have `init_nearest` (difference 1).
- The `z_side` scans do not count the updates on the side's border lines in `updated`; counting them in a patched copy changed no time on the models of `scheme_matches_original` and `reverse_propagation_matches_original`.
- `scan_x_fb` adds 1 for a sum of three alerts where the other scans add the alerts; only zero or non-zero matters.
- Head-wave flags: the bulk loops leave a node flagged when both the 1D and the 2D transmissions lowered it, the border loops clear it; the port keeps both rules (its scheme matches Time_3d's, above).

Comparison with Time_3d's own scheme (`tests/plfd.rs`, Time_3d compiled with float grids as Grid2Time is, from a node without the source initialization, models of float32 values): 59 of 60 random models (2 to 31 nodes per axis; homogeneous, layered, gradient, cell-by-cell, low-velocity layer) agree within 4.5e-7 relative (`scheme_matches_original`; the other is difference 4), as do models whose times come back through planes the box has passed (fast layers, a channel, a shell and a lattice at 1:5, and smooth models that need nested reversals; `reverse_propagation_matches_original`, which fails by 3-28% without reverse passes and by 1.6e-3 and 2.1e-3 without nested reversals). Against Time_3d built with double grids, models whose times tie in exact arithmetic differ instead (a cell-by-cell model by 6.2e-4), as either build's rounding decides the tie. Some models differ without a cause found: two smooth models of the 3000 searched for nested reversals (9.8e-4 and 1.1e-5) and a fast lid crossed by a fast dike (4.7e-6 at 4 nodes), ours earlier, the same with `TIE` zero, against either build and with Time_3d's z-side border updates counted. They are not in the tests.

Properties (`plfd::tests`): homogeneous models are exact for any source (`homogeneous_is_exact`, `homogeneous_random_sources`; the exact box covers these grids, so they test the initialization), and from a node the finite differences alone are exact along the axes and diagonals, never early and at most 7.2% late next to the source (`homogeneous_finite_differences`); times lie between the straight-ray bounds of the slowest and fastest cells (`times_within_bounds`). No time exceeds a neighbour's plus the fastest cell along their edge on fixed random cases (`edge_path_bound`); this is not a property of the scheme, which Time_3d also breaks, by up to 49%, on about 1% of random models (on the same models as this port), where a time is lowered after the plane next to it was computed. Like Time_3d, the scheme is not monotone in the slowness: raising the slowness of some cells can lower a time, as the stencils take the smaller slowness along a face or edge and are valid only within angular windows (`tests/plfd.rs::local_slowness_increase_can_lower_times`: every second cell 1.8% slower lowers a time by 0.3%, in Time_3d by the same amount). Reciprocity (source and receiver swapped) holds to a median of 0.44%, p99 2.3% and at most 3.4% on 499 random pairs (`reciprocity`).

Cost (one thread, CPU time of the solve alone, minimum of 3-15 runs; Time_3d from Grid2Time's `time_3d_ms` built `-O3` in float, as Grid2Time is, run in alternation on the same machine at a load of 3-8 from other jobs; `cargo bench -p aseis-nonlinloc` prints the port's side; layered model, source near the top centre):

| Grid | Podvin-Lecomte | Time_3d (C) | fast marching | PLFD / C |
| --- | --- | --- | --- | --- |
| 101×101×41 | 0.0218 s | 0.0260-0.0271 s | 0.164 s | 0.81-0.84 |
| 241×241×81 | 0.274 s | 0.319-0.334 s | 1.82 s | 0.82-0.86 |
| 401×401×121 | 1.13 s | 1.36-1.40 s | 8.79 s | 0.81-0.83 |
| 2D 401×121 | 0.00339 s | 0.00348-0.00354 s | 0.0087 s | 0.96-0.97 |
| 2D 1001×301 | 0.0207 s | 0.0205-0.0210 s | 0.050-0.075 s | 0.98-1.01 |

Instructions per node (callgrind, whole program: the port builds the model grid, the C harness reads it from a file; per node of the sheet in 2D): 970, 1049 and 1033 for Podvin-Lecomte at 101, 241 and 401 against 1061, 1166 and 1142 for Time_3d (4506 and 3581 for fast marching at 101 and 241); 2D 401×121 1260 against 1286, 1001×301 1215 against 1252. The tie tolerance (difference 4) cost 54 M instructions at 101 (13%) until the stencils used plain comparisons instead of `f64::min`/`max`, which also order NaN. Peak memory (max RSS) of a solve: 58 MB at 241 and 232 MB at 401 against 40 and 158 MB for Time_3d; the difference is the input model in double precision (8 bytes per node; Time_3d reads float), the port's working memory beyond the model and the float32 times being 2.3 MB at 241 and 5.7 MB at 401 (`plfd::work_bytes`: the planes of one side and the refined source grid).

Sixteen 241×241×81 stations with angles (`grid2time_each`, each grid dropped as it finishes; one session at a load of 1-4): Podvin-Lecomte 7.9 s on one thread, 1.20 s on 8 and 1.08 s on 16 (identical times), fast marching 31.5 s, 5.4 s and 6.0 s; peak memory 77-78 MB on one thread, 335 and 420 MB on 8, 630 MB on 16 (the grids of the stations in progress). Grid2Time in one process takes 8.9 s CPU (14.0 s wall, with writing its 32 grid files); 16 Grid2Time processes in parallel took 1.41-1.69 s wall in an earlier session (8.1-9.5 s in this one, on a disk with 3 GB free, where their 600 MB of grid files dominated).

## Deliberate differences

Each item gives the original location, the reason, and the test that shows it. `legacy_nonlinloc=True` (Rust `LocateConfig::legacy_nonlinloc`) reproduces the items marked *legacy*.

### Eikonal solver

1. **Two solvers, fast marching by default.**
    - Original: `Time_3d_NLL.c`, `Time_3d_NLL_multiSource.c` (Podvin & Lecomte, 1991).
    - Reason: the default solver is an independent fast-marching implementation (see Travel-time solvers); its times differ from the original's by the two methods' discretization errors. The Podvin-Lecomte solver differs from Time_3d as listed in its section.
    - Tests: `fmm::tests::homogeneous_is_exact_for_node_face_edge_and_interior_sources`, `fmm::tests::homogeneous_random_sources` (proptest); `tests/accuracy.rs` (both solvers against analytic solutions); `tests/grids.rs` (both solvers against the Grid2Time binary) and `tests/nlloc.rs::locations_with_own_grids` (NLLoc locations on the port's grids of each solver against the original's).
2. **Null angles are NaN.**
    - Original: `AnglesNULL` (azimuth 400°, dip 200°, quality 0) at grid-edge nodes, which reach hyp files and NLLoc's take-off angles.
    - Reason: "no value" is NaN in the API: unpacked angle grids, interpolated take-off angles and located arrivals report NaN (quality 0) where the original reports the null angles. Packed grids and files keep the original words; packing NaN gives the null word.
    - Tests: `angles::tests::split_round_trip`; `tests/nonlinloc/test_grid.py::test_null_angles_are_nan`, `tests/nonlinloc/test_nonlinloc_reference.py::test_grid_files_round_trip`.
3. **Per-station errors.**
   - Original: Grid2Time main loop (a failing source is reported and skipped).
   - Reason: a station outside the model grid, or with non-finite coordinates, fails alone with a typed error; the other stations' grids are returned.
   - Test: `grid2time::tests::errors`.
4. **2D default mode.**
   - Original: `GTMODE` has no default.
   - Reason: `TimeGridOptions::default()` uses `GRID2D`, since Vel2Grid models here are 1D.
   - Test: `grid2time::tests::two_d_grids`.

### Grid files and interpolation (`GridLib.c`)

5. **Interpolation bounds.**
   - Original: `ReadAbsInterpGrid3d` / `ReadAbsInterpGrid2d`.
   - Reason: a point within one cell beyond the last node makes the original extrapolate with corners outside the grid, or read past the buffer. The port returns "no value" (NaN) there and for NaN coordinates. Offsets within 1e-9 cells outside the first or last node plane are roundoff and are clamped onto it. Inside the grid the result is identical.
   - Tests: `interp::tests::trilinear_is_exact_for_linear_fields`, `interp::tests::roundoff_on_the_boundary_planes_is_clamped`, `angles::tests::interpolation_rules`.
6. **Two-sheet GRID2D buffers.**
   - Original: `WriteGrid3dBuf` for GRID2D.
   - Reason: Grid2Time writes two x sheets while the header says `numx 1`. The readers (Rust and `aseis.nonlinloc.read_grid`) accept trailing data and use the declared size; the writers write the declared size.
   - Tests: `tests/grids.rs::grid2d_matches_original`, `tests/nonlinloc/test_nonlinloc_reference.py::test_grid_files_round_trip`.
7. **Byte order.** The original reads and writes host floats (`ReadGrid3dBuf`); the port always uses little-endian, the order of every supported wheel platform. Test: `io::tests::float_and_double_round_trip`.
8. **Header validation.**
   - Original: `ReadGrid3dHdr` (unknown grid types and non-numeric source lines are not checked).
   - Reason: unknown grid types and non-finite source coordinates are parse errors, so a header that parses can be written back. `TRANSFORM  NONE` reads as no projection. A spacing below 5e-7, which the original's `%lf` writes as 0 (an invalid header), is written in exponent form (found by the `grid_header` fuzz target).
   - Tests: `io::tests::header_errors`, `io::tests::tiny_spacing_round_trips`, `tests/nonlinloc/test_files.py::test_fuzz_grid_header`.
9. **Control-file numbers must be finite.** The original's `sscanf` also reads `nan` and `inf`. Tests: `control::tests::errors_and_defaults`, `tests/nonlinloc/test_files.py::test_fuzz_control`.

### Take-off angles (`GridLib.c`: `CalcAnglesGradient`, `InterpCubeAngles`, `SetTakeOffAngles`)

10. **Oct-tree cells without travel times.**
    - Original: `LocOctree` / `NLLocLib.c` evaluates every cell, also where `getTravelTimes` rejects arrivals (no time in a grid), and can rank such a cell first.
    - Reason: a cell where an arrival has no travel time is not a candidate, as in the grid search: it gets zero probability, so the location has times for every arrival (no NaN predicted times with weight 1). An event with no complete cell is `not_located`, `no_travel_times`.
    - Test: `locate::tests::octree_skips_cells_without_times` (a NaN hole around the true hypocentre, EDT).
11. **Flat or non-finite gradients.** A flat neighbourhood gives a NaN quality, which the original converts to an int (undefined behaviour). The port gives quality 0, or the null angles when the direction is undefined. Test: `angles::tests::quality_rules`.
12. **2D toward/away flag interpolation.**
    - Original: `InterpCubeAngles` and `ReadTakeOffAnglesFile` on 2D angle grids.
    - Reason: the original decodes the "reversed" flag (65535) as an azimuth of 6553.5°, interpolates it with the 1° "toward" flags, and calls the result reversed above 360.0001°, so a small weight on reversed corners reads as reversed. The port interpolates a ±1 flag and uses its sign. Rays differ only in cells where the flag changes.
    - Tests: `angles::tests::interpolation_rules`; `tests/nlloc.rs::octree_edt_ot_wt_2d_matches_original` (RAz within 1°).

### Location (`NLLoc1.c`, `NLLocLib.c`, `octtree.c`)

13. **Random streams.**
    - Original: the global `rand` across all events (`GenEventScatterOcttree`, `GenEventScatterGrid`).
    - Reason: each event draws from `aseis_core::rng::Rng::for_stream(seed, stream)`; Python sets `stream` to a BLAKE2b hash of the event's resource id. Results do not depend on thread count, event order or the rest of the batch. Scatter samples, and sample statistics, differ from the original in their random realization only.
    - Tests: `locate::tests::deterministic_across_thread_counts_and_batches`; `tests/nonlinloc/test_nonlinloc_bindings.py::test_thread_count_does_not_change_results`, `tests/nonlinloc/test_nonlinloc_api.py::test_same_event_alone_or_in_a_catalog_gives_the_same_scatter`.
14. **Stable sorts.** `SortArrivalsTime`, `SortArrivalsIgnore`, `SortArrivalsDist` use `qsort`, which orders ties differently per platform; the port uses stable sorts. Test: `locate::tests::station_counts_and_distances`.
15. **Epoch times.**
    - Original: `HomogDateTime`, `StdDateTime`, `IsDuplicateArrival`.
    - Reason: picks are float seconds since 1970. The original handles a pick set that crosses one day boundary or the 1 January boundary only; the port measures times from the earliest pick day and normalizes output dates. The `same_time` duplicate rule (same minute, times within the mean error) is evaluated on epoch seconds.
    - Tests: `time::tests::day_time_normalizes`, `locate::tests::duplicates_and_relative_picks`.
16. **Typed failures instead of undefined results.**
    - Original: `NLLoc` main loop, `LocOctree`, `LocGridSearch`.
    - Reason: every event gets a status (`located`, `rejected`, `not_located`, `invalid`) and a reason. Grids without a valid time anywhere give `no_travel_times`; a singular data covariance gives `singular_covariance`; picks whose origin time cannot be formed (only relative picks that cannot be paired, or |OT| ≥ 1e12 s) give `origin_time`, where the original prints an undefined time; an invalid pick (NaN time, error or weight) fails only its event with `invalid_pick` and the offending pick index.
    - Tests: `locate::tests::not_located_and_invalid_events`, `tests/nonlinloc/test_nonlinloc_bindings.py::test_invalid_pick_fails_only_its_event`.
17. **Origin-time scan loop bound.**
    - Original: `CalcSolutionQuality_GAU` / EDT origin-time search (steps of rms/100 out to 3 rms).
    - Reason: when the step is below the resolution of the time, the original loops forever; the port stops after 300 steps each way, the count the range implies.
    - Test: `locate::eval::tests::origin_time_scan_ends_below_time_resolution`.
18. **Undefined oct-tree values.** A NaN likelihood would corrupt the result tree (`addResult`, `getHighestLeafValue`); the port stores it as −∞. Test: `locate::octree::tests::tree_operations`.
19. **Oct-tree search with no subdivision.** If no cell is subdivided, the original reports an uninitialized hypocentre (`LocOctree`); the port returns the best initial cell. Test: `locate::tests::boundary_rejection_and_minimal_search`.
20. **Oct-tree statistics without scatter.** With `num_scatter = 0` the original has no samples to compute expectation and covariance from; the port integrates over the leaves (each a uniform cell). Test: `locate::tests::octree_statistics_without_scatter`.
21. **Grid-search maximum likelihood** (*legacy*).
    - Original: `LocGridSearch` keeps the node of minimum misfit.
    - Reason: for `EDT_OT_WT` and `GAU_ANALYTIC` with `LOCGAU2`, the likelihood also depends on the per-node origin-time variance, so the minimum-misfit node is not the most likely one; the port keeps the maximum-likelihood node.
    - Test: `locate::tests::grid_search_selects_maximum_likelihood`.
22. **Grid-search pdf normalization and scatter values.** The port subtracts the maximum log-likelihood before exponentiating (`CalcConfidenceIntrvl`, `GenEventScatterGrid`, `CalcExpectation`, `CalcCovariance`) to avoid underflow for many or precise picks, keeps grid values in f64 and computes node coordinates as `origin + i·d`. Scatter samples carry the ln pdf of their cell for both searches (the original's grid search stores the pdf, its oct-tree the log value); `.scat` files are read and written as given. Tests: `tests/nlloc.rs::grid_gau_analytic_3d_matches_original` (expectation within 1e-3 σ, variances within 2e-3); `tests/nonlinloc/test_nonlinloc_api.py::test_scatter_values`.
23. **Station counts and distances** (*legacy*).
    - Original: `CalcArrivalCounts`, `CalcArrivalDistances`.
    - Reason: the original counts label changes between consecutive arrivals in distance order, so a station is counted twice when another station's arrival sorts between its two phases, and it scans only the first `NumArrivalsLocation` entries, missing used stations. The port counts distinct labels over all used arrivals; the median keeps the original's station-ordinal rule.
    - Tests: `locate::tests::station_counts_and_distances`; `tests/nlloc.rs` (counts and distances against the original's hyp files).
24. **Azimuthal gap with fewer than two azimuths.** The original reads before the start of the azimuth array (`CalcAzimuthGap`); the port returns 360° for both gaps. Test: `locate::tests::azimuth_gaps`.
25. **Ellipsoid axis signs.** Eigenvector signs are arbitrary in the original's SVD (`CalcErrorEllipsoid`); the port orients each axis with dip ≥ 0, so azimuths can differ by 180° from the original. Tests: `locate::stats::tests::ellipsoid_of_oracle_covariance`; `tests/nlloc.rs` (`canonical_axes`).
26. **QuakeML confidence ellipsoid rotation** (*legacy*).
    - Original: `nllEllipsiod2QMLConfidenceEllipsoid`.
    - Reason: the plunge rotation is built with equal-sign sine terms, which is not a rotation and is singular at a 45° plunge. The port uses the orthogonal rotation.
    - Test: `locate::stats::tests::qml_rotation_round_trip`.
27. **Vp/Vs estimate** (*legacy*).
    - Original: `CalculateVpVsEstimate` (NLLocLib.c; Lahr, 1989).
    - Reason: the original leaves the first P-S pair out of the sums and weights `ts − B·tp` by `1/(es² + B·ep²)` instead of `1/(es² + B²·ep²)`. The port uses all pairs and the variance of `ts − B·tp`.
    - Tests: `locate::tests::vp_vs_ratio`; `tests/nlloc.rs::grid_gau_analytic_3d_matches_original` (legacy reproduces the original's 1.05609, the fix gives 1.5053 on the same event); `tests/nonlinloc/test_nonlinloc_api.py::test_legacy_flag_changes_only_the_documented_values`.
28. **Station delays and exclusions.** `LOCDELAY` uses the first matching delay (station label and phase or mapped phase); `LOCEXCLUDE` matches station prefixes as `isExcluded` does, without `LOCINCLUDE`. Test: `locate::tests::station_delays_and_exclusions`.
29. **No fixed limits.** Array limits (`MAX_NUM_ARRIVALS`, grid memory, oct-tree nodes) are replaced by documented allocation limits checked before allocating: `MAX_GRID_NODES` 2^27, `MAX_SEARCH_NODES` 2^24 (grid search), `MAX_OCTREE_NODES` 2^22, `MAX_SCATTER` 10^6, `MAX_ARRIVALS` 2000 per event, `MAX_EVENTS` 2^20. Tests: `locate::tests::parameter_errors`, `velocity::tests::grid_values`, `grid2time::tests::errors`, `io::tests::header_errors`, `tests/nonlinloc/test_nonlinloc_bindings.py::test_validation`.
30. **Longitude wrapping in closed form.** `azeqdist` (`map_project.c`) adds or subtracts 360° in a loop, which never ends for huge longitudes (found by the `control` fuzz target); the port wraps by whole turns in one step. Test: `projection::tests::wrap_and_poles`.
31. **Normalized oct-tree `prob_max`** (*legacy*).
    - Original: `SaveBestLocation` (`NLLocLib.c`) sets `probmax = expl(value)`, the unnormalized likelihood at the hypocentre, written as `QUALITY Pmax` (e.g. 8.6e+107). The grid search normalizes it (`CalcConfidenceIntrvl`).
    - Reason: the two searches reported values on different scales, and in f64 `exp(value)` overflows to infinity once ln pdf exceeds 709 (many precise picks; the original's `long double` does not). The port reports the largest leaf value of the oct-tree pdf normalized to unit integral (km^-3), the pdf of `keep_pdf` and of the scatter samples; hyp files written by the port carry this value as `Pmax`. `legacy_nonlinloc` gives the original's value.
    - Tests: `locate::tests::octree_statistics_without_scatter`, `tests/nonlinloc/test_nonlinloc_api.py::test_scatter_count_and_prob_max`.
32. **`grid_too_small` event reason.** The original rejects travel-time grids that do not cover the search grid (`IsGridInside`, `IsGrid2DBigEnough`) and, when no pick is left, reports no location. The port's drop reason for such picks was already `grid_too_small`; an event left without picks for that reason (e.g. a search grid whose top is above the grids' top) now has the event reason `grid_too_small` (code 8) instead of `no_grid`, which stays for picks without any grid. Tests: `locate::tests::not_located_and_invalid_events`, `tests/nonlinloc/test_nonlinloc_api.py::test_search_grid_above_the_travel_time_grids`, `::test_default_grids_cover_the_default_search`.

Not a difference: the scatter count. Each oct-tree leaf (`_getScatterSampleResultTreeAtLevels_`, `octtree.c`) or grid node (`GenEventScatterGrid`) gets `num_scatter` times its probability, rounded at random, and the oct-tree stops at `num_scatter`; so the oct-tree returns at most `num_scatter` samples (999 of 1000 is typical) and the grid search about `num_scatter`, as the original. Tests: `locate::tests::recovers_synthetic_hypocenter`, `tests/nonlinloc/test_nonlinloc_api.py::test_scatter_count_and_prob_max`.

### Python layer (`aseis.nonlinloc`)

- Station labels are `NET_STA_LOC` (`--` for an empty location), as in `aseis.reference.nonlinloc`.
- `locate_arrays` without a projection (None or `"NONE"`) returns NaN latitudes, longitudes and `expectation_latlon`. NLLoc's `TRANS NONE` writes y and x (km) as latitude and longitude, which a column named latitude would pass off as degrees; the rectangular values are in `hypocenter` and `expectation`. Hyp files written by the Rust crate keep the original's values. Test: `tests/nonlinloc/test_nonlinloc_api.py::test_location_without_projection_has_no_latitude`.
- `control_inputs(...)["locate"]` holds `search_grid` (`LOCGRID` as `(shape, origin, spacing)`), so it passes straight into `locate_arrays`; the raw binding `_aseis.nonlinloc.control_inputs` keeps the `search_shape`/`search_origin`/`search_spacing` keywords of the raw `locate`. Test: `tests/nonlinloc/test_files.py::test_control_inputs_pass_to_locate_arrays`.
- `travel_time_grids(labels=...)` computes the grids of those stations only, but sizes them and centres the default projection on all `stations`, so they equal the grids of a call without `labels` and cover `locate`'s default search volume; unknown labels raise `ValueError`. Test: `tests/nonlinloc/test_nonlinloc_api.py::test_grids_of_some_stations_are_those_of_all`.
- The rectangular frame of a rotated projection is converted to geographic values in catalogs: arrival azimuths (as NLLoc does), the horizontal-ellipse and ellipsoid azimuths and the east/north errors (the array API and hyp files keep the rectangular frame, as the original). Test: `tests/nonlinloc/test_nonlinloc_api.py::test_rotation_does_not_change_geographic_results`.
- QuakeML units: confidence ellipsoid and horizontal uncertainties in m, distances in degrees. obspy's hyp reader, used by `aseis.reference.nonlinloc`, leaves the ellipsoid in km.
- Hyp `RQual` is parsed as an integer (0-10); other values are a parse error.
- `locate` (in `src/aseis/nonlinloc/_catalog.py`) reads catalogs through the shared event tables (`aseis.core.tables`) and checks the output kind and every parameter before reading the catalog (a location call without events validates the Rust parameters). Without `inplace` it returns new events, made by `aseis.core.tables.output_results`, for the input's kind or `output`: results share unchanged objects with the input; deepcopy to edit them (every output event has its own lists, so appending to them never reaches the input). Per-pick a priori weights (`use_prior_weights`, `weight`, `instrument`) are only in `locate_arrays`. Tests: `tests/nonlinloc/test_nonlinloc_api.py::test_copy_or_inplace`, `tests/nonlinloc/test_catalog_core.py::test_parameters_fail_before_the_catalog_is_read`, `::test_inplace`, `::test_results_do_not_share_containers_with_the_input`.

- `locate`'s search volume, projection and default depth come from all the given stations and the parameters, never from the events' picks, epicentres or depths; default travel-time grids (top, reach) likewise. An event gets the same origin alone as in any batch. Tests: `tests/nonlinloc/test_nonlinloc_api.py::test_catalog_events_alone_or_together`, `::test_default_grids_ignore_which_stations_are_picked`.
- A pick's own phase code (`Pn`, `Pg`...) selects grids, phase ids, delays and exclusions when a grid or phase id knows it, else its P/S phase. Picks not used are reported in one `PickSkippedWarning` per reason. Test: `tests/nonlinloc/test_nonlinloc_api.py::test_phase_codes_select_grids`.
- Renamed keywords raise a `TypeError` naming the new keyword. The file parsers take a path or `text=` (exactly one); a missing path raises `FileNotFoundError`. Tests: `tests/nonlinloc/test_nonlinloc_api.py::test_invalid_arguments`, `tests/nonlinloc/test_files.py::test_paths_and_text_are_explicit`.
- Grid files are written to a temporary file and renamed, so a memory-mapped grid can be written back to its own files. The rename is always Rust's `std::fs::rename` (`Grid.write` calls it through `_aseis.nonlinloc.rename`): on Windows `os.replace` (`MoveFileExW`) refuses to replace a memory-mapped file, whereas Rust then retries with a POSIX-semantics rename (NTFS, Windows 10 1607 or later), which replaces it and leaves existing maps on the old data, as on Linux and macOS; `travel_time_grids(directory=...)` deletes stale angle files with `std::fs::remove_file`, which likewise falls back to a POSIX delete. Values are streamed through a 64 KiB buffer (`io::WRITE_BUFFER`), not encoded into a copy of the grid, so writing grids as they finish stays within the memory budget (`tests/memory.rs`). Memory-mapped grids are read-only and, on Linux and macOS, hold no file descriptor (the map outlives the closed file); on Windows memmap2 keeps a file handle per map. Tests: `tests/nonlinloc/test_grid.py::test_replacing_a_mapped_file_keeps_the_old_map` (Windows CI verifies the fallback). `travel_time_grids(directory=...)` writes each station's grid as it finishes and returns them memory-mapped; rewriting a directory without angles removes the old angle grids. Tests: `tests/nonlinloc/test_grid.py::test_writing_a_mapped_grid`, `::test_failed_write_leaves_no_temporary_file`, `::test_many_mapped_grids_hold_no_file_descriptors`, `tests/nonlinloc/test_nonlinloc_api.py::test_travel_time_grids_to_a_directory`, `io::tests::time_grid_round_trip`.

## Golden values

Unit tests pin the grids of every solver and mode (`grid2time::tests::golden_digests_on_any_thread_count`) and a batch of locations (`locate::tests::deterministic_across_thread_counts_and_batches`), after asserting that 1 and 4 threads give identical results. Every value is pinned, 499,698 in all (the grids' times, azimuths, dips and qualities of 5 stations; every field of every location, arrival, dropped pick, scatter and pdf sample, the search text as a digest), in one gzip fixture per case under `tests/data/golden/` (892 KB in all), written by `src/testutil.rs`:

- Values are written as shortest round-trip floats (of `f32` when every value of a column is one, as the grids' times are) and compared within a relative tolerance (2e-7 plus 1e-9 for grids, whose times are f32; 1e-10 plus 1e-12 for locations), NaN equal to NaN; integer columns (status, phase counts, numbers of arrivals and scatter samples) and lengths are exact. The fixtures are gzip-compressed with a zero modification time, so equal results give equal bytes.
- An FNV-1a digest of every bit of every column is asserted only when `ASEIS_GOLDEN_EXACT` is on (set, not empty and not "0") on x86-64 Linux, whose glibc recorded it; otherwise a digest that differs is printed as a note. `exp`, `ln`, `atan2`, `hypot`, `sin` and `cos` come from the math library, whose last bit may differ without any regression: on another platform, and on the same machine with another implementation.

With `ASEIS_GOLDEN_EXACT` off, the pins catch a 1e-6 relative change of every time of a grid, a reversed or transposed time column, two swaps of neighbouring values that cancel in plain and index-weighted sums (time and quality columns), and +1e-6 and -1e-6 relative changes of two values (time, dip) that the former pins, which sampled 256 values per column plus 4 random-weight sums, did not check; and a 1e-6 change of a location's depth, of one covariance and of one scatter sample, a reversed scatter column, two swapped residuals, +-1e-6 on two formerly unsampled scatter values, and a 1e-6 change of fields the former pins left out (maximum distance, an ellipsoid and the ellipse azimuth, an arrival's distance and travel-time error; a `max_distance *= 1 + 1e-6` mutant of `locate/mod.rs` fails the locations pins). Tests: `grid2time::tests::grid_pins_catch_changes`, `locate::tests::location_pins_catch_changes`.

Measured noise of the math library, with the flag off (all pins pass in every case):

| Run | Grid fixtures | Location values that move | Location digest |
| --- | --- | --- | --- |
| `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA` | identical, digests too | none | changes |
| OpenLibm (`LD_PRELOAD` of Julia's `libopenlibm.so`) | identical, digests too | 13, at most 5.8e-16 relative (`prob_max`) | changes |
| both | identical, digests too | none | unchanged |

`ASEIS_GOLDEN_PRINT` on rewrites the fixtures (`src/testutil.rs`).

## Migration onto the shared core

NonLinLoc's own copies of shared code were replaced by `aseis_core` (civil time, the NonLinLoc earth radius and km per degree, angle wrapping, event-offset checks), `crates/aseis-py/src/common.rs` (array views, errors, length checks, input-address records, column dicts, aseis's rayon pool) and `aseis.core` (event tables, pick selection, station joins, random streams, new rows, outputs, defaults, warnings). The grid and location results are bit-identical: the previous digests (grids 0x7b550a16c5cb19cf, 0x4f1f1bd61e5f1364, 0x4ba6d3176a190a8d, 0x53597a9e2377d03f; locations 0x8ab3a0ee5620e100) are unchanged. The catalog API was compared, event by event, before (the tree before the merge of the shared core, on the same extension) and after, on adversarial catalogs: base, default grids, several origins with a preferred origin of another event (picks with phase hints), repeated events, repeated pick ids, S without P, duplicate picks and missing stations give the same origins and arrivals. The reference wrapper (`aseis.reference.nonlinloc`) applies the same pick rules, so the differential tests compare like with like (`tests/nonlinloc/test_nonlinloc_reference.py::test_both_apply_the_same_uncertainty_rule`: the observation files hold exactly the picks and errors the rewrite locates with, on one-sided, two-sided, zero, missing, negative and infinite uncertainties). The deliberate changes:

- A pick's time error is the shared rule's `derived_uncertainty` (`aseis.core.select`): its `uncertainty`, else the mean of its lower and upper uncertainties, else the one side given; NaN, None and 0 mean missing and take `pick_uncertainty`. Before, a lone lower uncertainty was halved and a lone upper one ignored. Test: `tests/nonlinloc/test_catalog_core.py::test_uncertainty_rule`.
- An infinite or negative uncertainty (of either kind, or a bound of one; an infinite lower and a negative-infinite upper bound give -inf) leaves the pick out with a `PickSkippedWarning`; before it silently took `pick_uncertainty`. Test: `::test_infinite_or_negative_uncertainty_skips_the_pick`.
- An event without a resource id gets the content id of the event tables, also as its id in the output, and the random stream of that id (`aseis.core.tables.stream_ids`); before every such event used the stream of `"None"`. Only scatter-based values (errors, ellipsoids) of such events change. Picks without ids get the tables' ids, and arrivals link to them (before they linked to `"None"`). Test: `::test_events_and_picks_without_ids`.
- The warnings subclass the shared kinds where one matches: `NonLinLocWarning` is an `AseisWarning`; `LocationFailedWarning`, `EventSkippedWarning` and `PickSkippedWarning` (no time, an invalid uncertainty, dropped by the location for another reason, one warning per reason) subclass the shared ones; `GridFailedWarning` is NonLinLoc's alone. The new `MissingStationWarning` (picks on channels without coordinates, counted per pick, listed per channel) and `DuplicatePickWarning` (picks dropped by `duplicates`) subclass both `PickSkippedWarning` (so filters on it, NonLinLoc's or the shared one, still catch them, as before) and the shared kind of their own. Messages changed: `"N pick(s) not used: ZZ.NOPE..HHZ (no coordinates)"` is now `"N pick(s) on channels without coordinates left out: ZZ.NOPE..HHZ"`; `"N pick(s) not used: <id> (duplicate)"` is now `"N pick(s) dropped as duplicates: <id>"`; `"<id> (no time)"` is now `"N pick(s) without a time left out: <id>"`; other drops keep `"N pick(s) not used: <id> (<reason>)"`. Tests: `::test_shared_warning_kinds`, `tests/nonlinloc/test_nonlinloc_api.py::test_warnings_and_skipped_data`.
- `locate` takes ObsPy and obsplus pydantic catalogs and event tables, and returns the input's kind or `output` (`"obspy"`, `"pydantic"`, `"tables"`). Another input raises the shared `TypeError`. Tests: `::test_output_kinds`, `::test_inplace`, `tests/nonlinloc/test_nonlinloc_api.py::test_parameters_are_checked_before_the_catalog`.
- Picks without phase hints take the phases of the arrivals of their event's reference origin: its preferred origin when the event holds it, else its last origin. A preferred origin id naming another event's origin is therefore not used, and such an event is now located from its own origin's arrivals; before, ObsPy resolved the id to the other event's origin, whose arrivals use none of the picks, and the event was skipped. Test: `::test_preferred_origin_of_another_event`.
- `arrays["event_index"]` (`return_arrays`) gives catalog positions also when the event tables leave an event or a pick out (rows of the normalized events table for tables input). Test: `::test_event_index_is_the_catalog_position`.
- Without `inplace`, every output event has its own lists (core): appending to them never reaches the input. Results share unchanged objects with the input; deepcopy to edit them. Tests: `::test_results_do_not_share_containers_with_the_input`, `::test_shared_pick_without_id_inplace`.
- A repeated pick id within an event keeps the first pick of the id and the event, with the shared `DuplicateWarning` of `aseis.core.tables` (not a `NonLinLocWarning`); before, the location dropped the repeated pick as a duplicate with a `PickSkippedWarning`. The origins are the same. Test: `::test_repeated_pick_ids_keep_the_event`.
- `DEFAULTS` is a read-only dict (`aseis.core.params.Defaults`, a `dict` subclass) whose lists are frozen to tuples. Test: `::test_defaults_are_read_only`.
- Bindings: `_debug_input_addresses` returns the shared `_input_addresses` dict (`grid_times[i]`, `grid_angles[i]`, `model[i]` keys); `search_info` is a pyarrow string array, as every aseis text column (`pd.array(a, dtype="str")` gives pandas strings, `a.to_pylist()` a list; a pyarrow scalar never equals a `str`; test `tests/nonlinloc/test_catalog_core.py::test_search_info_is_a_text_column`); the grid addresses are those of the grids the location reads, taken after they are built; length and offset errors use the shared messages; all-broadcast element-wise inputs are limited to `MAX_ROWS` (2^25) points, and real arrays are not limited (before, every input was limited to 2^27). Tests: `tests/nonlinloc/test_nonlinloc_bindings.py::test_locate_inputs_reach_rust_without_copies`, `::test_grid2time_inputs_are_borrowed`, `::test_low_level_grid_functions`, `tests/nonlinloc/test_grid.py::test_point_counts_are_bounded_before_allocating`, `locate::tests` (offset messages).
- Parallel binding calls run on aseis's rayon pool (`common::detach`); serial ones only release the GIL. Tests: `tests/nonlinloc/test_nonlinloc_bindings.py::test_grid2time_runs_on_the_aseis_pool`, `::test_locate_runs_on_the_aseis_pool` (`aseis.testing.assert_runs_on_aseis_pool`; a mutant running on rayon's global pool fails both).
- An event whose reference origin cannot be read (a time out of range) is located: NonLinLoc reads picks and arrival phases only, so the event tables leave out just that origin (`to_tables(need_origin=False)`, with a `TimeOutOfRangeWarning`); before the core fix the whole event was left out. Test: `::test_an_unreadable_unused_origin_keeps_the_event`.
- Every uncertainty bound counts: a negative bound (or an infinite one) makes the pick's uncertainty invalid, so the pick is skipped even when the mean of the bounds would look valid or be 0 (the shared `derived_uncertainty`; the reference wrapper reads the same value). Test: `::test_each_uncertainty_bound_is_checked`.

## Differential tests

`tests/grids.rs`, `tests/accuracy.rs`, `tests/nlloc.rs` (Rust) and `tests/nonlinloc/test_nonlinloc_reference.py` (Python) run the original binaries from `ASEIS_BIN_DIR` (Vel2Grid, Grid2Time, NLLoc). They skip with a reason when the binaries are missing, and fail instead with `ASEIS_REQUIRE_REFERENCE` set to anything but empty or `0`. "FMM" is the port's fast-marching solver, "PLFD" its Podvin-Lecomte solver; "original grids" means the port runs on Grid2Time's own grid files. Caps are the measured values plus the stated margin; `ACC_MEASURE=1` prints the values of `tests/grids.rs`, `tests/accuracy.rs` and `tests/nlloc.rs` to re-record them.

| Quantity | Solver | Tolerance | Measured | Reason |
| --- | --- | --- | --- | --- |
| Model grid | - | exact after f32 cast | exact | same arithmetic |
| Travel times, 2D and 3D (max and mean \|dt\|/(1+t)) | FMM | measured + 10% | 2D 7.1e-3, 2.3e-3; 3D 1.16e-2, 4.7e-3 | the two methods' discretization errors (table above) |
| Travel times, 2D and 3D | PLFD | measured + 10% | 2D 4.6e-3, 1.5e-4; 3D 9.8e-3, 4.6e-4 | the differences from Time_3d (above) |
| Finite-difference scheme from a node, against Time_3d's (`tests/plfd.rs`) | PLFD | measured + 25%: 5.6e-7 relative at every node, every time finite; layered models (kinds 1 and 4) 3.6e-5 | 59 of 60 random models and 7 reverse-propagation models ≤ 4.5e-7; one layered 2.9e-5 | float32 rounding; `face::TIE` (difference 4) |
| Travel times, low-velocity zone with boreholes | FMM, PLFD | measured + 10% | FMM 1.44e-2, 5.2e-3; PLFD 5.4e-3, 1.0e-3 | head waves on both faces of the zone, errors of opposite sign |
| Take-off angles off discontinuities (fraction > 5° apart) | FMM, PLFD | measured + 10%; on discontinuities ≤ 8.4°; qualities ≤ 5% differ | FMM ≤ 2.3e-3 (1.1e-2 in the LVZ); PLFD 0; on discontinuities 7.6° and 3.5° | gradients of different times |
| Take-off angles from Grid2Time's own times | `angles_from_times` | bit-identical words | identical | same algorithm on the same times |
| Projections (SIMPLE, SDC, AZ_EQ WGS-84/GRS-80, rotated) | - | 1.5e-6 km at 6 stations | | `%f` in the Grid2Time header |
| Oct-tree 2D ML hypocentre, OT | original grids | 0.175 km, 0.02 s | identical, 0 s | |
| Oct-tree expectation, variances | original grids | 0.2 σ, 25% | ≤ 0.008 km, ≤ 9% | different random streams |
| Grid search 3D (GAU_ANALYTIC) | original grids | hypocentre exact; OT, RMS 2e-3; expectation 1e-3 σ; variances 2e-3; Pmax 1e-3 | within 1e-6 | deterministic |
| Hyp text | original grids | keywords identical, numbers to printed precision (+2e-3 relative) | | |
| Locations on own grids | FMM | measured + 50% | hypocentre 0.044 km, OT 0.026 s, RMS 25%, variances 34% + 0.006 km², times 0.053 s, ray angles 1.9° | travel-time differences |
| Locations on own grids | PLFD | measured + 50% | hypocentre 5e-6 km, OT 0.003 s, RMS 1.7%, expectation 0.027 σ, variances 5.6%, times 0.007 s, ray angles 0.3° | travel-time differences |
| Python catalog `locate` vs reference `locate`, every event | FMM, PLFD vs Grid2Time | measured + 50% (`test_nonlinloc_reference.py` `MEASURED`) | FMM: epicentre 0.029 km, depth 32 m, OT 0.011 s, axes 6.1%, horizontal covariance 15%, normalized azimuth 6.6; PLFD: 0.028 km, 16 m, 0.004 s, 4.2%, 10%, 7.0 | travel-time differences and oct-tree sampling of nearly flat pdfs |
| Python horizontal-ellipse azimuth (axis), every event | FMM, PLFD vs Grid2Time | difference × (r² − 1) for the axis ratio r: measured + 50%, and at most 45° (half the range, so a nearly round ellipse is still compared) | 1.2–23° raw at ratios 1.10–1.34 | a covariance change turns the axis by about \|dC\| / (a² − b²) (Davis-Kahan): a nearly round ellipse has an ill-defined azimuth |
| Python latitude/longitude errors (deg) | FMM, PLFD vs Grid2Time | measured + 50% per event and on the mean \|log ratio\| | FMM 9.0%, 3.4%; PLFD 5.5%, 2.7% | obspy's hyp reader omits cos(latitude) for the longitude error; compared after that factor |
| Python ellipsoid rotation, `legacy_nonlinloc` | FMM, PLFD vs Grid2Time | difference × (d² − 1) for the intermediate/minor ratio d, measured + 50%, and at most 45°, where the major axis plunges < 85° (4 of 6 events) | FMM 6.2, PLFD 2.0 | the rotation orients two nearly equal axes; it trades with the azimuth for a steep major axis |
| Python `locate_arrays` on the original's memory-mapped grids | original grids | hypocentre 1e-3 km, OT 1e-3 s, RMS 1e-3, residuals 2e-3 s, take-off 0.11° | | printed precision |
| Python travel times at random points | FMM, PLFD vs Grid2Time | measured + 15% (angle fraction + 0.2%) | FMM max 3.5e-3, mean 1.4e-3, 0.45% of angles > 5°; PLFD 3.1e-3, 1.1e-4, none (max 2.1°) | interpolation of the 2D grids |
