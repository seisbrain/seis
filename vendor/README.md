# Vendored original programs

These are the original programs that seis rewrites in Rust. They are kept only as reference implementations (oracles) for differential tests. They are not built into seis wheels. Build them with `scripts/build_reference.sh`.

| Directory | Program | Upstream | Version | License |
|---|---|---|---|---|
| `hash/` | HASH | Hardebeck & Shearer, USGS; copy from https://github.com/victoragaba/SURG-Mars (`project/data/HASH_v1.2`), identical in its Fortran to https://github.com/cangyeone/focal-mechanisms (`hash/`) | v1.2 | US Government work, public domain |
| `hypoinverse/` | Hypoinverse | Klein, USGS; copy from https://github.com/niosh-mining/pypoinverse (`hyp1.41`) | 1.41 | US Government work, public domain |
| `nonlinloc/` | NonLinLoc | https://github.com/ut-beg-texnet/NonLinLoc (formerly alomax/NonLinLoc) | commit 3eb0c1e5be11e3cc4229f1130d4d11c4699b31da | GPL-3 |
| `growclust/` | GrowClust | https://github.com/dttrugman/GrowClust | commit 53226cf7662ab5bab5db87138d1ae63227d4ba63 | GPL-3 |
| `qseis/` | QSEIS 2006a | Wang, GFZ Potsdam; Pyrocko's distribution https://github.com/pyrocko/fomosto-qseis | commit 48f2b6bd7ae4f02ade89bb5d2e283ed2156d1208 | GPL-3; without its Numerical Recipes routines (see below) |
| `cps/` | hprep96, hspec96, hpulse96, srfdis96, srfdrr96, srfdrl96 (Computer Programs in Seismology) | Robert B. Herrmann; https://github.com/rbherrmann/ComputerProgramsSeismology, from `NP330.Oct-12-2026.tgz` (`PROGRAMS.330/VOLIV/src`, `PROGRAMS.330/VOLVI/src`, `PROGRAMS.330/SUBS`) | commit 4ab6aa02bd286aab88c043053bef5250b1e251c6 (3.30, 2026-10-12) | MIT (`cps/LICENSE`) |
| `real/` | REAL (Rapid Earthquake Association and Location) | Miao Zhang; https://github.com/Dal-mzhang/REAL | commit 6435ace552d1efe72e633e8f82a5f9d8467f1049 | MIT (`real/LICENSE`) |
| (not vendored) | HypoDD | https://github.com/fwaldhauser/HypoDD, downloaded at build time by `cmake/hypodd` | commit fb40407fb768cbdc23a11e27bc841f5d4a98abb7 | none; the author asks that modified code not be redistributed |

Removed from the upstream copies: object files, executables, archives (`.tgz`, `.zip`), files marked `OLD` and the `.out2` files of HASH's examples (its lists of all acceptable mechanisms).

## Modifications

### HASH

- `param.inc`: `npick0` raised from 500 to 1000.
- `rot.inc`: grid spacing allowed down to 2 degrees (`dang0=2.0, ncoor=472410`).
- `vel.inc`: takeoff-angle tables extended from 0–39 km depth (3 km step) and 0–200 km distance to 0–100 km depth and 0–300 km distance (2 km steps).
- `seis_driver.f` (new): a driver with a simple exchange-file protocol, documented in its header, used by `seis.reference.hash`.
- Build flags, not a change to the sources: `hash/CMakeLists.txt` compiles `fmamp_subs.f` with `-fno-automatic` (static local variables) and `uncert_subs.f` with `-finit-integer=1` (integer locals set to 1 on every call), because two local variables that HASH v1.2 reads before it sets them change its results. With the default flags the results depend on the compiler and the optimisation level. With these flags gfortran (GCC 15, x86-64) gives the same output at `-O0` and `-O3`, the same as the earlier `-O3` build; CMake warns for another compiler.
  - `fmamp_subs.f` FOCALAMP_MC sets `astep`, the step of its S/P ratio tables (`astep=1./real(ntab)`), only on the call that builds those tables. The tables are saved, `astep` is not, and every later call with the same grid spacing divides by it. gfortran at `-O0` then reads a stale stack slot (3.4e-41 in one run), every table index overflows (`NINT` gives 0 there, so every lookup reads the first entry, a P node), the predicted log10 ratio is HASH's nodal value 4.0 for every mechanism, and the S/P ratios of every event but the first of a run select nothing. From `-O1` up, gfortran happens to fold the first call's value into the code (constant propagation through the undefined path), which gives the intended algorithm. `-finit-local-zero` sets `astep` to 0, which has the same effect as the stale slot. With static storage every call uses the first call's step. HASH's own `example3.out` is consistent with the `-O0` result, in which the S/P ratios of events 2 to 24 constrain nothing (`crates/seis-hash/PORTING.md`, deviation 20).
  - `uncert_subs.f` MECH_ROT reads `iuse` unset when the rotation axis it builds is NaN, so that all three `theta` are NaN. Mostly the two frames share a vector whose single-precision dot product rounds above 1: `acos` gives NaN, the "same vector" shortcuts (`phi(k).lt.1e-4`) are skipped, and the zero difference vector is normalised to 0/0. Less often the two difference vectors it keeps are parallel. Any `iuse` from 1 to 3 then gives a NaN angle, and HASH skips that combination. MECH_ROT also reads `irot`, the combination it returns, unset when no combination gives an angle below 180 degrees. That happens for many mechanisms compared with themselves: the matching combination is NaN and the others are exactly 180 (`crates/seis-hash/PORTING.md`, deviation 21). `irot = 1` keeps the given vectors, as the earlier `-O3` build did (byte-identical output). A stale `iuse` can index out of bounds: a `-O0` build crashed there on a synthetic catalog. A stale value of either can also change a result silently: an independent review found a `-O0` build that moved one polarity-only mechanism by 0.3 degrees, which `-finit-integer=1` on this file alone corrects. `-finit-local-zero` would set `iuse` to 0, which indexes out of bounds. `irot` is only compared, so 0 acts as 1.
  - Other reads before a set do not depend on the flags. SAVEd variables tested on the first call (`dangold` in FOCALMC and FOCALAMP_MC, `ifirst` in `util_subs.f`) rely on static storage starting at zero, as gfortran's does. MK_TABLE (`vel_subs.f`) reads one ray past the last one traced when a source depth is 0 (`crates/seis-hash/PORTING.md`, deviation 11). Builds of `vel_subs.f` with its locals filled with inf, -inf or NaN, or static, at `-O0` and `-O3`, give byte-identical output on HASH's table examples (drivers 2, 3 and 5) and on the takeoff tables of `crates/seis-hash/tests/diff_tables.rs` (five models, depths from 0 km), so it needs no flag.

### Hypoinverse

- `source/allsubs.f`: converted CRLF line endings to LF, and removed a stray carriage return inside a comment that broke compilation with CMake/Ninja.

### GrowClust

- `SRC/grow_params.f90`: the algorithm parameters are module variables with the original defaults instead of `parameter` constants, and can be overridden by a `growclust_params` namelist read by the new subroutine `READ_SEIS_PARAMS`.
- `SRC/growclust.f90`: reads the namelist file given as an optional second command-line argument.

### NonLinLoc

None.

### QSEIS

None to the vendored files. Upstream's four Numerical Recipes routines (`bessj.f`, `bessj0.f`, `bessj1.f`, `four1.f`) are under Numerical Recipes' proprietary licence, not GPL-3, and are not vendored: `vendor/qseis/CMakeLists.txt` (built with `SEIS_QSEIS=ON`, the default of `scripts/build_reference.sh`) downloads them at configure time from the same commit, checks their SHA-256 and compiles them into the oracle binary only. The Rust rewrite does not use them (`crates/seis-qseis/PORTING.md`). Upstream's autotools files (`configure.ac`, `Makefile.am`) and README are replaced by `vendor/qseis/CMakeLists.txt`.

### REAL

Only REAL itself is copied, unchanged: `src/REAL` (`REAL.c` and its Makefile), the licence, readme, history and user guide, and the demos' station lists, run scripts, table scripts and tables. Left out: the bundled executables (`bin/`), VELEST and the HypoDD folders of the demos (other programs, not used), the demo day's picks (`demo_real/Pick` and `demo_real/Pick_PhaseNet`: 4.7 MB, fetched and checked by sha256 by `scripts/build_reference.sh` into `build/reference/real-demo`) and `itvel.taup` (a TauP model binary that `taup_tt.py` rebuilds). `real/CMakeLists.txt` (new) builds `REAL` with OpenMP, as the Makefile does, at `-O2` and without floating-point contraction.

### Computer Programs in Seismology

Only the thirteen files that build `hprep96`, `hspec96`, `hpulse96`, `srfdis96`, `srfdrr96` and `srfdrl96` are copied, unchanged; `cps/CMakeLists.txt` (new) builds them as the original Makefile does. The archive holds other people's programs too, evalresp and Lawson and Hanson's least squares among them, which seis must not use: take single files from it by name, and never unpack or search the whole.

### HypoDD

`cmake/hypodd` only resizes array-dimension parameters (`hypoDD.inc`, `ph2dt.inc`) in the build directory. Nothing is redistributed.
