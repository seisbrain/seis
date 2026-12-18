# Vendored original programs

These are the original programs that seis rewrites in Rust. They are kept only as reference implementations (oracles) for differential tests. They are not built into seis wheels. Build them with `scripts/build_reference.sh`.

| Directory | Program | Upstream | Version | License |
|---|---|---|---|---|
| `hash/` | HASH | Hardebeck & Shearer, USGS; copy from https://github.com/victoragaba/SURG-Mars (`project/data/HASH_v1.2`), identical in its Fortran to https://github.com/cangyeone/focal-mechanisms (`hash/`) | v1.2 | US Government work, public domain |
| `hypoinverse/` | Hypoinverse | Klein, USGS; copy from https://github.com/niosh-mining/pypoinverse (`hyp1.41`) | 1.41 | US Government work, public domain |
| `nonlinloc/` | NonLinLoc | https://github.com/ut-beg-texnet/NonLinLoc (formerly alomax/NonLinLoc) | commit 3eb0c1e5be11e3cc4229f1130d4d11c4699b31da | GPL-3 |
| `growclust/` | GrowClust | https://github.com/dttrugman/GrowClust | commit 53226cf7662ab5bab5db87138d1ae63227d4ba63 | GPL-3 |
| `qseis/` | QSEIS 2006a | Wang, GFZ Potsdam; Pyrocko's distribution https://github.com/pyrocko/fomosto-qseis | commit 48f2b6bd7ae4f02ade89bb5d2e283ed2156d1208 | GPL-3; without its Numerical Recipes routines (see below) |
| `cps/` | hprep96, hspec96, hpulse96 (Computer Programs in Seismology) | Robert B. Herrmann; https://github.com/rbherrmann/ComputerProgramsSeismology, from `NP330.Oct-12-2026.tgz` (`PROGRAMS.330/VOLVI/src`, `PROGRAMS.330/SUBS`) | commit 4ab6aa02bd286aab88c043053bef5250b1e251c6 (3.30, 2026-10-12) | MIT (`cps/LICENSE`) |
| `real/` | REAL (Rapid Earthquake Association and Location) | Miao Zhang; https://github.com/Dal-mzhang/REAL | commit 6435ace552d1efe72e633e8f82a5f9d8467f1049 | MIT (`real/LICENSE`) |
| (not vendored) | HypoDD | https://github.com/fwaldhauser/HypoDD, downloaded at build time by `cmake/hypodd` | commit fb40407fb768cbdc23a11e27bc841f5d4a98abb7 | none; the author asks that modified code not be redistributed |

Removed from the upstream copies: object files, executables, archives (`.tgz`, `.zip`) and files marked `OLD`.

## Modifications

### HASH

- `param.inc`: `npick0` raised from 500 to 1000.
- `rot.inc`: grid spacing allowed down to 2 degrees (`dang0=2.0, ncoor=472410`).
- `vel.inc`: takeoff-angle tables extended from 0–39 km depth (3 km step) and 0–200 km distance to 0–100 km depth and 0–300 km distance (2 km steps).
- `seis_driver.f` (new): a driver with a simple exchange-file protocol, documented in its header, used by `seis.reference.hash`.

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

Only the ten files that build `hprep96`, `hspec96` and `hpulse96` are copied, unchanged; `cps/CMakeLists.txt` (new) builds them as the original Makefile does.

### HypoDD

`cmake/hypodd` only resizes array-dimension parameters (`hypoDD.inc`, `ph2dt.inc`) in the build directory. Nothing is redistributed.
