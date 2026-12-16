# aseis agent guide

aseis rewrites established seismology programs in Rust, exposes them to Python through pyo3 with zero-copy numpy arrays, and wraps them in an ObsPy-level API. The programs:

| Program | Rust crate | Python package | Original (reference oracle) |
|---|---|---|---|
| HASH v1.2 | `crates/aseis-hash` | `aseis.hash` | `vendor/hash` (Fortran 77, public domain) |
| GrowClust | `crates/aseis-growclust` | `aseis.growclust` | `vendor/growclust` (Fortran 90, GPL-3) |
| Hypoinverse 1.41 | `crates/aseis-hypoinverse` | `aseis.hypoinverse` | `vendor/hypoinverse` (Fortran, public domain) |
| NonLinLoc | `crates/aseis-nonlinloc` | `aseis.nonlinloc` | `vendor/nonlinloc` (C, GPL-3) |
| HypoDD | `crates/aseis-hypodd` | `aseis.hypodd` | not vendored; black-box binary only (see Licensing) |
| Pickers (FilterPicker, ObsPy triggers) | `crates/aseis-pick` | `aseis.pick` | not vendored: PyPI `filterpicker==1.1.0` (MIT, optional, installed locally) and `obspy.signal.trigger` (LGPL-3.0) |
| PyOcto 0.2.2 | `crates/aseis-pyocto` | `aseis.pyocto` | not vendored; the PyPI package `pyocto==0.2.2` (MIT), installed locally for tests |
| Waveform processing (ObsPy `Trace`/`Stream` methods) | `crates/aseis-waveform` | `aseis.waveform` | not vendored: ObsPy 1.5.2 (LGPL-3.0) and SciPy (BSD-3-Clause), run from Python as the oracle |
| Source parameters and magnitudes (SourceSpec method, Wood-Anderson ML, peak ground motion) | `crates/aseis-source` | `aseis.source` | not vendored: SourceSpec 1.8 (reference; CeCILL-2.1), PyPI `sourcespec==1.8` installed locally for tests; ObsPy 1.5.2 (LGPL-3.0) for Wood-Anderson and ML |

## Layout

- `crates/aseis-core`: shared Rust code (geometry, deterministic RNG).
- `crates/aseis-<prog>`: the pure-Rust rewrite of one program. No Python types here.
- `crates/aseis-py/src/<prog>.rs`: pyo3 bindings for one program, registered as `aseis._aseis.<prog>`. `common.rs` is the reference example of the binding pattern.
- `src/aseis/<prog>/`: the ObsPy-level Python API (ObsPy or pydantic catalogs, event tables or arrays in; the same kind out) calling `aseis._aseis.<prog>`.
- `src/aseis/core/`: shared Python helpers (pick tables, station lookup, velocity models, differential times).
- `src/aseis/testing.py`: synthetic datasets with known truth (`make_synthetic_dataset`).
- `src/aseis/reference/<prog>/`: wrappers that run the original compiled programs as subprocesses. They are the oracles for differential tests and stay working.
- `tests/<prog>/`: Python tests. `tests/oracle_tests/test_<prog>.py`: the Python tests that compare with an original (see Testing). `fuzz/<prog>/`: a cargo-fuzz crate per program.
- `benchmarks/`: the benchmark harness against the originals (`python -I benchmarks/run.py`); it writes `docs/benchmarks/data/`, from which the Benchmarks pages draw their graphs.
- `vendor/`: original sources, built only for testing by `scripts/build_reference.sh` into `build/reference/aseis/bin`. Never shipped in wheels.

## Rules for program work

- Stay inside your program's paths: `crates/aseis-<prog>/`, `crates/aseis-py/src/<prog>.rs`, `src/aseis/<prog>/`, `tests/<prog>/`, `tests/oracle_tests/test_<prog>.py`, `fuzz/<prog>/`. You may add dependencies to your own crate's `Cargo.toml`. Do not edit shared files (root `Cargo.toml`, `crates/aseis-core`, `crates/aseis-py/src/lib.rs`, `crates/aseis-py/Cargo.toml`, `pyproject.toml`, `src/aseis/core/`, `src/aseis/testing.py`, `src/aseis/reference/`, `AGENTS.md`); describe needed shared changes in your report instead.
- Do not commit, push, or add AI attribution anywhere.
- Port the algorithm, not the accidents. Use f64 throughout. Where the rewrite deliberately differs from the original (bug fixes, NaN guards, removed fixed array limits, different RNG), record each difference in `crates/aseis-<prog>/PORTING.md` with the original location (file and routine), the reason, and the test that demonstrates it. Everything else must match the original within stated tolerances.
- Remove fixed array limits; validate inputs and return typed errors (`thiserror`) instead of panicking. Never panic across the FFI boundary on user input.
- Parallelize with rayon where it pays (independent events, grid searches, bootstrap). Results must be identical for any thread count: derive random streams from `aseis_core::rng::Rng::for_stream(seed, stream_id)` per independent unit, never from a shared generator. Test `RAYON_NUM_THREADS=1` against the default.
- Prefer pure-Rust dependencies (e.g. `faer` or `nalgebra` for linear algebra) so wheels need no system libraries.
- No coverage exclusions (`# pragma: no cover`, `#[coverage(off)]`). Use `assert!`/`debug_assert!` for internal invariants that cannot be reached.
- Docstrings are numpydoc with Markdown: a one-line summary, then `Parameters`, `Returns` and the other numpydoc sections, code in backticks and examples in ```` ```python ```` fences. No reST field lists (`:param x:`), Sphinx roles (`:func:`), directives or `::` blocks: great-docs prints them as raw text. A code span naming a documented object (`` `aseis.core.velocity.layered_model()` ``) links to it. `tests/core/test_docstrings.py` checks the API reference.

## Program API conventions

Every program package has the same shape and the same names. A new program copies it; a deviation needs a reason in the program's docs.

| Concept | Rule | Examples |
|---|---|---|
| Files | `__init__.py` re-exports only; `_warnings.py` holds the warning classes only; `_catalog.py` (private) collects inputs from event tables and builds result rows; `core.py` holds the public functions, `DEFAULTS`, `STATUS` and `LIMITS`; `io.py` reads and writes the original's files | `aseis.hash._warnings`, `aseis.hypodd.io` |
| Layers | `<verb>` takes anything `aseis.core.tables.to_tables` reads (ObsPy, obsplus pydantic, `EventTables`) and returns the input's kind, with `inplace=` (a non-catalog input, such as PyOcto's pick table, gives `EventTables`); `aseis.core.tables.to_obspy`, `to_pydantic` and `to_tables` convert between kinds; `<verb>_tables` takes and returns DataFrames, only where the natural input is a table that is not a catalog (differential times, a pick table); `<verb>_arrays` takes numpy arrays and returns a dict of arrays, no pandas | `focal_mechanisms` / `focal_mechanisms_arrays`; `relocate` / `relocate_tables` / `relocate_arrays`; `associate` / `associate_tables` / `associate_arrays`; `filterpicker` / `filterpicker_arrays` |
| Raw results | only `<verb>_arrays` returns raw arrays (diagnostics, pdf or bootstrap samples); no keyword changes a function's return type (no `output=`, no `return_arrays=`): a different result is a different function | `aseis.nonlinloc.locate_arrays(..., keep_scatter=True)` |
| Keywords | flat, keyword-only, default `None` (the binding fills the Rust default, exported read-only as `DEFAULTS`); the catch-all is `**params`; no `config=` dicts | `n_trials=None`, `DEFAULTS["n_trials"]` |
| Gathering keywords | `DEFAULTS.collect(locals(), names)` (`aseis.core.params`), not hand-written dicts | |
| Positional inputs | `catalog`, `stations` (anything `aseis.core.stations` reads), `velocity_model`, then program data (`differential_times`, `picks`) | `associate(picks, stations, velocity_model)` |
| Velocity models | `velocity_model`: an `xr.Dataset`, 1D (`vp` and `vs` on the dim `depth`, `aseis.core.velocity.layered_model`) or, where supported, 3D (dims `x`, `y`, `depth`, `aseis.core.velocity.velocity_grid`) (NonLinLoc takes one; GrowClust takes travel-time grids of one through `grids=`). 1D-only programs (HASH, Hypoinverse, HypoDD) raise `ValueError("<program> supports 1D velocity models only; ...")` naming the alternative (`aseis.core.velocity.require_1d`); a program checks a model at its boundary with `check_layered_model` or `check_velocity_model`. Every `velocity_model` (HASH's `velocity_models`, Hypoinverse's `s_velocity_model`) also takes a file path: the program resolves it once at its boundary with `aseis.io.as_velocity_model(value, program=..., only_1d=...)`, which passes a Dataset through as the same object and reads a path with `aseis.io.read_velocity_model` (a 1D-only program refuses a 3D file before reading its values) | `velocity.layered_model([0.0, 4.0], [5.0, 6.0], [2.9, 3.5])`; `hypo.locate(cat, inv, "model.csv")` |
| Units | SI base units everywhere in the public API: m, s, m/s, kg/m³, N·m, J, Pa, Hz. This covers keywords and `DEFAULTS`, catalogs and event tables, `*_tables` and `*_arrays` inputs and outputs, velocity models (depth m below sea level, vp/vs m/s), xarray grids and projections (x, y, depth m), the results of every file reader and the inputs of every writer. Angles stay degrees (latitude, longitude, strike/dip/rake, takeoff from the downward vertical, azimuth clockwise from north), as does QuakeML's epicentral `distance`; times are `UTCDateTime`/`datetime64` in catalogs and tables, float seconds in arrays. No unit suffixes: the convention fixes them. Rust crates may keep a program's own units internally; the binding converts at the boundary, in one place per quantity, and file text stays in its format's units. Each docstring states the unit. | `max_station_distance=120000.0` (m), not `max_station_distance_km=120`; `datum`, not `datum_km`; `layered_model([0.0, 4000.0], [5000.0, 6000.0], [2900.0, 3500.0])` |
| Original names | A keyword with no cross-program concept keeps the original program's name, lower-case | Hypoinverse `dxfix`, GrowClust `distmax` |
| Legacy switches | `legacy_<original>: bool = None` (default off) reproduces the original where the rewrite fixes a bug | `legacy_hash_v12`, `legacy_hypoinverse141`, `legacy_obspy` |
| Status codes | `STATUS`: code to meaning of the `status` column of the main per-event result (0 is success); other code columns `<KIND>_STATUS` | `aseis.hash.STATUS`, `aseis.hypodd.CLUSTER_STATUS` |
| Limits | `LIMITS`: a read-only mapping of `max_<thing>` sizes a call refuses beyond, separate from `DEFAULTS` | `aseis.hypodd.LIMITS["max_events"]` |
| Warnings | `<Prog>Warning(aw.AseisWarning)` is the base; each kind subclasses it and the shared kind it means (`aseis.core.warnings`); one aggregated warning per kind per call, emitted with `aw.warn_events(...)` directly (no per-program wrapper) | `aseis.hash.EventSkippedWarning` |
| Bad parameters | unknown keyword: `TypeError` (`aseis.core.params.reject_unknown`, which names the replacement of a keyword of the original program); bad value: `ValueError("<name>: ...")`; checked before any catalog work through the binding's `check_params(**params)` | |
| Binding | `crates/aseis-py/src/<prog>.rs`: one `common::settings!` list (gives `apply`, `dump` and `DEFAULTS`), `check_params`, inputs read through `common::Table` or views, outputs through `common::Columns`/`columns!`, work in `common::detach` | `hash.rs` |
| I/O (Wave 3, R13) | `aseis.<prog>.io.read_<file>(path=None, *, text=None)` and `write_<file>`; until then the readers keep their present forms | |

## Documentation structure

The docs in `docs/` follow [Diátaxis](https://diataxis.fr): each page is one kind, and each kind of content has one place. The sidebar is set in `docs/great-docs.yml` (`user_guide:`).

| Kind | Where | What goes there |
|---|---|---|
| Tutorial | `docs/user_guide/workflow.qmd` (Get started, with `installation.qmd`) | One learning path on the example data: picks → association → location → relocation → mechanisms. Links to the guides for more; no option lists, no background. |
| How-to guides | `docs/user_guide/<prog>.qmd`, `io.qmd` | Task by task ("Locate a catalog", "Read Hypoinverse files"): short runnable examples, a table of the few options users change, then a link to the API reference for the rest. Only what a user needs to act correctly; a behaviour that users of the original would trip over gets one line (or a row of a short "Coming from <original>" table) and a link to the about-note. |
| Reference | API reference (generated from docstrings, sections in `great-docs.yml`), `docs/user_guide/basics.qmd` (conventions: inputs, units, names) | Every parameter, return value and unit, in the docstring. Guides link here instead of repeating parameters. |
| Explanation | `docs/user_guide/about/<prog>.qmd` ("About <Program>"), `about/aseis.qmd` (how aseis is made, validation and limits, licences) | What the program is based on (authors, papers, versions), how the rewrite was made (from the original, or clean-room for HypoDD), validation (oracles, tolerances, example comparisons), differences from the original with a link to `crates/aseis-<prog>/PORTING.md`, the original's control names, performance, licence and attribution, limits. |

Never put porting, Rust/pyo3 or speed details, oracle comparisons, tolerances, Fortran/C quirks, file-format history or licences in a guide or the tutorial: they go in the program's about-note. A docstring's summary says what the function does; provenance goes in its `Notes` section or the about-note. A new program adds a guide, an about-note and their two sidebar entries. Guides stay short: prefer a code example to a paragraph and a table to a list of caveats. `docs/index.qmd` is task-first, with one line on what aseis is.

## Imports in docs and examples

Docs (`docs/**/*.qmd`, `README.md`), docstring examples and example scripts import every aseis module the same way, with the same alias everywhere, and call through it (`hypo.locate(...)`), never `from aseis.<program> import ...` or `aseis.<program>.<function>(...)`. Prose that names a module or function keeps the full name (`aseis.hypoinverse.locate`). Library code and tests may import as they need.

Setup that a reader needs to run the next visible block (example data, files) goes in a folded cell (`#| code-fold: true` with a `#| code-summary:` such as "Setup: example data"), never in a hidden one (`#| echo: false`): folded cells are visible, so they follow these import rules. Where an example needs files, link them for download (`docs/user_guide/data/<program>/`, copied into the built site) or write them in a folded cell. Only build plumbing (changing into a data directory) and pure plotting or styling may be hidden.

| Module | Import |
|---|---|
| top-level names (`read`, `Stream`, `Trace`, `read_inventory`, `Inventory`) | `import aseis`, then `aseis.read(...)` |
| `aseis.hypoinverse` | `import aseis.hypoinverse as hypo` |
| `aseis.nonlinloc` | `import aseis.nonlinloc as nll` |
| `aseis.growclust` | `import aseis.growclust as grow` |
| `aseis.hypodd` | `import aseis.hypodd as hdd` |
| `aseis.hash` | `import aseis.hash as ahash` |
| `aseis.pyocto` | `import aseis.pyocto as octo` |
| `aseis.pick` | `import aseis.pick as apick` |
| `aseis.waveform` | `import aseis.waveform as wf` |
| `aseis.inventory` | `import aseis.inventory as ainv` |
| `aseis.io` | `import aseis.io as aio` |
| `aseis.source` | `import aseis.source as asrc` |
| `aseis.core`, `aseis.examples`, `aseis.testing` | `from aseis import core, examples, testing`, then `core.to_tables(...)`, `examples.load()` |
| `aseis.core` submodules | by module name: `from aseis.core import grid, proj, velocity`, then `proj.Projection(...)` |
| a program's file readers | through the alias: `grow.io.read_events(...)`, `hdd.io.read_inputs(...)` |
| ObsPy | `import obspy`, then `obspy.UTCDateTime(...)`; import directly only what has no top-level name (`from obspy.imaging.beachball import beach`) |
| numpy, pandas, xarray, matplotlib.pyplot | `np`, `pd`, `xr`, `plt` |

An alias is the module name or the community's short name; where that name is taken (the builtin `hash`, the stdlib `io`, the variables `pick` and `inv`), it gets an `a` prefix, as `aw` is `aseis.core.warnings`. Do not name variables after these aliases or the imported core submodules. A new module adds its alias here first. (Existing PyOcto scripts may still `import aseis.pyocto as pyocto` to run unchanged; aseis's own docs use `octo`.)

## Bindings and zero copy

- Take arrays as `PyReadonlyArray1/2<T>` and use `.as_array()` views; do not convert to `Vec` on the way in.
- Return arrays by moving owned `Vec`/`ndarray::Array` into numpy with `into_pyarray` (no copy). Return a dict or tuple of arrays for tabular results.
- Release the GIL around all work that scales with the input, parsing and formatting included: `common::detach(py, || ...)` for anything that reaches rayon (it runs on aseis's own pool), `py.detach(|| ...)` only for serial work (rayon inside it would start rayon's global pool). Nothing inside touches Python.
- Validate lengths, shapes and values and raise `ValueError` with a clear message.
- Python tests must prove zero copy: inputs via `aseis._aseis.common._data_address` (or an equivalent per-module helper) and outputs via `arr.flags.owndata is False and arr.base is not None`.

## Testing

Every program needs:

1. Rust unit tests and proptest properties in its crate.
2. Differential tests against the original program on the same inputs: the bundled example datasets in `vendor/<prog>` plus synthetic data from `aseis.testing`. State tolerances explicitly and justify them (e.g. single versus double precision). Python tests that need an original (a reference binary, the HypoDD examples, or the PyPI `pyocto` or `filterpicker` packages) live in `tests/oracle_tests/test_<prog>.py`, one file per program, marked with `shared.requires_reference(...)`; helpers stay in `tests/<prog>/`. Comparisons with ObsPy are not oracle tests: ObsPy is always installed, so they stay in `tests/<prog>/`.
3. Python tests in `tests/<prog>/`: the ObsPy API against synthetic truth, hypothesis-based fuzzing of the bindings (random shapes, NaN/inf, empty inputs; must raise `ValueError` or succeed, never crash), zero-copy checks, and thread-count determinism.
4. A cargo-fuzz crate in `fuzz/<prog>/` with targets for every parser and numeric entry point. Run each target for at least 5 minutes without a crash, and report the commands and the results.
5. Coverage: at least 90% line coverage for `crates/aseis-<prog>` (`cargo llvm-cov -p aseis-<prog>`) and for `src/aseis/<prog>` (`pytest --cov=src/aseis/<prog>`). Report the numbers.

## Commands

aseis needs Python 3.14 or newer. The conda env provides gfortran and cmake for the reference binaries only.

```bash
export PATH=~/mambaforge/envs/aseis/bin:$PATH          # gfortran, cmake (reference builds)
export ASEIS_BIN_DIR=/home/derrick/Gits/aseis/build/reference/aseis/bin   # reference binaries
export ASEIS_HYPODD_GOLDEN_DIR=/home/derrick/Gits/aseis/build/reference/golden/hypodd  # example pins, never committed
uv venv --python 3.14 .venv && VIRTUAL_ENV=$PWD/.venv uv pip install -e . pytest pytest-cov hypothesis
VIRTUAL_ENV=$PWD/.venv uv pip install pyocto==0.2.2 filterpicker==1.1.0 sourcespec==1.8 six   # the PyPI oracles (SourceSpec 1.8 imports six without requiring it)
cargo test -p aseis-<prog>
cargo clippy -p aseis-<prog> --all-targets -- -D warnings
cargo fmt --all --check
cargo llvm-cov -p aseis-<prog> --summary-only
.venv/bin/python -m pytest tests/<prog> --cov=src/aseis/<prog>
.venv/bin/python -m pytest tests --oracle                # with the oracle tests (needs ASEIS_BIN_DIR)
ASEIS_ORACLE=1 cargo test -p aseis-<prog> --release      # Rust differential tests: fail, not skip, on a missing oracle
ruff check src tests benchmarks && ruff format --check src tests benchmarks
cargo +nightly fuzz run --fuzz-dir fuzz/<prog> <target> -- -max_total_time=300
```

Optional test switches: `ASEIS_GOLDEN_EXACT=1` asserts exact golden digests (Linux x86_64 only), `ASEIS_SLOW_TESTS=1` runs the slow tests.

Every on/off switch (`ASEIS_ORACLE`, `ASEIS_SLOW_TESTS`, `ASEIS_GOLDEN_EXACT`, `ASEIS_GOLDEN_PRINT`, ...) follows one rule, in Rust (`aseis_core::env::flag`) and Python (`tests/shared.py::env_flag`): off when unset, empty, `0`, `false`, `no` or `off`; on for `1`, `true`, `yes` or `on` (case-insensitive); any other value fails the run. Read switches only through these helpers.

The oracle tests (`tests/oracle_tests/`) are skipped unless pytest runs with `--oracle` (`pytest tests --oracle`). With it they run, and a missing oracle fails the run with an error that names it and how to get it: a reference binary not in `ASEIS_BIN_DIR`, the HypoDD examples (`ASEIS_HYPODD_EXAMPLES`, else those of the HypoDD build next to `ASEIS_BIN_DIR`), or `pyocto==0.2.2`, `filterpicker==1.1.0` or `sourcespec==1.8` with `six` (which SourceSpec 1.8 imports without requiring it) not installed. The Rust differential tests in `crates/*/tests` skip a missing reference binary, and fail instead with `ASEIS_ORACLE=1`, the cargo counterpart of `--oracle`.

Tests must hold on Linux, macOS and Windows against an installed wheel (`.github/workflows/release.yaml` runs them with `src/` removed): no fixed CPU-time bounds (compare best-of-N ratios), skip POSIX-only checks (`resource`, `/proc`, fork) elsewhere, and never rely on hypothesis's example sequence for statistics (hypothesis mixes in constants from local modules).

Documentation: `docs/` (great-docs; needs Quarto 1.9.18 or newer). Build with `great-docs build`; `.github/workflows/docs.yaml` publishes it to GitHub Pages from main. Releases: set the version in `pyproject.toml` on main, then publish a GitHub release from main with the tag `v<that version>`; `release.yaml` checks the tag and commit, builds the wheels and publishes to PyPI through the `pypi` environment.

## Licensing

- HASH and Hypoinverse are US Government public domain works.
- GrowClust and NonLinLoc are GPL-3; the rewrites are derivative works under the repository's GPL-3.0-only license. Keep an attribution header naming the original authors in each crate's `lib.rs`.
- HypoDD carries no license, and its author asks that modified code not be redistributed. The HypoDD rewrite is therefore a clean-room implementation: do not read, download or translate HypoDD source code. Work from the published method (Waldhauser & Ellsworth, 2000, BSSA 90(6); Waldhauser, 2001, USGS Open-File Report 01-113 for file formats and parameters) and use the locally built `hypoDD`/`ph2dt` binaries only as black-box oracles.
