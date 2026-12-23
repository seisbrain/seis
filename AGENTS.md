# seis agent guide

seis is a complete earthquake seismology environment in Python: waveform processing, picking, association, location and relocation, focal mechanisms and magnitudes, on patches of waveforms, ObsPy objects, pandas tables or numpy arrays. Established programs are rewritten in Rust, exposed to Python through pyo3 with zero-copy numpy arrays, and wrapped in an ObsPy-level API.

The docstring of `seis` (`src/seis/__init__.py`) lists the public namespaces, by task.

`docs/programs.toml` is the one list of the programs: the package, crate, original and licence of each, what its results are compared with, its papers, its pages and its checks. `python scripts/programs.py` writes the lists of the docs from it (the sidebars, the licence table, the import aliases), and with `--check` it names what is out of date or missing anywhere else. The lint job and `tests/core/test_docs_programs.py` run the check. Keep no other list of the programs: read this one, or link to it.

A task namespace holds its program subpackages and the code they share (such as `seis.locate.catalog_differential_times`), never a dispatch function (`locate(method=...)`).

## Layout

- `crates/seis-core`: shared Rust code (geometry, moment tensors, neighbor search, deterministic RNG).
- `crates/seis-check`: the checks on user input, with one error (`CheckError`) and one message form, `<name>[<row>]: <rule>, got <value>`. It depends on thiserror only.
- `crates/seis-eikonal`: the first-arrival travel-time solvers on grids (Podvin-Lecomte and fast marching) that `seis-nonlinloc` and `seis-octo` use.
- `crates/seis-xml`: the XML reader, its errors and the conversions of text as Python makes them that `seis-stationxml` and `seis-quakeml` use.
- `crates/seis-testsupport`: helpers of the crates' tests: the on/off switches, golden pins, finding the original programs, scratch directories and thread counts.
- `crates/seis-<prog>`: the pure-Rust rewrite of one program. No Python types here. What dasrust computes too, a crate takes from its kernels on slices, one lane at a time and on seis's threads: `dasrust_core::kernels` (`design`, `detect`, `filter`, `level`, `spectral`, `sum`), at the revision that the root `Cargo.toml` pins. What two crates add to a kernel is in `seis-waveform` (`butterworth`, `level`).
- `crates/seis-py/src/<prog>.rs`: pyo3 bindings for one program, registered as `seis._seis.<prog>`. `common/mod.rs` is the reference example of the binding pattern.
- `src/seis/<task>/<prog>/` (`<task>` is `pick`, `associate`, `locate` or `source`): the ObsPy-level Python API of one program (ObsPy or pydantic catalogs, event tables or arrays in; the same kind out) calling `seis._seis.<prog>`. `src/seis/<task>/__init__.py` holds the code its programs share.
- `src/seis/core/`: shared Python: public modules users import (`tables`, `stations`, `select`, `velocity`, `traveltime`, `grid`, `proj`, `geo`, `times`) and private plumbing (`_lanes`, how functions take waveforms: the channels of patches, spools and streams as the bindings read them, one patch after the other, so that a patch that waits is computed once: `tests/core/test_waiting.py` lists every such function; `_params`, `_checks`, `_warn`, `_schema`, `_relative`, ...). Everything about ObsPy's event objects is in `_obspy`.
- `src/seis/examples/`: every example dataset: `load(name)` for the named ones, `make_synthetic`, `make_source` and `make_dvv_pair` for new ones.
- `src/seis/_patch/`: `seis.Patch`, `seis.Spool` and their conversions, thin classes with DASCore's names and semantics (DASCore and xarray are optional, and only `_convert.py` imports them) over `crates/seis-py/src/patch/`. What dasrust lacks is added there (DASDAE/dasrust), not here; what the bindings call of its unstable engine (`dasrust-core`) stays in `patch/engine.rs`.
- `src/seis/test/`: the self-test `test()` (`_selftest.py`: one check per program that needs no download, a few seconds in all, through the public API on the example data, against known truth) and test helpers (`assert_strings_moved`, `assert_runs_on_seis_pool`); no datasets.
- `src/seis/test/reference/<prog>/`: wrappers that run the original compiled programs as subprocesses. They are the oracles for differential tests and stay working.
- `tests/<prog>/`: Python tests. `tests/oracle_tests/test_<prog>.py`: the Python tests that compare with an original (see Testing). `fuzz/<prog>/`: a cargo-fuzz crate per program; its `Cargo.lock` is not committed.
- `src/seis/citations/`: `references.bib`, the one bibliography (the docs cite its keys; `docs/great-docs.yml` points at it), and the marks that say what each function, class or module cites, read by `seis.citations` and `seis citations`.
- `src/seis/_cli/`: the `seis` console script, one module per subcommand, registered in `COMMANDS`.
- `src/seis/benchmark/`: the benchmark harness against the originals, installed with seis (`seis benchmark`, `--help` for the options); `run` and `PROGRAMS` are public, the harness is private. `_programs/<name>.py` describes one comparison; a missing original is reported and seis is timed alone. `seis benchmark --out docs/benchmarks/data` regenerates the data the Benchmarks pages draw their graphs from (`docs/benchmarks/_plots.py`).
- `vendor/`: original sources, built only for testing by `scripts/build_reference.sh` into `build/reference/seis/bin`. Never shipped in wheels.

## Worktrees

Work in a git worktree, never by switching the branch of the main checkout (`$SEIS_ROOT`), and put every worktree in that checkout's `worktrees/` folder (gitignored), one folder per branch. Do not create worktrees in `.agents/worktrees/`, `.scratch/`, `/tmp` or next to the repository; those already in `.agents/worktrees/` stay there until their branches are merged.

```bash
cd $SEIS_ROOT && git fetch origin
git worktree add --no-track -b <branch> worktrees/<name> origin/main
git worktree remove worktrees/<name>                    # from the main checkout, once the branch is merged
```

## Adding a program

Work down this list. After step 1, `python scripts/programs.py --check` names what is still missing of the steps marked ✓.

1. **The list:** an entry in `docs/programs.toml` (its header explains the keys), then `python scripts/programs.py`. Run it again whenever the entry changes.
2. **The crate** (none for functions in numpy) `crates/seis-<prog>/` with its `PORTING.md`, and a `LICENSE-<ORIGINAL>` where the original's licence asks for one (named in `tests/core/test_licenses.py` too); the fuzz crate `fuzz/<prog>/` ✓; the crate's lines in `Cargo.toml` and `crates/seis-py/Cargo.toml` ✓.
3. **The binding** `crates/seis-py/src/<prog>.rs`, with its `mod` and `add_submodule` lines in `crates/seis-py/src/lib.rs` ✓.
4. **The package** `src/seis/<task>/<prog>/`; its name in `modules=` and in the docstring of `src/seis/<task>/__init__.py` ✓, and in the docstring of `src/seis/__init__.py` ✓; its papers in `src/seis/citations/references.bib` ✓; its check in `src/seis/test/_selftest.py` ✓.
5. **The tests** `tests/<prog>/` and `tests/oracle_tests/test_<prog>.py` ✓. A program that takes a catalog and returns one adds a row to `tests/core/test_program_contract.py`. An original the tests do not run yet is added to `tests/shared.py` and to the table in `docs/developers/00-tests.qmd`; one that is compiled also to `vendor/` or `cmake/`, `CMakeLists.txt` and `src/seis/test/reference/`.
6. **The docs:** the guide `docs/user_guide/<prog>.qmd` ✓, the about page `docs/about/<prog>.qmd` ✓, its functions in the reference of `docs/great-docs.yml` ✓, a card on the home page `docs/index.qmd` ✓ and, for a picker, associator, locator or source program, a row of "Which program?" in `docs/user_guide/workflow.qmd` ✓. One that takes a velocity model adds a row to "Velocity models by program" in `docs/user_guide/basics.qmd`; a new kind of quantity goes in `docs/about/conventions.qmd` first.
7. **A benchmark**, if there is something to compare: `src/seis/benchmark/_programs/<prog>.py` and its name in `PROGRAMS` ✓, and its small size in `tests/benchmark/test_benchmark_programs.py`.
8. **The changelog:** `changelog.d/<name>.md`.

## Rules for program work

- Before writing a helper, look for it in `crates/seis-core`, `src/seis/core/` and dasrust. What a second program needs moves there from the first, in a change that keeps the first one's results; it is never copied.
- Do not commit, push, or add AI attribution anywhere.
- Port the algorithm, not the accidents. Use f64 throughout. Where the rewrite deliberately differs from the original (bug fixes, NaN guards, removed fixed array limits, different RNG), record each difference in `crates/seis-<prog>/PORTING.md` with the original location (file and routine), the reason, and the test that demonstrates it. Everything else must match the original within stated tolerances.
- Write a function in Rust when its work grows faster than its input (pairs of events, grid searches), when each step depends on the one before, when it is repeated many times (bootstraps, windows), when it decodes bytes, or when another crate needs it. Otherwise write it in numpy, in a private module of its namespace, with the checks of `seis.core._checks`, tests against known truth and, where one exists, an oracle. Such a function has no crate, binding, `PORTING.md` or fuzz target; its about page says where it differs from the papers.
- Remove fixed array limits; validate inputs and return typed errors (`thiserror`) instead of panicking. Never panic across the FFI boundary on user input.
- Parallelize with rayon where it pays (independent events, grid searches, bootstrap). Results must be identical for any thread count: derive random streams from `seis_core::rng::Rng::for_stream(seed, stream_id)` per independent unit, never from a shared generator. Test `RAYON_NUM_THREADS=1` against the default.
- Prefer pure-Rust dependencies (e.g. `faer` or `nalgebra` for linear algebra) so wheels need no system libraries.
- Mark every new function, class or module that implements a published method or program with what its users should cite: `@cite("key", ...)` (`from seis.citations import cite`) on a function or class, `__cite__ = ("key", ...)` in a package's `__init__.py` for everything in it (each program package carries its program's papers). Where a keyword chooses between methods, the function carries the papers of all of them. Mark only what has something to cite. Each key is an entry of `src/seis/citations/references.bib`, complete, with a DOI checked at doi.org where one exists; `tests/citations/` checks the keys.
- No coverage exclusions (`# pragma: no cover`, `#[coverage(off)]`). Use `assert!`/`debug_assert!` for internal invariants that cannot be reached.
- Every command-line tool is a subcommand of `seis`; no other console scripts and no `python -m` entry points besides `python -m seis` (the same command line).
- Docstrings are numpydoc with Markdown: a one-line summary, then `Parameters`, `Returns` and the other numpydoc sections, code in backticks and examples in ```` ```python ```` fences. No reST field lists (`:param x:`), Sphinx roles (`:func:`), directives or `::` blocks: great-docs prints them as raw text. A code span naming a documented object (`` `seis.core.velocity.layered_model()` ``) links to it. `tests/core/test_docstrings.py` checks the API reference.

## ObsPy at the boundary

seis handles events and stations without ObsPy: reading and writing QuakeML and tables, and every location, association and HASH program on event tables. ObsPy is imported only where an ObsPy object comes in or goes out.

- No module imports ObsPy at its top, except the boundary module `seis.core._obspy` (`tests/core/test_without_obspy.py`), the benchmarks and `seis.test.reference`.
- A function that makes ObsPy objects imports ObsPy or `_obspy` inside itself. Names for annotations are imported under `if TYPE_CHECKING:`.
- Ask whether a value is ObsPy's with `seis.core._keys.is_obspy(obj, "Catalog")`, `is_event` or `is_inventory`, which import nothing, never with `isinstance` of an imported class.
- Inside seis, times are `datetime64`, integer nanoseconds or `seis.core.times.ExactTime`, not `UTCDateTime`.

## Program API conventions

Every program package has the same shape and the same names. A new program copies it; a deviation needs a reason in the program's docs.

**The programs move to a simpler API one by one.** Those that have it are the rows of `PROGRAMS` in `tests/core/test_api.py`, which checks its rules; `seis.locate.growclust` is the pattern to copy. A new program starts with it. In the table below, *before* marks what holds only for the programs that are not in that list yet.

- One function for a task. It takes a catalog, or whatever its natural input is, and gives the same kind back. No public `<verb>_tables` or `<verb>_arrays`: tests of the arithmetic call the binding or a private function.
- About ten options, with their real defaults in the signature. `None` only where "not given" means something. An option has the same name in every program: a new name needs a line in `OPTIONS` of `tests/core/test_api.py` and, where programs share it, in the conventions page.
- Everything that is rarely changed goes in `settings={...}`, by the original's own names, in SI units. The package's one flat `SETTINGS` has the names and defaults (of two functions with settings, each checks its own part), `seis.core._params.check_settings` refuses a wrong name and a setting the run cannot use, and the guide ends with a table of them.
- The binding takes the options and the settings by these same names, so Python has no list that translates them.
- The original's errors, where a comparison needs them, are in a sub-module `legacy`, whose functions have the same names and signatures, not in an option.
- No former name is remembered: a removed keyword is a plain `TypeError`, and the changelog says what to write.
- What no public call reaches is deleted, in Python and in Rust, but for what the comparison with the original needs.

`docs/about/conventions.qmd` is normative for every public interface (units, positions, angles, components and polarity, moment tensors, times, signs, uncertainties, names, the data model), except modules named `compat`, which follow their original's conventions and say so in their docstring, and `seis.test.reference`. A change to a convention changes that page first, then the code; code that disagrees with it is a bug. `tests/test_conventions.py` checks what can be checked mechanically (no unit suffixes in parameter, `DEFAULTS`, public or column names; physical quantities documented with their units; `compat` docstrings); the rest is for review.

| Concept | Rule | Examples |
|---|---|---|
| Files | `__init__.py` re-exports only; `_catalog.py` (private) collects inputs from event tables and builds result rows; `core.py` holds the public functions and `SETTINGS` (*before*: `DEFAULTS`, `STATUS` and `LIMITS`); `io.py` reads and writes the original's files, exposed as the package's `io` (its readers and writers are not re-exported) | `seis.locate.hypodd.io` |
| Layers | *Before:* `<verb>` takes anything `seis.core.tables.to_tables` reads (ObsPy, pydantic, `EventTables`) and returns the input's kind (a non-catalog input, such as PyOcto's pick table, gives `EventTables`), but a statistic of a whole catalog or group is returned as a float or a dict of single values; `seis.core.tables.to_catalog`, `to_pydantic` and `to_tables` convert between kinds; `<verb>_tables` takes and returns DataFrames, only where the natural input is a table that is not a catalog (differential times, a pick table); `<verb>_arrays` takes numpy arrays and returns a dict of arrays, no pandas: numbers as numpy arrays, text as pyarrow string arrays (the docstring says how to convert them) | `focal_mechanisms` / `focal_mechanisms_arrays`; `associate` / `associate_tables` / `associate_arrays`; `filterpicker` / `filterpicker_arrays` |
| Immutability | new APIs return new objects; object arrays are read-only. No function changes its input (catalogs, tables, DataFrames, arrays, inventories, traces) and there is no `inplace=`; a patch never changes (`patch.update(data=x)` gives one of other samples, `patch.update_attrs(data_units=...)` of other attrs; codes and times are coordinates, not attrs). An ObsPy catalog seis returns is an ordinary one that shares nothing with the input: build outputs with `seis.core.tables.output_results` | `band = patch.pass_filter(time=(1.0, 10.0))`; `patch = patch.update(data=2 * patch.data)` |
| Raw results | *before*, only `<verb>_arrays` returns raw arrays (diagnostics, pdf or bootstrap samples); no keyword changes a function's return type (no `output=`, no `return_arrays=`): a different result is a different function | `seis.locate.nonlinloc.locate_arrays(..., keep_scatter=True)` |
| Keywords | *before:* flat, keyword-only, default `None` (the binding fills the Rust default, exported read-only as `DEFAULTS`); the catch-all is `**params`; no `config=` dicts | `n_trials=None`, `DEFAULTS["n_trials"]` |
| Gathering keywords | *before:* `DEFAULTS.collect(locals(), names)` (`seis.core._params`), not hand-written dicts | |
| Positional inputs | `catalog`, `stations` (anything `seis.core.stations` reads), `velocity_model`, then program data (`differential_times`, `picks`) | `associate(picks, stations, velocity_model)` |
| Velocity models | `velocity_model`: 1D, a `pandas.DataFrame` with a row per constant layer (`depth`, `vp`, `vs`, optionally `density` (kg/m³), `qp` and `qs`, `seis.core.velocity.layered_model`) or, where supported, 3D, a `seis.Spool` of the grids `vp` and `vs` (dims `x`, `y`, `depth`, `seis.core.velocity.velocity_grid`) (NonLinLoc takes one; GrowClust takes travel-time grids of one through `grids=`). 1D-only programs (HASH, Hypoinverse, HypoDD) raise `ValueError("<program> supports 1D velocity models only; ...")` naming the alternative (`seis.core.velocity.require_1d`); a program checks a model at its boundary with `check_layered_model` or `check_velocity_model` and works on the table that returns, a copy; `seis.core.velocity._checked_1d` reads, refuses and checks in one call for a 1D-only program. Every `velocity_model` (HASH's `velocity_models`, Hypoinverse's `s_velocity_model`) also takes a file path: the program resolves it once at its boundary with `seis.io.as_velocity_model(value, program=..., only_1d=...)`, which passes a model through as the same object and reads a path with `seis.io.read_velocity_model`. Velocities that change linearly with depth become layers in `seis.core.velocity.layered_model_from_profile` alone, which refuses them without `gradient_step` | `velocity.layered_model([0.0, 4.0], [5.0, 6.0], [2.9, 3.5])`; `hypo.locate(cat, inv, "model.csv")` |
| Units | SI base units everywhere in the public API: m, s, m/s, kg/m³, N·m, J, Pa, Hz. This covers keywords, `settings` and `DEFAULTS`, catalogs and event tables, `*_tables` and `*_arrays` inputs and outputs, velocity models (depth m below sea level, vp/vs m/s), grids and projections (x, y, depth m), the results of every file reader and the inputs of every writer. Angles stay degrees (latitude, longitude, strike/dip/rake, takeoff from the downward vertical, azimuth clockwise from north), as does QuakeML's epicentral `distance`; times are `UTCDateTime`/`datetime64` in catalogs and tables, float seconds in arrays. No unit suffixes: the convention fixes them. Rust crates may keep a program's own units internally; the binding converts at the boundary, in one place per quantity, and file text stays in its format's units. Each docstring states the unit. | `max_station_distance=120000.0` (m), not `max_station_distance_km=120`; `datum`, not `datum_km`; `layered_model([0.0, 4000.0], [5000.0, 6000.0], [2900.0, 3500.0])` |
| Original names | A keyword with no cross-program concept keeps the original program's name, lower-case, as every name in `settings` does | Hypoinverse `dxfix`, GrowClust `settings={"distmax": 5000.0}` |
| Legacy switches | *before:* `legacy_<original>: bool = None` (default off) reproduces the original where the rewrite fixes a bug | `legacy_hash_v12`, `legacy_hypoinverse141`, `legacy_obspy` |
| Status codes | `STATUS`: code to meaning of the `status` column of the main per-event result (0 is success); other code columns `<KIND>_STATUS` | `seis.source.hash.STATUS`, `seis.locate.hypodd.CLUSTER_STATUS` |
| Limits | *before:* `LIMITS`: a read-only mapping of `max_<thing>` sizes a call refuses beyond, separate from `DEFAULTS` | `seis.locate.hypodd.LIMITS["max_events"]` |
| Warnings | programs define no warning or exception classes: they live in `seis.warnings` (under one of its groups: skipped, failed, adjusted, quality) and `seis.exceptions`, and no other namespace re-exports them; one aggregated warning per call for each reason, emitted with `seis.core._warn.warn_events(...)`; `tests/test_conventions.py` checks the classes | `seis.warnings.EventSkippedWarning` |
| Bad parameters | unknown keyword: `TypeError` (*before*, `seis.core._params.reject_unknown`, which names the replacement of a keyword of the original program); unknown name in `settings`: `ValueError` with the right names; bad value: `ValueError("<name>[<row>]: <rule>, got <value>")` (the row only where one row of a column is wrong), as `seis-check` and `seis.core._checks` write it; checked before any catalog work through the binding's `check_params(**params)` | |
| Binding | `crates/seis-py/src/<prog>.rs`: one `common::settings!` list (gives `apply`, `dump` and `DEFAULTS`), `check_params`, inputs read through `common::Table` or views, outputs through `common::Columns`/`columns!`, work in `common::detach` | `hash.rs` |
| I/O | in `seis.<task>.<prog>.io`. Readers: `read_<file>(path=None, *, text=None)`, `path` anything `seis.io` reads (a path, bytes or a file object), exactly one of `path` and `text=` (else `ValueError`), through `seis.io._source` (`open_source`, `source_text`); other arguments keyword-only. `read_<file>` returns the file as written (raw: its columns and codes, in SI units, except `nll.io.read_control`, a syntax tree of the file for `write_control` in its km; the summary says "as written"); `read_inputs` (a run's files) and `read_<file>_inputs` (one file) return the inputs of the program's functions (analysis-ready). Writers: `write_<file>(<data>..., path)`, data first, `path` last, a path (written atomically by `seis.io._source.write_text`/`write_bytes`) or a binary file object, returning None; no public `format_*`/`parse_*`. A file of several files (`hdd.io.read_inputs`) or a binary file (`nll.io.read_scatter`) takes no `text=`. `seis.io` keeps only format-independent readers and writers; a program's files stay registered with its kind readers from the program's `io` module | `hypo.io.read_crh("gey.crh")`, `hypo.io.read_crh(text=crh)`, `hdd.io.write_dt_cc(dt, "dt.cc")`, `nll.io.read_control_inputs("nlloc.in")` |

## Documentation structure

The docs in `docs/` follow [Diátaxis](https://diataxis.fr): each page is one kind, and each kind of content has one place. The navbar reads User Guide, About, Case Studies, Development, Benchmarks, API Reference: each entry of `sections:` in `docs/great-docs.yml` names the item it follows (`navbar_after`), so they are listed in that order. A section's navbar link opens its first page in file order, so its landing page carries a `00-` prefix (`about/00-seis.qmd`, `developers/00-tests.qmd`), which Great Docs strips from the published name; sidebars and links use the plain name. `docs/great-docs.yml` has the user guide's sidebar (`user_guide:`) and the About section's, both by task in the order of `docs/programs.toml`, which their program pages are written from, and the API reference's sections, in about the same order. The Development section (`docs/developers/`) is for contributors: running the tests, building and the layout, and the conventions of this file in short (it links here rather than repeating it).

The Case Studies section (`docs/case_studies/`) embeds the studies of the case-studies site (https://seisbrain.github.io/seis_studies/, repository `seisbrain/seis_studies`). Its pages are generated from `docs/case_studies/_studies.json`, a committed copy of that site's `studies.json`: refresh both with `python docs/case_studies/_refresh.py`, never edit them by hand (`tests/core/test_case_studies.py` checks they match). Refresh only after a new study's site has deployed; a refresh that would remove a study's page stops unless given `--prune`. `docs/assets/case-studies.html` sizes each frame, passes the theme to it, and connects the study's anchors to the page's address.

| Kind | Where | What goes there |
|---|---|---|
| Tutorial | `docs/user_guide/workflow.qmd` (Get started, with `installation.qmd`, `basics.qmd` and the how-to `check_picks.qmd`) | One learning path on the example data: picks → association → location → relocation → mechanisms. Links to the guides for more; no option lists, no background. |
| How-to guides | `docs/user_guide/<prog>.qmd`, `io.qmd` | Task by task ("Locate a catalog", "Read Hypoinverse files"): short runnable examples, a table of the few options users change, then a link to the API reference for the rest, or for a program with `settings` a table of them at the end. Only what a user needs to act correctly; a behaviour that users of the original would trip over gets one line (or a row of a short "Coming from <original>" table) and a link to the about-note. |
| Reference | API reference (generated from docstrings, sections in `great-docs.yml`), `docs/user_guide/basics.qmd` (Key concepts: inputs, units, names, import aliases; in Get started) | Every parameter, return value and unit, in the docstring. Guides link here instead of repeating parameters. |
| Explanation | the About section, `docs/about/<prog>.qmd` ("About <Program>"), with `docs/about/00-seis.qmd` (published as `about/seis.html`) first (how seis is made, validation and limits, licences) | What the program is based on (authors, papers, versions), how the rewrite was made (from the original, or clean-room for HypoDD), validation (oracles, tolerances, example comparisons), differences from the original with a link to `crates/seis-<prog>/PORTING.md`, the original's control names, performance, licence and attribution, limits. |

Never put porting, Rust/pyo3 or speed details, oracle comparisons, tolerances, Fortran/C quirks, file-format history or licences in a guide or the tutorial: they go in the program's about-note. A docstring's summary says what the function does; provenance goes in its `Notes` section or the about-note. [Adding a program](#adding-a-program) lists the pages a new program needs; guides link to their note as `../about/<prog>.qmd`, notes to their guide as `../user-guide/<prog>.qmd`. Guides stay short: prefer a code example to a paragraph and a table to a list of caveats. `docs/index.qmd` is task-first, with one line on what seis is.

## Imports in docs and examples

Docs (`docs/**/*.qmd`, `README.md`), docstring examples and example scripts import every seis module the same way, with the same alias everywhere, and call through it (`hypo.locate(...)`), never `from seis.<program> import <function>` or `seis.<program>.<function>(...)`. Prose that names a module or function keeps the full name (`seis.locate.hypoinverse.locate`). Library code and tests may import as they need.

Setup that a reader needs to run the next visible block (example data, files) goes in a folded cell (`#| code-fold: true` with a `#| code-summary:` such as "Setup: example data"), never in a hidden one (`#| echo: false`): folded cells are visible, so they follow these import rules. Where an example needs files, link them for download (`docs/user_guide/data/<program>/`, copied into the built site) or write them in a folded cell. Only build plumbing (changing into a data directory) and pure plotting or styling may be hidden.

The table of the imports is in [Key concepts](docs/user_guide/basics.qmd) (Import aliases); a new program's alias is in its entry of `docs/programs.toml`, which that table is written from. A program's readers and writers go through its alias (`grow.io.read_evlist_inputs(...)`). `import obspy`, then `obspy.UTCDateTime(...)`; import directly only what has no top-level name (`from obspy.imaging.beachball import beach`). numpy, pandas and matplotlib.pyplot are `np`, `pd` and `plt`.

An alias is the module's own name, except the short names of the programs and of `seis.waveform` (`hypo`, `nll`, `grow`, `hdd`, `octo`, `wf`), `sio`, so that `seis.io` never shadows the standard library's `io`, and `sw` and `se` (`seis.warnings` and `seis.exceptions`), which examples use beside the standard library's `warnings`. Module names shadow common names, so pages avoid the clashes: name no variable after an alias or an imported core submodule (`for p in event.picks`, `inv = seis.read_inventory(...)`, never `pick` or `inventory`); where a page also uses the SeisBench package, import its parts by name (`import seisbench.models as sbm`), so that `seisbench` is seis's module; the builtin `hash` is shadowed where `seis.source.hash` is imported, which is accepted. (Existing PyOcto scripts run unchanged with `import seis.associate.octo.compat as pyocto`, PyOcto's interface in its km; seis's own docs use `octo`, which is SI only.)

## Bindings and zero copy

- Take arrays as `PyReadonlyArray1/2<T>` and use `.as_array()` views; do not convert to `Vec` on the way in.
- Return arrays by moving owned `Vec`/`ndarray::Array` into numpy with `into_pyarray` (no copy). Return a dict or tuple of arrays for tabular results.
- Release the GIL around all work that scales with the input, parsing and formatting included: `common::detach(py, || ...)` for anything that reaches rayon (it runs on seis's own pool), `py.detach(|| ...)` only for serial work (rayon inside it would start rayon's global pool). Nothing inside touches Python.
- Validate lengths, shapes and values and raise `ValueError` with a clear message.
- Python tests must prove zero copy: inputs via `seis._seis.common._data_address` (or an equivalent per-module helper) and outputs via `arr.flags.owndata is False and arr.base is not None`.

## Testing

Every program needs:

1. Rust unit tests and proptest properties in its crate.
2. Differential tests against the original program on the same inputs: the bundled example datasets in `vendor/<prog>` plus synthetic data from `seis.examples`. State tolerances explicitly and justify them (e.g. single versus double precision). Python tests that need an original (a reference binary, the HypoDD examples, or the PyPI `pyocto` or `filterpicker` packages) live in `tests/oracle_tests/test_<prog>.py`, one file per program, marked with `shared.requires_reference(...)`; helpers stay in `tests/<prog>/`. Comparisons with ObsPy are not oracle tests: ObsPy is always installed, so they stay in `tests/<prog>/`.
3. Python tests in `tests/<prog>/`: the ObsPy API against synthetic truth, hypothesis-based fuzzing of the bindings (random shapes, NaN/inf, empty inputs; must raise `ValueError` or succeed, never crash), zero-copy checks, and thread-count determinism.
4. A cargo-fuzz crate in `fuzz/<prog>/` with targets for every parser and numeric entry point. Run each target for at least 5 minutes without a crash, and report the commands and the results.
5. Coverage: at least 90% line coverage for `crates/seis-<prog>` (`cargo llvm-cov -p seis-<prog>`) and for `src/seis/<prog>` (`pytest --cov=src/seis/<prog>`). Report the numbers.

## Commands

seis needs Python 3.14 or newer. gfortran and cmake, from a conda environment for example, are for the reference binaries only.

```bash
# gfortran and cmake must be on PATH for the reference builds; SEIS_ROOT is the main checkout, whose build/ the worktrees use
export SEIS_BIN_DIR=$SEIS_ROOT/build/reference/seis/bin  # reference binaries
export SEIS_HYPODD_GOLDEN_DIR=$SEIS_ROOT/build/reference/golden/hypodd  # example pins, never committed
uv venv --python 3.14 .venv && VIRTUAL_ENV=$PWD/.venv uv pip install -e ".[test,io]"
# the originals that the oracle tests run: docs/developers/00-tests.qmd
VIRTUAL_ENV=$PWD/.venv uv pip install --group obsplus       # optional: the tests of obsplus's catalogs and tables
VIRTUAL_ENV=$PWD/.venv uv pip install --group dascore       # optional: the comparisons of seis.Patch with DASCore
cargo test -p seis-<prog>
cargo clippy -p seis-<prog> --all-targets -- -D warnings
cargo fmt --all --check
cargo llvm-cov -p seis-<prog> --summary-only
.venv/bin/python -m pytest tests/<prog> --cov=src/seis/<prog>
.venv/bin/python -m pytest tests --oracle                # with the oracle tests (needs SEIS_BIN_DIR)
SEIS_ORACLE=1 cargo test -p seis-<prog> --release      # Rust differential tests: fail, not skip, on a missing oracle
ruff check src tests docs/benchmarks docs/case_studies && ruff format --check src tests docs/benchmarks docs/case_studies
seis test                                               # the self-test of the installation
seis benchmark --quick --program hash                   # benchmarks (originals optional)
python scripts/programs.py --check                      # every list of the programs agrees with docs/programs.toml
cargo +nightly fuzz run --fuzz-dir fuzz/<prog> <target> -- -max_total_time=300
```

Optional test switches: `SEIS_GOLDEN_EXACT=1` asserts exact golden digests (Linux x86_64 only), `SEIS_SLOW_TESTS=1` runs the slow tests.

Every on/off switch (`SEIS_ORACLE`, `SEIS_SLOW_TESTS`, `SEIS_GOLDEN_EXACT`, `SEIS_GOLDEN_PRINT`, ...) follows one rule, in Rust (`seis_testsupport::env::flag`) and Python (`tests/shared.py::env_flag`): off when unset, empty, `0`, `false`, `no` or `off`; on for `1`, `true`, `yes` or `on` (case-insensitive); any other value fails the run. Read switches only through these helpers.

The oracle tests (`tests/oracle_tests/`) are skipped unless pytest runs with `--oracle` (`pytest tests --oracle`). With it they run, and a missing oracle fails the run with an error that names it and how to get it. [Running the tests](docs/developers/00-tests.qmd) lists the originals and how to get each. The Rust differential tests in `crates/*/tests` skip a missing reference binary, and fail instead with `SEIS_ORACLE=1`, the cargo counterpart of `--oracle`.

Tests must hold on Linux, macOS and Windows against an installed wheel (`.github/workflows/release.yaml` runs them with `src/` removed): no fixed CPU-time bounds (compare best-of-N ratios), skip POSIX-only checks (`resource`, `/proc`, fork) elsewhere, and never rely on hypothesis's example sequence for statistics (hypothesis mixes in constants from local modules).

Documentation: `docs/` (great-docs; needs Quarto 1.9.18 or newer). Build with `great-docs build`; `.github/workflows/docs.yaml` publishes it to GitHub Pages from main. Releases: set the version in `pyproject.toml` on main, then publish a GitHub release from main with the tag `v<that version>`; `release.yaml` checks the tag and commit, builds the wheels and publishes to PyPI through the `pypi` environment.

## Licensing

- HASH and Hypoinverse are US Government public domain works.
- GrowClust and NonLinLoc are GPL-3; the rewrites are derivative works under the repository's GPL-3.0-only license. Keep an attribution header naming the original authors in each crate's `lib.rs`.
- ISOLA-BaBoo 2024 (Zahradník & Sokos) is CC BY 4.0. Port only from that Zenodo release (doi:10.5281/zenodo.16745285); code found only in other releases or in GitHub repositories of ISOLA is unlicensed and is not opened. The routines of other authors bundled with it (Numerical Recipes, Harwell, XAPIIR, FPFIT, Šílený's, Reasenberg's, `fcoolr`, `pl2pt`, Lawson–Hanson NNLS) are never read or ported, nor the bundled Fortran of BayesISOLA, Gisola or scisola. Attribution: `crates/seis-isola/LICENSE-ISOLA` and the header of its `lib.rs`.
- HypoDD carries no license, and its author asks that modified code not be redistributed. The HypoDD rewrite is therefore a clean-room implementation: do not read, download or translate HypoDD source code. Work from the published method (Waldhauser & Ellsworth, 2000, BSSA 90(6); Waldhauser, 2001, USGS Open-File Report 01-113 for file formats and parameters) and use the locally built `hypoDD`/`ph2dt` binaries only as black-box oracles.
- CLUSTER2000 (Reasenberg's declustering, USGS) states no licence. The link method of `seis.catalog` is written from publications and from the program's results on made-up catalogs: do not read, port or redistribute its source, nor the copy of Reasenberg's routines bundled with ISOLA. `scripts/build_reference.sh` downloads and builds it.
- VELEST (Kissling and others, ETH Zurich) states no licence. `seis.locate.invert_velocity_model` is written from publications; VELEST's user's guide may be read, but do not read, port or redistribute its source, nor the copies and translations of it on GitHub. `scripts/build_reference.sh` downloads and builds it.
