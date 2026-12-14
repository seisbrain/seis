//! Golden results: the full output of `ph2dt` (every table and the
//! statistics) and the full `Relocation` of `relocate` (every event,
//! cluster, station, residual and iteration column and the selection
//! counts) on fixed synthetic catalogs and on the HypoDD examples. The
//! differential tests only bound the results; these pin them.
//!
//! Each case is checked three ways (PORTING.md, "Golden results"):
//!
//! - one thread gives the same as four, bit for bit (always). The LSQR
//!   case has more than two chunks of `solver::NORM_CHUNK` rows, so this
//!   also checks that the chunked products and norms do not depend on the
//!   thread count;
//! - tolerance pins, from gzip-compressed fixtures (always): every value
//!   of every column, element by element, read from the result's `Debug`
//!   text. Integers, text and flags match exactly, NaN matches NaN, and
//!   floats match within [`tolerance`]. The synthetic cases' fixtures are
//!   in `tests/data/golden/`. The example cases' are not in the repository
//!   (the HypoDD examples carry no licence, and the pins hold their
//!   events, stations and differential times): they are read from
//!   ``ASEIS_HYPODD_GOLDEN_DIR``, else `build/reference/golden/hypodd/` of
//!   the workspace (ignored by git), and written there by
//!   ``ASEIS_GOLDEN_PRINT``. When they are missing, a note says the
//!   example pins were skipped (with ``ASEIS_REQUIRE_REFERENCE`` it is an
//!   error instead: the examples are there, so their pins must be too): the example cases then check only that
//!   one thread gives the same as four (their digests are compared, but a
//!   mismatch fails only with ``ASEIS_GOLDEN_EXACT``), and the oracle
//!   tests cover the examples at their tolerances. What only the examples
//!   reached before (cross-correlation data, dt.cc parsing, ph2dt
//!   outliers) is pinned by the synthetic case of
//!   [`cross_correlation_cases`], so it is pinned without the examples;
//! - exact digests [`GOLDEN`] of the `Debug` text of each result (which
//!   prints every f64 so that it reads back to the same bits) and of the
//!   dt.ct text that ph2dt's output is written as, only when
//!   ``ASEIS_GOLDEN_EXACT`` is on (set, not empty, not ``0``) on linux
//!   x86-64; otherwise a mismatch prints a note. Other math libraries (or
//!   glibc's non-FMA code path) change the last bits of some results.
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! ``ASEIS_GOLDEN_EXACT=1`` on linux x86-64; without it the pins prove the
//! results stayed within [`tolerance`].
//!
//! A change meant to alter results must update both: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test --release -p aseis-hypodd --test golden -- --nocapture --test-threads 1
//! ```
//!
//! (on by the same rule as ``ASEIS_GOLDEN_EXACT``; with
//! `ASEIS_HYPODD_EXAMPLES` set for the example cases), which rewrites the
//! fixtures and prints [`GOLDEN`] (replace it with the printed table),
//! stating in the change why the results moved. The digests were generated
//! at commit ac3e9ab; the relocation digests differ from commit 719f555
//! only through the chunked LSQR norm (PORTING.md, *Vector norms in
//! LSQR*), and the ph2dt digests are the same as there. The fixtures were
//! written by this file at commit cf4edaf (copied into its `tests/`) and
//! are the same bytes after the migration onto the shared core. The
//! committed digests are 64-bit hashes, not data.

mod common;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use aseis_hypodd::control::{parse_hypodd_inp, parse_ph2dt_inp};
use aseis_hypodd::io::{
    format_dt_cc, format_dt_ct, parse_dt_cc, parse_dt_ct, parse_events, parse_phase,
    parse_stations, read_file,
};
use aseis_hypodd::solver::NORM_CHUNK;
use aseis_hypodd::synthetic::{Synthetic, SyntheticConfig, generate};
use aseis_hypodd::{
    Col, CrossDt, DataTypes, HypoddConfig, IterationSet, Ph2dtConfig, Ph2dtResult, Phase,
    Relocation, Solver, ph2dt, relocate,
};
use common::examples;
use flate2::Compression;
use flate2::read::GzDecoder;

/// (case, digest).
const GOLDEN: &[(&str, u64)] = &[
    ("example1 dt.ct", 0x6451e76aa4b14b8c),
    ("example2 dt.ct", 0x6c459aede3da6bbd),
    ("example1 svd", 0x515664f579e8e048),
    ("example1 lsqr", 0x8cf7d229e479b550),
    ("synthetic 40 ph2dt", 0x21d5c9a5f307f220),
    ("synthetic 40 dt.ct", 0xfb06ae4bc94185ee),
    ("synthetic 40 svd", 0xf7369c875c03935f),
    ("synthetic 150 ph2dt", 0x0dfc93af78b6abbc),
    ("synthetic 150 dt.ct", 0x1bff853568b31198),
    ("synthetic 150 lsqr", 0xfee3e897315a1bcd),
    ("synthetic 50 ph2dt", 0x343b7eab6f6c4d8b),
    ("synthetic 50 dt.ct", 0x99acab2cca2be4c0),
    ("synthetic 50 dt.cc", 0x36c769a8c13ef0a6),
    ("synthetic 50 both", 0x6399816b74b348f2),
];

/// FNV-1a, a fixed hash with no dependency.
fn fnv(text: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in text.as_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Whether environment variable `name` is on: set, not empty and not "0".
fn flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Whether exact digests are asserted: ``ASEIS_GOLDEN_EXACT`` is on
/// ([`flag`]) on linux x86-64, the platform they were made on. Set
/// elsewhere, it is ignored with a note.
fn exact_golden() -> bool {
    let on = flag("ASEIS_GOLDEN_EXACT");
    let platform = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    if on && !platform {
        note("exact check skipped on this platform");
    }
    on && platform
}

/// Write `message` as a note straight to stderr (the test harness
/// captures eprintln! of a test that passes).
fn note(message: &str) {
    let line = format!("note: {message}\n");
    std::io::stderr().write_all(line.as_bytes()).unwrap();
}

/// The digest `d` of `case` against [`GOLDEN`]: asserted with
/// [`exact_golden`], else a mismatch is a note. Printed with
/// ``ASEIS_GOLDEN_PRINT``.
fn check_digest(case: &str, d: u64) {
    if flag("ASEIS_GOLDEN_PRINT") {
        println!("    (\"{case}\", 0x{d:016x}),");
    }
    let want = GOLDEN
        .iter()
        .find(|(c, _)| *c == case)
        .unwrap_or_else(|| panic!("no golden digest for {case}"))
        .1;
    if d != want {
        let message = format!("{case}: exact digest 0x{d:016x} differs from 0x{want:016x}");
        assert!(!exact_golden(), "{message}");
        note(&message);
    }
}

/// Absolute tolerance of a pinned float `want`: 1e-7 plus two units in
/// the last place of its size (4.5e-16 of it), which covers an origin time
/// near 1.6e9 s (one ulp is 2.4e-7 s) that a last-bit difference of its
/// offset rounds the other way. The largest change measured with other
/// math libraries is far below it (PORTING.md, "Golden results"). A change
/// of 1e-6 exceeds it: [`outputs_match_golden_results`] checks that every
/// tolerance is below 1e-6.
fn tolerance(want: f64) -> f64 {
    1e-7 + 4.5e-16 * want.abs()
}

/// The column name of a value: the field names of the enclosing values
/// and its own, joined by dots.
fn column_path(stack: &[Option<String>], field: &Option<String>) -> String {
    let names: Vec<&str> = stack
        .iter()
        .flatten()
        .chain(field.iter())
        .map(String::as_str)
        .collect();
    names.join(".")
}

/// One value of a result's `Debug` text.
#[derive(Clone, Debug, PartialEq)]
enum Value {
    /// A float: its text has a `.`, an exponent, `NaN` or `inf`.
    Float(f64),
    /// Anything else (integers, text, enum variants, flags), compared as
    /// text.
    Exact(String),
}

impl Value {
    fn of(token: &str) -> Self {
        let float_like = token.contains(['.', 'e', 'E']) || matches!(token, "NaN" | "inf" | "-inf");
        match token.parse::<f64>() {
            Ok(x) if float_like && !token.starts_with('"') => Value::Float(x),
            _ => Value::Exact(token.to_string()),
        }
    }

    fn text(&self) -> String {
        match self {
            Value::Float(x) => format!("{x:?}"),
            Value::Exact(s) => s.clone(),
        }
    }

    /// Whether `self` (computed) matches `want` (pinned).
    fn matches(&self, want: &Value) -> bool {
        match (self, want) {
            (Value::Float(g), Value::Float(w)) => {
                (g.is_nan() && w.is_nan()) || g == w || (g - w).abs() <= tolerance(*w)
            }
            (a, b) => a == b,
        }
    }
}

/// The pins of a result: every value of its `Debug` text, in columns named
/// by their field path (`events.lat`), in the order printed.
#[derive(Clone, Debug, Default, PartialEq)]
struct Pins {
    columns: Vec<(String, Vec<Value>)>,
}

impl Pins {
    /// The pins of `result`, from its `Debug` text: fields are named
    /// `name:`, nested values are in `{}`, `[]` or `()`, and values are
    /// numbers, identifiers or quoted strings.
    fn of<T: std::fmt::Debug>(result: &T) -> Self {
        Self::parse(&format!("{result:?}"))
    }

    fn parse(text: &str) -> Self {
        let b = text.as_bytes();
        let mut out = Pins::default();
        let mut stack: Vec<Option<String>> = Vec::new();
        let mut field: Option<String> = None;
        let push = |out: &mut Pins, stack: &[Option<String>], field: &Option<String>, v: &str| {
            let path = column_path(stack, field);
            match out.columns.last_mut() {
                Some((p, vals)) if *p == path => vals.push(Value::of(v)),
                _ => out.columns.push((path, vec![Value::of(v)])),
            }
        };
        let mut i = 0;
        while i < b.len() {
            let c = b[i];
            match c {
                b' ' | b',' => i += 1,
                b'{' | b'[' | b'(' => {
                    if c == b'[' && field.is_some() {
                        // A column even when empty.
                        let path = column_path(&stack, &field);
                        out.columns.push((path, Vec::new()));
                    }
                    stack.push(field.take());
                    i += 1;
                }
                b'}' | b']' | b')' => {
                    stack.pop();
                    field = None;
                    i += 1;
                }
                b'"' => {
                    let start = i;
                    i += 1;
                    while b[i] != b'"' {
                        i += if b[i] == b'\\' { 2 } else { 1 };
                    }
                    i += 1;
                    push(&mut out, &stack, &field, &text[start..i]);
                }
                _ => {
                    let start = i;
                    while i < b.len() && !b" ,{}[]():".contains(&b[i]) {
                        i += 1;
                    }
                    let token = &text[start..i];
                    assert!(!token.is_empty(), "unexpected {:?} at {i}", c as char);
                    let named = b.get(i) == Some(&b':') && b.get(i + 1) != Some(&b':');
                    let is_type = matches!(b.get(i..i + 2), Some(b" {") | Some(b" ("))
                        || b.get(i) == Some(&b'(');
                    if named {
                        field = Some(token.to_string());
                        i += 1;
                    } else if !is_type {
                        push(&mut out, &stack, &field, token);
                    }
                }
            }
        }
        out
    }

    /// The mismatches of `self` (computed) against `want` (the fixture), as
    /// messages (none: they match): the first mismatch of each column.
    fn mismatches(&self, want: &Pins) -> Vec<String> {
        let mut bad = Vec::new();
        if self.columns.len() != want.columns.len() {
            bad.push(format!(
                "{} columns != {}",
                self.columns.len(),
                want.columns.len()
            ));
        }
        for ((name, got), (wname, w)) in self.columns.iter().zip(&want.columns) {
            if name != wname {
                bad.push(format!("column {name} != {wname}"));
            } else if got.len() != w.len() {
                bad.push(format!("{name}: {} values != {}", got.len(), w.len()));
            } else if let Some(k) = (0..got.len()).find(|&k| !got[k].matches(&w[k])) {
                bad.push(format!("{name}[{k}]: {} != {}", got[k].text(), w[k].text()));
            }
        }
        bad
    }

    /// The fixture text (tab-separated: `Debug` text has no raw tabs).
    fn write(&self) -> String {
        let mut text = String::new();
        for (name, v) in &self.columns {
            text.push_str(name);
            for x in v {
                text.push('\t');
                text.push_str(&x.text());
            }
            text.push('\n');
        }
        text
    }

    fn read(text: &str) -> Self {
        let columns = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(|line| {
                let mut w = line.split('\t');
                let name = w.next().unwrap().to_string();
                (name, w.map(Value::of).collect())
            })
            .collect();
        Self { columns }
    }

    /// The indices of the float columns.
    fn float_columns(&self) -> Vec<usize> {
        (0..self.columns.len())
            .filter(|&c| matches!(self.columns[c].1.first(), Some(Value::Float(_))))
            .collect()
    }

    fn float_mut(&mut self, c: usize, k: usize) -> &mut f64 {
        match &mut self.columns[c].1[k] {
            Value::Float(x) => x,
            v => panic!("{v:?} is not a float"),
        }
    }
}

/// Whether case `name` is computed from the HypoDD example data.
fn from_examples(name: &str) -> bool {
    name.starts_with("example")
}

/// Directory of the pins of the example cases, kept out of the repository
/// (the examples carry no licence, and the pins hold their events,
/// stations and differential times): ``ASEIS_HYPODD_GOLDEN_DIR``, else
/// `build/reference/golden/hypodd` of the workspace (`build/` is ignored).
fn example_pin_dir() -> PathBuf {
    match std::env::var_os("ASEIS_HYPODD_GOLDEN_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build/reference/golden/hypodd"),
    }
}

/// The gzip-compressed fixture of case `name`: in `tests/data/golden` for
/// the synthetic cases, in [`example_pin_dir`] for the example cases.
fn fixture_path(name: &str) -> PathBuf {
    let dir = if from_examples(name) {
        example_pin_dir()
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/golden")
    };
    dir.join(format!("{}.txt.gz", name.replace(' ', "_")))
}

/// Write `text` to `path`, gzip-compressed (no name or time in the header,
/// so the same text gives the same bytes).
fn write_fixture(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut gz = flate2::GzBuilder::new()
        .mtime(0)
        .write(file, Compression::best());
    gz.write_all(text.as_bytes()).unwrap();
    gz.finish().unwrap();
}

/// The text of the fixture at `path`.
fn read_fixture(path: &Path) -> String {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut text = String::new();
    GzDecoder::new(file).read_to_string(&mut text).unwrap();
    text
}

/// What to say of the missing pins at `path` of example case `name`: a
/// note (`Ok`), or an error (`Err`) when the reference is `required`
/// (``ASEIS_REQUIRE_REFERENCE``), since the examples are then present but
/// their pins are not.
fn missing_pins(name: &str, path: &Path, required: bool) -> Result<String, String> {
    let fix = format!(
        "write it with ASEIS_GOLDEN_PRINT=1 (from a trusted build), or copy the \
         pins into {} (ASEIS_HYPODD_GOLDEN_DIR sets the directory)",
        path.parent().unwrap_or(path).display()
    );
    if required {
        return Err(format!(
            "{name}: the example pins {} are missing and ASEIS_REQUIRE_REFERENCE is \
             set; {fix}",
            path.display()
        ));
    }
    Ok(format!(
        "{name}: pins skipped, {} is missing ({fix}); only its thread check ran, \
         and its digest was compared but fails only with ASEIS_GOLDEN_EXACT",
        path.display()
    ))
}

#[test]
fn missing_example_pins_fail_when_the_reference_is_required() {
    let path = Path::new("/nowhere/hypodd_example.txt.gz");
    let note = missing_pins("example", path, false).unwrap();
    assert!(note.contains("pins skipped") && note.contains("ASEIS_GOLDEN_PRINT=1"));
    let error = missing_pins("example", path, true).unwrap_err();
    assert!(error.contains("ASEIS_REQUIRE_REFERENCE"), "{error}");
    assert!(error.contains("ASEIS_GOLDEN_PRINT=1") && error.contains("/nowhere"));
}

/// A computed case: its pins and those of its fixture (written first with
/// ``ASEIS_GOLDEN_PRINT``; `None` for an example case whose pins are
/// missing, which is skipped with a note).
struct Run {
    name: String,
    pins: Pins,
    want: Option<Pins>,
}

impl Run {
    fn new<T: std::fmt::Debug>(name: &str, result: &T) -> Self {
        let pins = Pins::of(result);
        let path = fixture_path(name);
        if flag("ASEIS_GOLDEN_PRINT") {
            let text = format!(
                "# Golden pins of case {name} (tests/golden.rs), written by \
                 ASEIS_GOLDEN_PRINT=1.\n{}",
                pins.write()
            );
            write_fixture(&path, &text);
        }
        let want = if from_examples(name) && !path.exists() {
            match missing_pins(name, &path, common::require_reference()) {
                Ok(text) => note(&text),
                Err(text) => panic!("{text}"),
            }
            None
        } else {
            Some(Pins::read(&read_fixture(&path)))
        };
        Self {
            name: name.to_string(),
            pins,
            want,
        }
    }

    /// The mismatches of `pins` (a changed copy of `self.pins`) against the
    /// fixture.
    fn check(&self, pins: &Pins) -> Vec<String> {
        pins.mismatches(self.want.as_ref().expect("a case with pins"))
    }

    /// Asserts that `pins` fails the fixture.
    fn caught(&self, pins: &Pins, what: &str) {
        assert!(
            !self.check(pins).is_empty(),
            "{}: {what} was not caught",
            self.name
        );
    }
}

/// `f` on a rayon pool of `threads` threads.
fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// `n` events at constant density, 30 stations, 10 ms pick noise.
fn catalog(n: usize) -> Synthetic {
    generate(&SyntheticConfig {
        n_events: n,
        n_stations: 30,
        seed: 7,
        cluster_radius: 0.17 * (n as f64).cbrt(),
        pick_noise: 0.01,
        ..Default::default()
    })
    .unwrap()
}

fn ph2dt_config() -> Ph2dtConfig {
    Ph2dtConfig {
        max_dist: 200.0,
        max_sep: 10.0,
        max_ngh: 10,
        min_lnk: 8,
        min_obs: 8,
        max_obs: 50,
        min_weight: 0.0,
    }
}

/// Two sets of four iterations, catalog P and S data, the second with a
/// residual cutoff.
fn hypodd_config(solver: Solver) -> HypoddConfig {
    let set = |wr: f64| IterationSet {
        niter: 4,
        wt_ccp: -9.0,
        wt_ccs: -9.0,
        wr_cc: -9.0,
        wd_cc: -9.0,
        wt_ctp: 1.0,
        wt_cts: 0.5,
        wr_ct: wr,
        wd_ct: -9.0,
        damp: 70.0,
    };
    HypoddConfig {
        data: DataTypes::Catalog,
        max_dist: 200.0,
        min_ds: -999.0,
        max_ds: -999.0,
        max_gap: -999.0,
        obs_ct: 8,
        solver,
        iterations: vec![set(-9.0), set(6.0)],
        ..HypoddConfig::new(SyntheticConfig::default().model)
    }
}

/// The ph2dt result of one case, checked: one thread against four, and
/// the digests of the result and of its dt.ct text.
fn ph2dt_case(name: &str, run: impl Fn() -> (Ph2dtResult, String) + Sync) -> Run {
    let (p, text) = in_pool(1, &run);
    let (four, four_text) = in_pool(4, &run);
    let d = fnv(&format!("{p:?}"));
    assert_eq!(d, fnv(&format!("{four:?}")), "{name} ph2dt: threads");
    assert_eq!(text, four_text, "{name} dt.ct: threads");
    check_digest(&format!("{name} dt.ct"), fnv(&text));
    if GOLDEN.iter().any(|(c, _)| *c == format!("{name} ph2dt")) {
        check_digest(&format!("{name} ph2dt"), d);
    }
    Run::new(&format!("{name} ph2dt"), &p)
}

/// The relocation of one case, checked: one thread against four (bit for
/// bit, by digest: NaN marks values that do not apply) and the digest.
fn relocation_case(name: &str, run: impl Fn() -> Relocation + Sync) -> Run {
    let r = in_pool(1, &run);
    let d = fnv(&format!("{r:?}"));
    assert_eq!(
        d,
        fnv(&format!("{:?}", in_pool(4, &run))),
        "{name}: threads"
    );
    check_digest(name, d);
    Run::new(name, &r)
}

/// The synthetic case with cross-correlation data, which pins what only
/// the example cases reached before (and needs no example data): ph2dt
/// outliers, flagged picks, dt.cc text and its parsing, cc weights and
/// their reweighting. `catalog(50)` with every 29th pick 0.5 to 4.25 s
/// late (ph2dt removes some of its pairs as outliers, near their
/// threshold) and varied pick weights, a negative one
/// (ph2dt's flag) on every 7th pick. Cross-correlation differential times
/// for two of every three ph2dt rows: the picks' times before the delays
/// plus up to 1 ms, weights from 0.3 to 1, and an unknown origin time
/// correction (-999) for the pairs whose event rows sum to a multiple of
/// 11 (dropped with both kinds of data), written as dt.cc and read back.
/// Relocated with both kinds (LSQR); the second set of iterations
/// reweights both by misfit, and cc data by distance.
fn cross_correlation_cases() -> Vec<Run> {
    let n = 50;
    let s = catalog(n);
    let mut picks = s.picks.clone();
    for k in 0..picks.time.len() {
        if k % 29 == 3 {
            // From 0.5 to 4.25 s: some below and some above the outlier
            // threshold of their pairs (0.5 s plus the travel time over the
            // separation at 4 or 2.3 km/s).
            picks.time[k] += 0.5 + 0.25 * ((k / 29) % 16) as f64;
        }
        match k % 7 {
            0 => picks.weight[k] = -0.6,
            1 => picks.weight[k] = 0.4,
            2 => picks.weight[k] = 0.8,
            _ => {}
        }
    }
    let (ev, st, pk) = (s.catalog.view(), s.stations.view(), picks.view());
    let cfg = ph2dt_config();
    let ids: Vec<i64> = (0..n as i64).collect();
    let ids = Col::from(&ids[..]);
    let codes = &s.stations.code;
    let mut runs = vec![ph2dt_case("synthetic 50", || {
        let p = ph2dt(ev, st, pk, &cfg).unwrap();
        let text = format_dt_ct(p.dt.view(), ids, codes).unwrap();
        (p, text)
    })];
    let p = ph2dt(ev, st, pk, &cfg).unwrap();
    assert!(
        p.outliers.ev1.len() > 100,
        "{} outliers",
        p.outliers.ev1.len()
    );
    assert!(
        p.dt.weight.contains(&0.7) && p.dt.weight.contains(&0.6),
        "flagged pairs weigh (|w1| + |w2|) / 2"
    );
    let mut cc = CrossDt::default();
    for k in (0..p.dt.len()).filter(|k| k % 3 != 2) {
        let (a, b) = (p.dt.pick1[k] as usize, p.dt.pick2[k] as usize);
        let (e1, e2) = (p.dt.ev1[k] as usize, p.dt.ev2[k] as usize);
        let noise = 1e-3 * (((k * 7919) % 13) as f64 / 6.0 - 1.0);
        let weight = 0.3 + 0.7 * (((k * 104_729) % 17) as f64 / 16.0);
        let otc = if (e1 + e2) % 11 == 0 { f64::NAN } else { 0.0 };
        let phase = Phase::from_code(p.dt.phase[k]).unwrap();
        let dt = s.picks.time[a] - s.picks.time[b] + noise;
        cc.push((e1, e2, p.dt.station[k] as usize), dt, weight, phase, otc);
    }
    let text = format_dt_cc(cc.view(), ids, codes).unwrap();
    assert!(text.contains(" -999\n"));
    check_digest("synthetic 50 dt.cc", fnv(&text));
    let (cc, skips) = parse_dt_cc(&text, ids, codes).unwrap();
    assert_eq!(skips, aseis_hypodd::io::DtSkips::default());
    runs.push(Run::new("synthetic 50 dt.cc", &cc));
    let set = |niter: usize, wt_cc: f64, wr: f64, wd_cc: f64| IterationSet {
        niter,
        wt_ccp: wt_cc,
        wt_ccs: 0.5 * wt_cc,
        wr_cc: wr,
        wd_cc,
        wt_ctp: 1.0,
        wt_cts: 0.5,
        wr_ct: wr,
        wd_ct: -9.0,
        damp: 70.0,
    };
    let config = HypoddConfig {
        data: DataTypes::Both,
        obs_cc: 4,
        iterations: vec![set(3, 0.1, -9.0, -9.0), set(3, 1.0, 6.0, 4.0)],
        ..hypodd_config(Solver::Lsqr)
    };
    let (ct, cc) = (p.dt.view(), cc.view());
    let run = relocation_case("synthetic 50 both", || {
        relocate(ev, st, Some(ct), Some(cc), &config).unwrap()
    });
    runs.push(run);
    runs
}

/// Every case: the synthetic catalogs always, the examples when their data
/// are available.
fn run_cases() -> Vec<Run> {
    let mut runs = Vec::new();
    for (n, solver, label) in [(40, Solver::Svd, "svd"), (150, Solver::Lsqr, "lsqr")] {
        let s = catalog(n);
        let (ev, st, pk) = (s.catalog.view(), s.stations.view(), s.picks.view());
        let cfg = ph2dt_config();
        let ids: Vec<i64> = (0..n as i64).collect();
        let run = || {
            let p = ph2dt(ev, st, pk, &cfg).unwrap();
            let text = format_dt_ct(p.dt.view(), Col::from(&ids[..]), &s.stations.code).unwrap();
            (p, text)
        };
        let p = ph2dt(ev, st, pk, &cfg).unwrap();
        if solver == Solver::Lsqr {
            assert!(p.dt.len() > 2 * NORM_CHUNK, "{} rows", p.dt.len());
        }
        runs.push(ph2dt_case(&format!("synthetic {n}"), run));
        let config = hypodd_config(solver);
        runs.push(relocation_case(&format!("synthetic {n} {label}"), || {
            relocate(ev, st, Some(p.dt.view()), None, &config).unwrap()
        }));
    }
    runs.extend(cross_correlation_cases());
    let Some(ex) = common::available(examples(), "HypoDD example data") else {
        return runs;
    };
    for name in ["example1", "example2"] {
        let dir = ex.join(name);
        let ctl = parse_ph2dt_inp(&read_file(dir.join("ph2dt.inp")).unwrap()).unwrap();
        let st = parse_stations(&read_file(dir.join(&ctl.station_file)).unwrap()).unwrap();
        let ph = parse_phase(&read_file(dir.join(&ctl.phase_file)).unwrap(), &st.code).unwrap();
        runs.push(ph2dt_case(name, || {
            let r = ph2dt(ph.events.view(), st.view(), ph.picks.view(), &ctl.config).unwrap();
            let text = format_dt_ct(r.dt.view(), Col::from(&ph.events.id[..]), &st.code).unwrap();
            (r, text)
        }));
    }
    // Example 1 with its own hypoDD.inp, inputs and data (catalog and
    // cross-correlation), with each solver.
    let dir = ex.join("example1");
    let ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    let f = &ctl.files;
    let st = parse_stations(&read_file(dir.join(f.stations.as_ref().unwrap())).unwrap()).unwrap();
    let ev = parse_events(&read_file(dir.join(f.events.as_ref().unwrap())).unwrap()).unwrap();
    let ids = Col::from(&ev.id[..]);
    let read = |file: &Option<String>| read_file(dir.join(file.as_ref().unwrap())).unwrap();
    let ct = parse_dt_ct(&read(&f.dt_ct), ids, &st.code).unwrap().0;
    let cc = parse_dt_cc(&read(&f.dt_cc), ids, &st.code).unwrap().0;
    for (solver, label) in [(Solver::Svd, "svd"), (Solver::Lsqr, "lsqr")] {
        let config = HypoddConfig {
            solver,
            ..ctl.config.clone()
        };
        runs.push(relocation_case(&format!("example1 {label}"), || {
            relocate(
                ev.view(),
                st.view(),
                Some(ct.view()),
                Some(cc.view()),
                &config,
            )
            .unwrap()
        }));
    }
    runs
}

#[test]
fn outputs_match_golden_results() {
    let runs = run_cases();
    let expected = if examples().is_some() { 11 } else { 7 };
    assert_eq!(runs.len(), expected);
    for r in &runs {
        assert!(r.want.is_some() || from_examples(&r.name), "{}", r.name);
        let Some(want) = &r.want else { continue };
        let bad = r.check(&r.pins);
        assert!(bad.is_empty(), "{}: {bad:#?}", r.name);
        let n: usize = r.pins.columns.iter().map(|c| c.1.len()).sum();
        // (Three float columns in the dt.cc case: dt, weight, otc.)
        assert!(n > 0 && r.pins.float_columns().len() >= 3, "{}", r.name);
        for (_, v) in &want.columns {
            for x in v {
                if let Value::Float(w) = x {
                    assert!(
                        w.is_nan() || tolerance(*w) < 1e-6,
                        "{}: the pin of {w} is too loose",
                        r.name
                    );
                }
            }
        }
    }
}

#[test]
fn pins_read_every_field() {
    // Every field of the result structs becomes a column: the counts are
    // those of the structs' definitions (a field the parser missed, or a
    // struct printed differently, changes them).
    let runs = run_cases();
    let count = |r: &Run, prefix: &str| {
        r.pins
            .columns
            .iter()
            .filter(|(n, _)| n.starts_with(prefix))
            .count()
    };
    let ph = runs
        .iter()
        .find(|r| r.name == "synthetic 40 ph2dt")
        .unwrap();
    assert_eq!(count(ph, "dt."), 9);
    assert_eq!(count(ph, "outliers."), 9);
    assert_eq!(count(ph, "status"), 1);
    assert_eq!(count(ph, "invalid_row"), 1);
    assert_eq!(count(ph, "stats."), 16);
    let rel = runs.iter().find(|r| r.name == "synthetic 40 svd").unwrap();
    for (prefix, n) in [
        ("events.", 23),
        ("clusters.", 7),
        ("stations.", 8),
        ("residuals.", 11),
        ("iterations.", 23),
        ("selection.", 9),
    ] {
        assert_eq!(count(rel, prefix), n, "{prefix}");
    }
    let names: Vec<&str> = rel.pins.columns.iter().map(|c| c.0.as_str()).collect();
    assert!(names.contains(&"events.lat") && names.contains(&"residuals.residual"));
    // Values of every kind: integers, floats, NaN and text.
    let values: Vec<&Value> = rel.pins.columns.iter().flat_map(|c| &c.1).collect();
    assert!(
        values
            .iter()
            .any(|v| matches!(v, Value::Float(x) if x.is_nan()))
    );
    assert!(
        values
            .iter()
            .any(|v| matches!(v, Value::Exact(s) if s.starts_with('"')))
    );
    let parsed = Pins::parse(
        r#"A { a: [1, 2.5, NaN, -inf], b: B { c: "x, y", d: Some(3e-5) }, e: true, f: [] }"#,
    );
    let text: Vec<(&str, Vec<String>)> = parsed
        .columns
        .iter()
        .map(|(n, v)| (n.as_str(), v.iter().map(Value::text).collect()))
        .collect();
    let want = [
        ("a", vec!["1", "2.5", "NaN", "-inf"]),
        ("b.c", vec!["\"x, y\""]),
        ("b.d", vec!["3e-5"]),
        ("e", vec!["true"]),
        ("f", vec![]),
    ];
    assert_eq!(text.len(), want.len());
    for ((n, v), (wn, wv)) in text.iter().zip(want) {
        assert_eq!(
            (*n, v.iter().map(String::as_str).collect::<Vec<_>>()),
            (wn, wv)
        );
    }
    assert_eq!(parsed.columns[0].1[0], Value::Exact("1".into()));
    assert_eq!(parsed.columns[0].1[1], Value::Float(2.5));
    assert_eq!(parsed.columns[3].1[0], Value::Exact("true".into()));
}

#[test]
fn pins_catch_a_change_of_one_millionth() {
    // A change of 1e-6 in the first and in the last finite value of each
    // float column, and of one in the first value of each integer column,
    // fails the pins in every case.
    for r in run_cases().into_iter().filter(|r| r.want.is_some()) {
        assert!(r.check(&r.pins).is_empty());
        for c in r.pins.float_columns() {
            let col = &r.pins.columns[c].1;
            let finite = |k: &usize| matches!(col[*k], Value::Float(x) if x.is_finite());
            let first = (0..col.len()).find(finite);
            let last = (0..col.len()).rev().find(finite);
            for k in first.into_iter().chain(last) {
                let mut p = r.pins.clone();
                *p.float_mut(c, k) += 1e-6;
                r.caught(&p, &format!("1e-6 in {}[{k}]", r.pins.columns[c].0));
            }
        }
        for (c, (name, col)) in r.pins.columns.iter().enumerate() {
            if let Some(Value::Exact(s)) = col.first()
                && let Ok(i) = s.parse::<i64>()
            {
                let mut p = r.pins.clone();
                p.columns[c].1[0] = Value::Exact((i + 1).to_string());
                r.caught(&p, &format!("{name}[0] + 1"));
            }
        }
    }
}

/// Sum of `column` with weights `1 + k / n` (NaN values left out): a
/// position-weighted sum, which a double swap can fool.
fn linear_sum(column: &[f64]) -> f64 {
    let n = column.len() as f64;
    column
        .iter()
        .enumerate()
        .filter(|(_, x)| !x.is_nan())
        .map(|(k, x)| (1.0 + k as f64 / n) * x)
        .sum()
}

/// Rows `(i, j, k, l)` of `column` whose two swaps (i with j, k with l)
/// leave its sum and [`linear_sum`] unchanged: `j - i == l - k`, values
/// `a` at `i` and `l` and `b` at `j` and `k`, at least 1e-4 apart (a real
/// change). None if the column has no such rows.
fn cancelling_double_swap(column: &[f64]) -> Option<(usize, usize, usize, usize)> {
    let n = column.len();
    for d in 1..n.min(64) {
        let mut pairs: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
        for k in 0..n - d {
            let (a, b) = (column[k], column[k + d]);
            if a.is_finite() && b.is_finite() && (a - b).abs() >= 1e-4 {
                pairs.entry((a.to_bits(), b.to_bits())).or_default().push(k);
            }
        }
        for (&(a, b), starts) in &pairs {
            let Some(back) = pairs.get(&(b, a)) else {
                continue;
            };
            for &i in starts {
                if let Some(&k) = back.iter().find(|&&k| k.abs_diff(i) > d) {
                    return Some((i, i + d, k, k + d));
                }
            }
        }
    }
    None
}

#[test]
fn pins_catch_reorders_and_swaps() {
    // In every case and float column with two different values: the
    // column reversed, and two different values swapped. Swaps keep the
    // column's sum; a double swap found by `cancelling_double_swap` keeps
    // its position-weighted sum too, and fails all the same.
    let mut double_swaps = 0;
    for r in run_cases().into_iter().filter(|r| r.want.is_some()) {
        for c in r.pins.float_columns() {
            let col: Vec<f64> = r.pins.columns[c]
                .1
                .iter()
                .map(|v| match v {
                    Value::Float(x) => *x,
                    _ => f64::NAN,
                })
                .collect();
            let name = &r.pins.columns[c].0;
            let finite: Vec<usize> = (0..col.len()).filter(|&k| col[k].is_finite()).collect();
            let Some(&i) = finite.first() else { continue };
            let Some(&j) = finite.iter().find(|&&j| (col[j] - col[i]).abs() >= 1e-4) else {
                continue;
            };
            let mut p = r.pins.clone();
            p.columns[c].1.reverse();
            r.caught(&p, &format!("{name} reversed"));
            let mut p = r.pins.clone();
            p.columns[c].1.swap(i, j);
            r.caught(&p, &format!("{name}[{i}] and [{j}] swapped"));
            if let Some((i, j, k, l)) = cancelling_double_swap(&col) {
                let mut p = r.pins.clone();
                p.columns[c].1.swap(i, j);
                p.columns[c].1.swap(k, l);
                let moved: Vec<f64> = p.columns[c]
                    .1
                    .iter()
                    .map(|v| match v {
                        Value::Float(x) => *x,
                        _ => f64::NAN,
                    })
                    .collect();
                let (s0, s1) = (linear_sum(&col), linear_sum(&moved));
                assert!((s0 - s1).abs() <= 1e-9 * s0.abs().max(1.0), "{name}");
                r.caught(&p, &format!("{name}: swaps {i}-{j} and {k}-{l}"));
                double_swaps += usize::from(!from_examples(&r.name));
            }
        }
    }
    // (Counted in the synthetic cases, whose pins are always present.)
    assert!(double_swaps >= 8, "{double_swaps} double swaps");
}

#[test]
fn pins_catch_changes_the_old_pins_skipped() {
    // The pins before the migration (PINNED, 2026-12-14) sampled eight
    // rows per case, pinned `tt1 - tt2` rather than both times, and no
    // residual or cluster column. Changes there fail the pins now:
    // +1e-6 and -1e-6 on two values of the first catalog's ph2dt (rows 1
    // and 2, between the sampled rows 0 and n / 7), +1e-6 on both times
    // of one row (the same difference), and +1e-6 and -1e-6 on two
    // residuals of its relocation.
    let runs = run_cases();
    let s = catalog(40);
    let (ev, st, pk) = (s.catalog.view(), s.stations.view(), s.picks.view());
    let p = ph2dt(ev, st, pk, &ph2dt_config()).unwrap();
    let ph = runs
        .iter()
        .find(|r| r.name == "synthetic 40 ph2dt")
        .unwrap();
    assert_eq!(Pins::of(&p), ph.pins);
    let mut q = p.clone();
    q.dt.tt1[1] += 1e-6;
    q.dt.tt1[2] -= 1e-6;
    ph.caught(&Pins::of(&q), "tt1[1] + 1e-6, tt1[2] - 1e-6");
    let mut q = p.clone();
    q.dt.tt1[0] += 1e-6;
    q.dt.tt2[0] += 1e-6;
    ph.caught(&Pins::of(&q), "tt1[0] and tt2[0] + 1e-6");
    let r = relocate(ev, st, Some(p.dt.view()), None, &hypodd_config(Solver::Svd)).unwrap();
    let rel = runs.iter().find(|r| r.name == "synthetic 40 svd").unwrap();
    assert_eq!(Pins::of(&r).write(), rel.pins.write());
    let mut q = r.clone();
    q.residuals.residual[1] += 1e-6;
    q.residuals.residual[2] -= 1e-6;
    rel.caught(&Pins::of(&q), "residual[1] + 1e-6, residual[2] - 1e-6");
    let mut q = r.clone();
    q.clusters.lat[0] += 1e-6;
    rel.caught(&Pins::of(&q), "clusters.lat[0] + 1e-6");
}
