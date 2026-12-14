//! Golden results: every output column of `locate` on fixed synthetic data
//! sets with each model type, in the default and the legacy mode. The
//! differential tests only bound the results; these pin them.
//!
//! Each case is checked three ways (PORTING.md, "Golden results"):
//!
//! - one thread gives the same as all threads, bit for bit (always);
//! - tolerance pins, from the gzip-compressed fixtures in
//!   `tests/data/golden/` (always): every value of every column, element
//!   by element. Integer, letter and flag values match exactly, NaN matches
//!   NaN, and float values match within [`tolerance`];
//! - exact digests [`GOLDEN`] of every column, bit for bit, only when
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
//! ASEIS_GOLDEN_PRINT=1 cargo test -p aseis-hypoinverse --test golden -- --nocapture
//! ```
//!
//! (on by the same rule as ``ASEIS_GOLDEN_EXACT``), which rewrites the
//! fixtures and prints [`GOLDEN`] (replace it with the printed table),
//! stating in the change why the results moved. The digests were generated
//! from the crate before the kernel optimizations (commit 0893d745) and
//! have not changed since.

mod common;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::PathBuf;

use aseis_hypoinverse::formats::TrialSource;
use aseis_hypoinverse::{
    Config, CrustModel, GradientOverHalfspace, LinearGradient, Locations, VelocityModel,
};
use common::synth::{self, SynthTrial};
use flate2::Compression;
use flate2::read::GzDecoder;

/// FNV-1a, a fixed hash with no dependency.
struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn f64s<'a>(&mut self, v: impl IntoIterator<Item = &'a f64>) {
        for x in v {
            self.bytes(&x.to_bits().to_le_bytes());
        }
    }
    fn i64s<'a>(&mut self, v: impl IntoIterator<Item = &'a i64>) {
        for x in v {
            self.bytes(&x.to_le_bytes());
        }
    }
}

/// Digest of every column of `out`, bit for bit.
fn digest(out: &Locations) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    h.i64s(&out.status);
    h.i64s(&out.invalid_pick);
    for c in [
        &out.origin_time,
        &out.latitude,
        &out.longitude,
        &out.depth,
        &out.model_depth,
        &out.depth_datum,
        &out.rms,
        &out.erh,
        &out.erz,
        &out.gap,
        &out.min_distance,
        &out.trial_depth,
        &out.pick_residual,
        &out.pick_weight,
        &out.pick_distance,
        &out.pick_azimuth,
        &out.pick_takeoff,
        &out.pick_travel_time,
        &out.pick_delay,
        &out.pick_importance,
    ] {
        h.f64s(c);
    }
    h.f64s(&out.error_axis_length);
    h.f64s(&out.error_axis_azimuth);
    h.f64s(&out.error_axis_dip);
    h.f64s(&out.covariance);
    h.f64s(&out.singular_values);
    for c in [
        &out.datum_stations,
        &out.n_weighted,
        &out.n_s_weighted,
        &out.n_valid,
        &out.iterations,
        &out.n_free,
    ] {
        h.i64s(c);
    }
    h.bytes(&out.remark);
    h.bytes(&out.quality);
    let flags: Vec<u8> = out
        .stopped_far
        .iter()
        .chain(&out.pick_skipped)
        .map(|&b| u8::from(b))
        .collect();
    h.bytes(&flags);
    h.0
}

/// The integer, letter and flag columns of `out`, every row, by name.
fn exact_columns(out: &Locations) -> Vec<(&'static str, Vec<i64>)> {
    let bytes = |c: &[u8]| c.iter().map(|&b| i64::from(b)).collect();
    let flags = |c: &[bool]| c.iter().map(|&b| i64::from(b)).collect();
    vec![
        ("status", out.status.clone()),
        ("invalid_pick", out.invalid_pick.clone()),
        ("datum_stations", out.datum_stations.clone()),
        ("n_weighted", out.n_weighted.clone()),
        ("n_s_weighted", out.n_s_weighted.clone()),
        ("n_valid", out.n_valid.clone()),
        ("iterations", out.iterations.clone()),
        ("n_free", out.n_free.clone()),
        ("remark", bytes(&out.remark)),
        ("quality", bytes(&out.quality)),
        ("stopped_far", flags(&out.stopped_far)),
        ("pick_skipped", flags(&out.pick_skipped)),
    ]
}

/// Names of [`float_columns`], in order: 17 event columns, then the 8
/// pick columns.
const FLOAT_NAMES: [&str; 25] = [
    "origin_time",
    "latitude",
    "longitude",
    "depth",
    "model_depth",
    "depth_datum",
    "rms",
    "erh",
    "erz",
    "gap",
    "min_distance",
    "trial_depth",
    "error_axis_length",
    "error_axis_azimuth",
    "error_axis_dip",
    "covariance",
    "singular_values",
    "pick_residual",
    "pick_weight",
    "pick_distance",
    "pick_azimuth",
    "pick_takeoff",
    "pick_travel_time",
    "pick_delay",
    "pick_importance",
];

/// The float columns of `out`, named by [`FLOAT_NAMES`]; matrices are
/// flattened row by row. Origin times are taken relative to `reference`
/// (each event's first pick time, within a minute of it): the difference
/// is exact, and pinned within [`ORIGIN_TIME_TOLERANCE`].
fn float_columns(out: &Locations, reference: &[f64]) -> [Vec<f64>; 25] {
    let col = |c: &[f64]| c.to_vec();
    [
        out.origin_time
            .iter()
            .zip(reference)
            .map(|(t, r)| t - r)
            .collect(),
        col(&out.latitude),
        col(&out.longitude),
        col(&out.depth),
        col(&out.model_depth),
        col(&out.depth_datum),
        col(&out.rms),
        col(&out.erh),
        col(&out.erz),
        col(&out.gap),
        col(&out.min_distance),
        col(&out.trial_depth),
        col(out.error_axis_length.as_slice().unwrap()),
        col(out.error_axis_azimuth.as_slice().unwrap()),
        col(out.error_axis_dip.as_slice().unwrap()),
        col(out.covariance.as_slice().unwrap()),
        col(out.singular_values.as_slice().unwrap()),
        col(&out.pick_residual),
        col(&out.pick_weight),
        col(&out.pick_distance),
        col(&out.pick_azimuth),
        col(&out.pick_takeoff),
        col(&out.pick_travel_time),
        col(&out.pick_delay),
        col(&out.pick_importance),
    ]
}

/// Absolute tolerance of a pinned value `want` (all float columns but the
/// origin time): 1e-7 plus 1e-13 of its size. Other math libraries moved
/// values by at most 1.7e-9 (PORTING.md, "Golden results"). A change of
/// 1e-6 exceeds it: [`outputs_match_golden_results`] checks that every
/// tolerance is below 1e-6.
fn tolerance(want: f64) -> f64 {
    1e-7 + 1e-13 * want.abs()
}

/// Absolute tolerance of a pinned origin time (s, relative to the event's
/// first pick). The origin time is computed near the epoch, 1.6e9 s, where
/// one ulp is 2.4e-7 s, and the difference from the first pick is a whole
/// number of those ulps: a libm difference of 1e-9 s in the time that
/// rounds the other way moves it by one ulp. Two ulps (4.8e-7 s) and a
/// margin; a change of 1e-6 s still fails it.
const ORIGIN_TIME_TOLERANCE: f64 = 5e-7;

/// Tolerance of value `want` of float column `c`.
fn column_tolerance(c: usize, want: f64) -> f64 {
    if c == 0 {
        ORIGIN_TIME_TOLERANCE
    } else {
        tolerance(want)
    }
}

/// The tolerance pins of one case and mode (a fixture's section): every
/// value of every column.
#[derive(Debug, Clone, PartialEq, Default)]
struct Pins {
    exact: Vec<(String, Vec<i64>)>,
    values: Vec<(String, Vec<f64>)>,
}

impl Pins {
    fn of(out: &Locations, reference: &[f64]) -> Self {
        let values = float_columns(out, reference)
            .into_iter()
            .enumerate()
            .map(|(c, v)| (FLOAT_NAMES[c].to_string(), v))
            .collect();
        Self {
            exact: exact_columns(out)
                .into_iter()
                .map(|(n, v)| (n.to_string(), v))
                .collect(),
            values,
        }
    }

    /// The mismatches of `self` (computed) against `want` (the fixture), as
    /// messages (none: they match). Lists the first mismatch of each
    /// column.
    fn mismatches(&self, want: &Pins) -> Vec<String> {
        let mut bad = Vec::new();
        assert_eq!(self.exact.len(), want.exact.len(), "fixture columns");
        assert_eq!(self.values.len(), want.values.len(), "fixture columns");
        for ((name, got), (wname, w)) in self.exact.iter().zip(&want.exact) {
            assert_eq!(name, wname);
            if got.len() != w.len() {
                bad.push(format!("{name}: {} values != {}", got.len(), w.len()));
            } else if let Some(k) = (0..got.len()).find(|&k| got[k] != w[k]) {
                bad.push(format!("{name}[{k}]: {} != {}", got[k], w[k]));
            }
        }
        for (c, ((name, got), (wname, w))) in self.values.iter().zip(&want.values).enumerate() {
            assert_eq!(name, wname);
            let close = |g: f64, w: f64| {
                (g.is_nan() && w.is_nan()) || (g - w).abs() <= column_tolerance(c, w)
            };
            if got.len() != w.len() {
                bad.push(format!("{name}: {} values != {}", got.len(), w.len()));
            } else if let Some(k) = (0..got.len()).find(|&k| !close(got[k], w[k])) {
                bad.push(format!("{name}[{k}]: {:?} != {:?}", got[k], w[k]));
            }
        }
        bad
    }

    /// The fixture text of this section (floats as shortest round-trip
    /// decimals).
    fn write(&self, mode: &str, text: &mut String) {
        writeln!(text, "mode {mode}").unwrap();
        for (name, v) in &self.exact {
            let v: Vec<String> = v.iter().map(i64::to_string).collect();
            writeln!(text, "exact {name} {}", v.join(" ")).unwrap();
        }
        for (name, v) in &self.values {
            let v: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
            writeln!(text, "value {name} {}", v.join(" ")).unwrap();
        }
    }

    /// The sections of a fixture, by mode.
    fn read(text: &str) -> HashMap<String, Pins> {
        let mut out = HashMap::new();
        let mut mode = String::new();
        for line in text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let mut w = line.split_whitespace();
            let key = w.next().unwrap();
            if key == "mode" {
                mode = w.next().unwrap().to_string();
                out.insert(mode.clone(), Pins::default());
                continue;
            }
            let p = out.get_mut(&mode).expect("a line before the first mode");
            let name = w.next().unwrap().to_string();
            match key {
                "exact" => p
                    .exact
                    .push((name, w.map(|x| x.parse().unwrap()).collect())),
                "value" => p
                    .values
                    .push((name, w.map(|x| x.parse().unwrap()).collect())),
                _ => panic!("unknown fixture line: {line}"),
            }
        }
        out
    }
}

/// The gzip-compressed fixture of case `name`.
fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/golden")
        .join(format!("{name}.txt.gz"))
}

/// Write `text` to `path`, gzip-compressed (no name or time in the header,
/// so the same text gives the same bytes).
fn write_fixture(path: &PathBuf, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut gz = flate2::GzBuilder::new()
        .mtime(0)
        .write(file, Compression::best());
    gz.write_all(text.as_bytes()).unwrap();
    gz.finish().unwrap();
}

/// The text of the fixture at `path`.
fn read_fixture(path: &PathBuf) -> String {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut text = String::new();
    GzDecoder::new(file).read_to_string(&mut text).unwrap();
    text
}

const MODES: [&str; 2] = ["default", "legacy"];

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

const N_EVENTS: usize = 100;

/// A golden case: a model, a configuration and a synthetic data set.
struct Golden {
    name: &'static str,
    model: CrustModel,
    config: Config,
    synth: synth::Synth,
    with_delays: bool,
    trial_source: TrialSource,
}

fn cases() -> Vec<Golden> {
    let plain = |name, model: CrustModel, sp: synth::SynthSpec| Golden {
        name,
        synth: synth::generate(&sp, &model),
        model,
        config: Config::default(),
        with_delays: false,
        trial_source: TrialSource::Terminator,
    };
    let pos = || CrustModel::with_ratio(synth::layered_p(), 1.73);
    let mut cases = vec![
        plain("crh_sal", synth::sal_model(), synth::spec(1, N_EVENTS)),
        {
            let (_, model, sp) = synth::crt(N_EVENTS);
            plain("crt", model, sp)
        },
        plain(
            "crl",
            CrustModel::with_ratio(
                VelocityModel::Gradient(LinearGradient {
                    reference_elevation: 0.9,
                    velocity: 4.5,
                    gradient: 0.08,
                    use_station_elevation: true,
                }),
                1.75,
            ),
            synth::SynthSpec {
                depth: (-0.5, 18.0),
                ..synth::spec(6, N_EVENTS)
            },
        ),
        plain(
            "crv",
            CrustModel::with_ratio(
                VelocityModel::GradientOverHalfspace(GradientOverHalfspace {
                    sea_level_velocity: 5.0,
                    gradient: 0.06,
                    thickness: 12.0,
                    halfspace_velocity: 6.8,
                    reference_elevation: 1.5,
                    use_station_elevation: true,
                }),
                1.75,
            ),
            synth::SynthSpec {
                depth: (-0.8, 18.0),
                elevation: (0.0, 1500.0),
                ..synth::spec(7, N_EVENTS)
            },
        ),
    ];
    // The testone configuration with station delays, outliers and
    // weighting; free, header-trial and fixed depths.
    for (name, seed) in [
        ("crh_pos_delays", 2),
        ("crh_header_trial", 5),
        ("crh_fixed_depth", 3),
    ] {
        let sp = synth::SynthSpec {
            s_fraction: 0.5,
            outliers: 0.05,
            delays: 0.2,
            ..synth::spec(seed, N_EVENTS)
        };
        let mut case = plain(name, pos(), sp);
        case.config = common::testone_config();
        case.with_delays = true;
        for (k, ev) in case.synth.events.iter_mut().enumerate() {
            let depth = ev.depth;
            let z = |dz: f64| ((depth + dz).max(0.5) * 100.0).round() / 100.0;
            match name {
                "crh_header_trial" => {
                    case.trial_source = TrialSource::Header;
                    ev.trial = SynthTrial::Header(
                        ((ev.origin_time + 0.4) * 100.0).round() / 100.0,
                        synth::quantize(ev.latitude + 0.03),
                        synth::quantize(ev.longitude - 0.02),
                        z(3.0),
                    );
                }
                "crh_fixed_depth" => {
                    ev.trial = SynthTrial::Depth('-', z(if k % 2 == 0 { 1.5 } else { -1.0 }));
                }
                _ => {}
            }
        }
        cases.push(case);
    }
    cases
}

/// Digests of the default and the legacy mode of each case, bit for bit.
const GOLDEN: &[(&str, [u64; 2])] = &[
    ("crh_sal", [0x95f6dfe88fd57943, 0x245d7472df0fdab1]),
    ("crt", [0xd5ed3cdaf6f784f7, 0x5a8b639cc04130b9]),
    ("crl", [0x79087ede9b4d3ef9, 0xc6afba1eef0896c6]),
    ("crv", [0xd6eaf7ef2bfefc4b, 0x4eab36fd5bfd6a14]),
    ("crh_pos_delays", [0x8fba92875d4017cb, 0x0eb9bd490c52dffe]),
    ("crh_header_trial", [0xacbe292d0db79a63, 0x2eb0546ee7286d9d]),
    ("crh_fixed_depth", [0x7c2a4e99c7318fd0, 0x446d437570cf5b30]),
];

/// The output of one case and mode, the reference times of its events
/// (see [`float_columns`]) and its pins from the fixture.
struct Run {
    out: Locations,
    reference: Vec<f64>,
    pins: Pins,
}

impl Run {
    /// The mismatches of `out` (a changed copy of `self.out`) against the
    /// pins.
    fn check(&self, out: &Locations) -> Vec<String> {
        Pins::of(out, &self.reference).mismatches(&self.pins)
    }
}

/// The output of every case, default and legacy mode, after checking that
/// one thread gives the same as all threads (bit for bit), with the pins of
/// its fixture. With ``ASEIS_GOLDEN_PRINT`` on ([`flag`]) the fixtures are
/// written first.
fn run_cases() -> Vec<(&'static str, [Run; 2])> {
    let print = flag("ASEIS_GOLDEN_PRINT");
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    cases()
        .into_iter()
        .map(|case| {
            let inputs = case.synth.inputs(case.with_delays, case.trial_source);
            let data = &inputs.data;
            let reference: Vec<f64> = data
                .event_offsets
                .windows(2)
                .map(|w| data.pick_time[w[0] as usize])
                .collect();
            let outs = [false, true].map(|legacy| {
                let run = || synth::locate_data(&case.config, legacy, &case.model, data);
                let out = run();
                assert_eq!(
                    digest(&one.install(run)),
                    digest(&out),
                    "{} legacy={legacy}: one thread differs from all threads",
                    case.name
                );
                out
            });
            let path = fixture_path(case.name);
            if print {
                let mut text = format!(
                    "# Golden pins of case {} (tests/golden.rs), written by \
                     ASEIS_GOLDEN_PRINT=1.\n",
                    case.name
                );
                for (out, mode) in outs.iter().zip(MODES) {
                    Pins::of(out, &reference).write(mode, &mut text);
                }
                write_fixture(&path, &text);
            }
            let mut fixture = Pins::read(&read_fixture(&path));
            let runs = outs.map(|out| Run {
                out,
                reference: reference.clone(),
                pins: Pins::default(),
            });
            let mut runs = runs;
            for (r, mode) in runs.iter_mut().zip(MODES) {
                r.pins = fixture
                    .remove(mode)
                    .unwrap_or_else(|| panic!("{}: no {mode} section", path.display()));
            }
            (case.name, runs)
        })
        .collect()
}

#[test]
fn outputs_match_golden_results() {
    let results = run_cases();
    if flag("ASEIS_GOLDEN_PRINT") {
        println!("const GOLDEN: &[(&str, [u64; 2])] = &[");
        for (name, [d, l]) in &results {
            println!(
                "    (\"{name}\", [{:#018x}, {:#018x}]),",
                digest(&d.out),
                digest(&l.out)
            );
        }
        println!("];");
    }
    assert_eq!(results.len(), GOLDEN.len());
    let exact = exact_golden();
    for ((name, runs), (golden_name, golden)) in results.iter().zip(GOLDEN) {
        assert_eq!(name, golden_name);
        for (r, mode) in runs.iter().zip(MODES) {
            let bad = r.check(&r.out);
            assert!(bad.is_empty(), "{name} {mode}: {bad:#?}");
            for (c, (_, v)) in r.pins.values.iter().enumerate() {
                for x in v.iter().filter(|x| !x.is_nan()) {
                    let tol = column_tolerance(c, *x);
                    assert!(tol < 1e-6, "{name}: the pin of {x} is too loose");
                }
            }
        }
        let digests = runs.each_ref().map(|r| digest(&r.out));
        if digests == *golden {
            continue;
        }
        let message = format!("{name}: exact digest differs");
        assert!(!exact, "{message}: {digests:x?} != {golden:x?}");
        note(&message);
    }
}

/// Every case and mode as (name, mode, run).
fn all_runs<'a>(results: &'a [(&'static str, [Run; 2])]) -> Vec<(String, &'a Run)> {
    results
        .iter()
        .flat_map(|(name, runs)| {
            runs.iter()
                .zip(MODES)
                .map(move |(r, m)| (format!("{name} {m}"), r))
        })
        .collect()
}

/// Asserts that `out` fails the pins of `r`.
fn caught(r: &Run, out: &Locations, what: &str) {
    assert!(!r.check(out).is_empty(), "{what} was not caught");
}

#[test]
fn pins_catch_a_change_of_one_millionth() {
    // A change of 1e-6 in the first and in the last finite value of each
    // float column, and of an integer, a letter or a flag, fails the pins
    // in every case and mode.
    let results = run_cases();
    for (name, r) in all_runs(&results) {
        assert!(r.check(&r.out).is_empty());
        let columns = float_columns(&r.out, &r.reference);
        for (c, column) in columns.iter().enumerate() {
            let first = column.iter().position(|x| x.is_finite());
            let last = column.iter().rposition(|x| x.is_finite());
            for k in first.into_iter().chain(last) {
                let mut out = r.out.clone();
                *float_mut(&mut out, c, k) += 1e-6;
                caught(r, &out, &format!("{name}: 1e-6 in {}[{k}]", FLOAT_NAMES[c]));
            }
        }
        let mut out = r.out.clone();
        out.iterations[0] += 1;
        caught(r, &out, &format!("{name}: an iteration count"));
        let mut out = r.out.clone();
        out.quality[0] = if out.quality[0] == b'A' { b'B' } else { b'A' };
        caught(r, &out, &format!("{name}: a quality letter"));
        let mut out = r.out.clone();
        let k = out.pick_skipped.len() - 1;
        out.pick_skipped[k] = !out.pick_skipped[k];
        caught(r, &out, &format!("{name}: a skipped pick"));
        let mut out = r.out.clone();
        let k = out
            .pick_residual
            .iter()
            .rposition(|x| x.is_finite())
            .unwrap();
        out.pick_residual[k] = f64::NAN;
        caught(r, &out, &format!("{name}: a residual turned NaN"));
    }
}

#[test]
fn pins_catch_changes_that_fool_sums() {
    // Changes found by review (2026-12-14) to pass the earlier pins (256
    // sampled pick rows and 4 random-weight sums of the others): two delays
    // of crh_sal moved by +1e-6 and -1e-6 (rows outside the sample), and
    // five distances moved along a null vector of the sums. Every value is
    // pinned now, so both fail.
    let results = run_cases();
    let r = &results[0].1[0];
    assert_eq!(results[0].0, "crh_sal");
    let delay = FLOAT_NAMES.iter().position(|n| *n == "pick_delay").unwrap();
    let mut out = r.out.clone();
    *float_mut(&mut out, delay, 5) += 1e-6;
    *float_mut(&mut out, delay, 1231) -= 1e-6;
    caught(
        r,
        &out,
        "crh_sal: pick_delay[5] + 1e-6, pick_delay[1231] - 1e-6",
    );
    let distance = FLOAT_NAMES
        .iter()
        .position(|n| *n == "pick_distance")
        .unwrap();
    let mut out = r.out.clone();
    for (k, dx) in [3, 610, 1198, 1797, 2397]
        .into_iter()
        .zip([-0.127, -0.178, 0.139, 0.5, -0.201])
    {
        *float_mut(&mut out, distance, k) += dx;
    }
    caught(
        r,
        &out,
        "crh_sal: five distances along a null vector of the sums",
    );
    // In every case, mode and float column: +1e-6 and -1e-6 at two rows.
    for (name, r) in all_runs(&results) {
        let columns = float_columns(&r.out, &r.reference);
        for (c, column) in columns.iter().enumerate() {
            let finite: Vec<usize> = (0..column.len())
                .filter(|&k| column[k].is_finite())
                .collect();
            if finite.len() < 2 {
                continue;
            }
            let (i, j) = (finite[finite.len() / 3], finite[2 * finite.len() / 3]);
            let mut out = r.out.clone();
            *float_mut(&mut out, c, i) += 1e-6;
            *float_mut(&mut out, c, j) -= 1e-6;
            caught(
                r,
                &out,
                &format!("{name}: {}[{i}] +1e-6, [{j}] -1e-6", FLOAT_NAMES[c]),
            );
        }
    }
}

/// Value `k` of float column `c` of `out` ([`FLOAT_NAMES`]).
fn float_mut(out: &mut Locations, c: usize, k: usize) -> &mut f64 {
    match c {
        0 => &mut out.origin_time[k],
        1 => &mut out.latitude[k],
        2 => &mut out.longitude[k],
        3 => &mut out.depth[k],
        4 => &mut out.model_depth[k],
        5 => &mut out.depth_datum[k],
        6 => &mut out.rms[k],
        7 => &mut out.erh[k],
        8 => &mut out.erz[k],
        9 => &mut out.gap[k],
        10 => &mut out.min_distance[k],
        11 => &mut out.trial_depth[k],
        12 => &mut out.error_axis_length.as_slice_mut().unwrap()[k],
        13 => &mut out.error_axis_azimuth.as_slice_mut().unwrap()[k],
        14 => &mut out.error_axis_dip.as_slice_mut().unwrap()[k],
        15 => &mut out.covariance.as_slice_mut().unwrap()[k],
        16 => &mut out.singular_values.as_slice_mut().unwrap()[k],
        17 => &mut out.pick_residual[k],
        18 => &mut out.pick_weight[k],
        19 => &mut out.pick_distance[k],
        20 => &mut out.pick_azimuth[k],
        21 => &mut out.pick_takeoff[k],
        22 => &mut out.pick_travel_time[k],
        23 => &mut out.pick_delay[k],
        24 => &mut out.pick_importance[k],
        _ => unreachable!("{c} is not a float column"),
    }
}

/// `out` with values `i` and `j` of float column `c` swapped.
fn swapped(out: &Locations, c: usize, i: usize, j: usize) -> Locations {
    let mut out = out.clone();
    let (x, y) = (*float_mut(&mut out, c, i), *float_mut(&mut out, c, j));
    *float_mut(&mut out, c, i) = y;
    *float_mut(&mut out, c, j) = x;
    out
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
/// leave [`linear_sum`] unchanged: `j - i == l - k`, values `a` at `i` and
/// `l` and `b` at `j` and `k` (at least 1e-4 apart, a real change), so the
/// swaps move the sum by `(b - a) / n * (j - i)` and back. None if the
/// column has no such rows.
fn cancelling_double_swap(column: &[f64]) -> Option<(usize, usize, usize, usize)> {
    let n = column.len();
    for d in 1..n.min(64) {
        // Pairs (k, k + d) by their values.
        let mut pairs: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
        for k in 0..n - d {
            let (a, b) = (column[k], column[k + d]);
            if a.is_finite() && b.is_finite() && (a - b).abs() >= 1e-4 {
                pairs.entry((a.to_bits(), b.to_bits())).or_default().push(k);
            }
        }
        let mut keys: Vec<_> = pairs.keys().copied().collect();
        keys.sort_unstable();
        for (a, b) in keys {
            let Some(other) = pairs.get(&(b, a)) else {
                continue;
            };
            for &i in &pairs[&(a, b)] {
                if let Some(&k) = other.iter().find(|&&k| k.abs_diff(i) > d) {
                    return Some((i, i + d, k, k + d));
                }
            }
        }
    }
    None
}

#[test]
fn pins_catch_reordered_rows() {
    // Values moved between rows fail the pins in every case and mode: the
    // event rows reversed, the pick rows reversed, two values of each
    // column swapped, and double swaps that leave a position-weighted sum
    // unchanged.
    let results = run_cases();
    let mut double_swaps = 0;
    for (name, r) in all_runs(&results) {
        let n = r.out.status.len();
        let order: Vec<usize> = (0..n).rev().collect();
        caught(
            r,
            &events_in_order(&r.out, &order),
            &format!("{name}: reversed events"),
        );
        caught(
            r,
            &picks_reversed(&r.out),
            &format!("{name}: reversed picks"),
        );
        let columns = float_columns(&r.out, &r.reference);
        for (c, column) in columns.iter().enumerate() {
            let finite: Vec<usize> = (0..column.len())
                .filter(|&k| column[k].is_finite())
                .collect();
            let Some(&i) = finite.first() else { continue };
            if let Some(&j) = finite.iter().rev().find(|&&j| column[j] != column[i]) {
                let what = format!("{name}: {}[{i}] and [{j}] swapped", FLOAT_NAMES[c]);
                caught(r, &swapped(&r.out, c, i, j), &what);
            }
            if let Some((i, j, k, l)) = cancelling_double_swap(column) {
                let out = swapped(&swapped(&r.out, c, i, j), c, k, l);
                let moved = float_columns(&out, &r.reference);
                let (before, after) = (linear_sum(column), linear_sum(&moved[c]));
                assert!(
                    (after - before).abs() <= tolerance(before),
                    "{name}: not a cancelling double swap"
                );
                let what = format!("{name}: {} double swap {i}-{j}, {k}-{l}", FLOAT_NAMES[c]);
                caught(r, &out, &what);
                double_swaps += 1;
            }
        }
    }
    // Columns with repeated values (delays, rounded values) have such swaps.
    assert!(double_swaps >= 14, "only {double_swaps} double swaps found");
}

/// `out` with its event rows in `order` (pick rows unchanged).
fn events_in_order(out: &Locations, order: &[usize]) -> Locations {
    let mut new = out.clone();
    let n = order.len();
    macro_rules! rows {
        ($($f:ident),*) => {$(
            new.$f = order.iter().map(|&e| out.$f[e].clone()).collect();
        )*};
    }
    rows!(
        status,
        invalid_pick,
        origin_time,
        latitude,
        longitude,
        depth,
        model_depth,
        depth_datum,
        datum_stations,
        rms,
        erh,
        erz,
        n_weighted,
        n_s_weighted,
        n_valid,
        gap,
        min_distance,
        iterations,
        n_free,
        remark,
        quality,
        stopped_far,
        trial_depth
    );
    macro_rules! blocks {
        ($($f:ident),*) => {$(
            let width = out.$f.len() / n;
            let src = out.$f.as_slice().unwrap();
            let dst = new.$f.as_slice_mut().unwrap();
            for (i, &e) in order.iter().enumerate() {
                dst[i * width..(i + 1) * width].copy_from_slice(&src[e * width..(e + 1) * width]);
            }
        )*};
    }
    blocks!(
        error_axis_length,
        error_axis_azimuth,
        error_axis_dip,
        covariance,
        singular_values
    );
    new
}

/// `out` with its pick rows reversed (event rows unchanged).
fn picks_reversed(out: &Locations) -> Locations {
    let mut new = out.clone();
    macro_rules! reverse {
        ($($f:ident),*) => {$( new.$f.reverse(); )*};
    }
    reverse!(
        pick_residual,
        pick_weight,
        pick_distance,
        pick_azimuth,
        pick_takeoff,
        pick_travel_time,
        pick_delay,
        pick_importance,
        pick_skipped
    );
    new
}
