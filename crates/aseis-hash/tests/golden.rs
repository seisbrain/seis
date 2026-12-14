//! Golden results: every column of `focal_mechanisms`' output on fixed
//! synthetic data sets: polarities only and with S/P ratios, given rays and
//! takeoff tables, several grid spacings, events with 0, 1 and 8
//! observations, in the default and the legacy mode. The differential tests
//! only bound the results; these pin them.
//!
//! Each case is checked three ways (PORTING.md, "Golden results"):
//!
//! - one thread gives the same as all threads, bit for bit (always);
//! - elementwise pins: every value of every column against the case's
//!   fixture in `tests/data/golden/<case>.tsv` (always). Integer and
//!   quality values must be equal, NaN must be NaN, and other floats must
//!   be within [`tolerance`];
//! - exact digests [`GOLDEN`] of every column, bit for bit, only when
//!   ``ASEIS_GOLDEN_EXACT`` is on (set, not empty, not ``0``) on linux
//!   x86-64; otherwise a mismatch prints a note, and setting it on another
//!   platform prints that the exact check was skipped. Other math libraries
//!   (or glibc's non-FMA code path) change the last bits of some results.
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! ``ASEIS_GOLDEN_EXACT=1`` on linux x86-64; without it the pins prove
//! every value stayed within [`tolerance`].
//!
//! A change meant to alter results must update the fixtures and the
//! digests: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test -p aseis-hash --test golden -- --nocapture
//! ```
//!
//! which rewrites the fixtures and prints [`GOLDEN`]; replace it with the
//! printed table, stating in the change why the results moved. The digests
//! were generated from the crate before the fit kernels (commit fdbfd96,
//! with this file copied into its `tests/`) and have not changed since. Run
//! with `ASEIS_HASH_KERNEL=baseline` as well to cover the baseline build of
//! the kernels on an AVX2 machine.

mod common;

use std::io::Write;

use aseis_hash::{FocalMechanisms, HashParams, TakeoffTable};
use common::{Event, Flat, Obs, model_paths, synthetic_amp, synthetic_given, tables};

/// FNV-1a, a fixed hash with no dependency.
struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn f64s(&mut self, v: &[f64]) {
        for x in v {
            self.bytes(&x.to_bits().to_le_bytes());
        }
    }
    fn i64s(&mut self, v: &[i64]) {
        for x in v {
            self.bytes(&x.to_le_bytes());
        }
    }
}

/// The integer and text columns of `out` (the discrete results).
fn discrete_columns(out: &FocalMechanisms) -> [&[i64]; 11] {
    [
        &out.failure,
        &out.n_polarities,
        &out.n_sp_ratios,
        &out.n_acceptable,
        &out.n_depth_above_table,
        &out.n_depth_below_table,
        &out.invalid_observation,
        &out.solution_event,
        &out.acceptable_event,
        &out.used_event,
        &out.used_observation,
    ]
}

/// Names of [`float_columns`], in order.
const FLOAT_NAMES: [&str; 16] = [
    "azimuthal_gap",
    "takeoff_gap",
    "strike",
    "dip",
    "rake",
    "fault_plane_uncertainty",
    "aux_plane_uncertainty",
    "probability",
    "misfit_fraction",
    "sp_misfit",
    "station_distribution_ratio",
    "acceptable_strike",
    "acceptable_dip",
    "acceptable_rake",
    "used_azimuth",
    "used_takeoff",
];

/// The floating-point columns of `out`, named by [`FLOAT_NAMES`].
fn float_columns(out: &FocalMechanisms) -> [&[f64]; 16] {
    [
        &out.azimuthal_gap,
        &out.takeoff_gap,
        &out.strike,
        &out.dip,
        &out.rake,
        &out.fault_plane_uncertainty,
        &out.aux_plane_uncertainty,
        &out.probability,
        &out.misfit_fraction,
        &out.sp_misfit,
        &out.station_distribution_ratio,
        &out.acceptable_strike,
        &out.acceptable_dip,
        &out.acceptable_rake,
        &out.used_azimuth,
        &out.used_takeoff,
    ]
}

/// Digest of every column of `out`, bit for bit.
fn digest(out: &FocalMechanisms) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    for c in discrete_columns(out) {
        h.i64s(c);
    }
    for c in float_columns(out) {
        h.f64s(c);
    }
    h.bytes(&out.quality);
    h.bytes(&out.solution_quality);
    h.0
}

/// Names of [`discrete_columns`], in order.
const DISCRETE_NAMES: [&str; 11] = [
    "failure",
    "n_polarities",
    "n_sp_ratios",
    "n_acceptable",
    "n_depth_above_table",
    "n_depth_below_table",
    "invalid_observation",
    "solution_event",
    "acceptable_event",
    "used_event",
    "used_observation",
];

/// Integer columns by name.
type IntColumns = Vec<(&'static str, Vec<i64>)>;

/// Float columns by name.
type FloatColumns<'a> = Vec<(&'static str, &'a [f64])>;

/// A fixture: (mode, column) to its values, as text.
type Fixture = std::collections::HashMap<(String, String), Vec<String>>;

/// Every column of `out` by name: integer columns (quality letters as
/// their codes) and float columns.
fn named_columns(out: &FocalMechanisms) -> (IntColumns, FloatColumns<'_>) {
    let mut ints: Vec<(&str, Vec<i64>)> = DISCRETE_NAMES
        .iter()
        .zip(discrete_columns(out))
        .map(|(&n, c)| (n, c.to_vec()))
        .collect();
    for (n, c) in [
        ("quality", &out.quality),
        ("solution_quality", &out.solution_quality),
    ] {
        ints.push((n, c.iter().map(|&q| i64::from(q)).collect()));
    }
    let floats = FLOAT_NAMES
        .iter()
        .copied()
        .zip(float_columns(out))
        .collect();
    (ints, floats)
}

const MODES: [&str; 2] = ["default", "legacy"];

/// Path of the fixture of case `name`.
fn fixture_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/golden")
        .join(format!("{name}.tsv"))
}

/// The fixture text of both modes of a case: one line per mode and column,
/// `mode<TAB>column<TAB>values` with values tab-separated, floats in their
/// shortest round-trip form (`NaN` for NaN).
fn fixture_text(outs: &[FocalMechanisms; 2]) -> String {
    let mut text = String::new();
    for (mode, out) in MODES.iter().zip(outs) {
        let (ints, floats) = named_columns(out);
        for (name, c) in ints {
            let values: Vec<String> = c.iter().map(i64::to_string).collect();
            text += &format!("{mode}\t{name}\t{}\n", values.join("\t"));
        }
        for (name, c) in floats {
            let values: Vec<String> = c.iter().map(|x| format!("{x:?}")).collect();
            text += &format!("{mode}\t{name}\t{}\n", values.join("\t"));
        }
    }
    text
}

/// The fixture of a case: (mode, column) to its values, as text.
fn read_fixture(name: &str) -> Fixture {
    let path = fixture_path(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .map(|line| {
            let mut fields = line.split('\t').map(str::to_owned);
            let mode = fields.next().unwrap();
            let column = fields
                .next()
                .unwrap_or_else(|| panic!("{name}: bad line {line:?}"));
            ((mode, column), fields.collect())
        })
        .collect()
}

/// Absolute tolerance of a pinned float of value `want`: 1e-9 plus 1e-13
/// of the value (at most 1.04e-9: the pinned floats are at most 360 in
/// magnitude). Other math libraries moved single values by at most 5.7e-14
/// (PORTING.md, "Golden results"), and a change of 1e-6 in any one value
/// exceeds the tolerance ([`pins_catch_a_change_of_one_millionth`]).
fn tolerance(want: f64) -> f64 {
    1e-9 + 1e-13 * want.abs()
}

/// Whether float `got` matches the pinned `want`: both NaN, equal, or
/// within [`tolerance`].
fn float_matches(got: f64, want: f64) -> bool {
    (got.is_nan() && want.is_nan()) || got == want || (got - want).abs() <= tolerance(want)
}

/// The mismatches of `out` (mode `mode` of a case) against its fixture,
/// as messages naming the column, the row and both values (none: it
/// matches).
fn check_pins(out: &FocalMechanisms, mode: &str, fixture: &Fixture) -> Vec<String> {
    let mut bad = Vec::new();
    let pinned = |column: &str| {
        fixture
            .get(&(mode.to_owned(), column.to_owned()))
            .unwrap_or_else(|| panic!("no fixture for {mode} {column}"))
    };
    let (ints, floats) = named_columns(out);
    for (name, c) in &ints {
        let want: Vec<i64> = pinned(name).iter().map(|v| v.parse().unwrap()).collect();
        if c.len() != want.len() {
            bad.push(format!("{name}: {} rows != {}", c.len(), want.len()));
            continue;
        }
        for (row, (got, want)) in c.iter().zip(&want).enumerate() {
            if got != want {
                bad.push(format!("{name}[{row}]: {got} != {want}"));
            }
        }
    }
    for (name, c) in &floats {
        let want: Vec<f64> = pinned(name).iter().map(|v| v.parse().unwrap()).collect();
        if c.len() != want.len() {
            bad.push(format!("{name}: {} rows != {}", c.len(), want.len()));
            continue;
        }
        for (row, (&got, &want)) in c.iter().zip(&want).enumerate() {
            if !float_matches(got, want) {
                bad.push(format!("{name}[{row}]: {got:?} != {want:?}"));
            }
        }
    }
    bad
}

/// The first few of `bad`, and how many there are.
fn first_few(bad: &[String]) -> String {
    let shown: Vec<&str> = bad.iter().take(8).map(String::as_str).collect();
    format!("{} mismatch(es), the first: {shown:#?}", bad.len())
}

/// Whether exact digests are asserted: ``ASEIS_GOLDEN_EXACT`` is set (not
/// empty, not "0") on linux x86-64, the platform they were made on. Set
/// elsewhere, it is ignored with a note.
fn exact_golden() -> bool {
    let on = std::env::var("ASEIS_GOLDEN_EXACT").is_ok_and(|v| !v.is_empty() && v != "0");
    let platform = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    if on && !platform {
        note(
            "ASEIS_GOLDEN_EXACT is set, but exact digests are only checked on linux \
             x86-64: the exact check was skipped",
        );
    }
    on && platform
}

/// Write `message` as a note straight to stderr (the test harness
/// captures eprintln! of a test that passes).
fn note(message: &str) {
    let line = format!("note: {message}\n");
    std::io::stderr().write_all(line.as_bytes()).unwrap();
}

/// How a case gets its rays.
#[derive(Clone, Copy)]
enum Rays {
    Given,
    /// Takeoff tables of the first two vendored models.
    Tables,
}

/// A golden case: events, the ray source and the parameters.
struct Golden {
    name: &'static str,
    events: Vec<Event>,
    rays: Rays,
    params: HashParams,
}

/// Events with 0, 1 and 8 observations, the first few of ``template``.
fn small_events(template: &Event) -> Vec<Event> {
    [0, 1, 8]
        .map(|n| Event::new(8.0, 2.0, template.obs[..n].to_vec()))
        .into()
}

fn cases() -> Vec<Golden> {
    let base = HashParams {
        n_trials: 8,
        max_output: 40,
        seed: 17,
        ..HashParams::default()
    };
    let (mut given, _) = synthetic_given(11, 12, (8, 30), 0.1, 0.3, (5.0, 5.0));
    let (mut amp, _) = synthetic_amp(12, 8, 12, 8, 0.1, 0.2);
    let small_pol = small_events(&given[0]);
    let small_amp = {
        // Ratios first, so the 1-observation event is an S/P ratio.
        let mut e = amp[0].clone();
        e.obs.rotate_right(4);
        small_events(&e)
    };
    given.extend(small_pol.iter().cloned());
    amp.extend(small_amp.iter().cloned());
    // An event whose rays lie on the axes: products are exactly zero.
    let axes: Vec<Obs> = (0..12)
        .map(|k| {
            let pol = if k % 3 == 0 { -1 } else { 1 };
            Obs::new(
                90.0 * (k % 4) as f64,
                [0.0, 90.0, 180.0][k % 3],
                0.0,
                0.0,
                30.0,
                pol,
                0,
                0.0,
            )
        })
        .collect();
    given.push(Event::new(10.0, 1.0, axes));
    let open = HashParams {
        min_observations: 1,
        max_azimuthal_gap: 360.0,
        max_takeoff_gap: 180.0,
        ..base.clone()
    };
    vec![
        Golden {
            name: "polarity_5",
            events: given.clone(),
            rays: Rays::Given,
            params: base.clone(),
        },
        Golden {
            name: "polarity_7_tables",
            events: given.clone(),
            rays: Rays::Tables,
            params: HashParams {
                grid_spacing: 7.0,
                ..base.clone()
            },
        },
        Golden {
            name: "polarity_13_small",
            events: small_pol,
            rays: Rays::Given,
            params: HashParams {
                grid_spacing: 13.0,
                ..open.clone()
            },
        },
        Golden {
            name: "amplitude_5",
            events: amp.clone(),
            rays: Rays::Given,
            params: HashParams {
                use_sp_ratios: true,
                ..base.clone()
            },
        },
        Golden {
            name: "amplitude_7_tables",
            events: amp,
            rays: Rays::Tables,
            params: HashParams {
                use_sp_ratios: true,
                grid_spacing: 7.0,
                ..base.clone()
            },
        },
        Golden {
            name: "amplitude_20_small",
            events: small_amp,
            rays: Rays::Given,
            params: HashParams {
                use_sp_ratios: true,
                grid_spacing: 20.0,
                ..open.clone()
            },
        },
    ]
}

/// Digests of the default and the legacy mode of each case, bit for bit.
const GOLDEN: &[(&str, [u64; 2])] = &[
    ("polarity_5", [0xf3ca1237d3c369aa, 0x033f57508c88a4e8]),
    (
        "polarity_7_tables",
        [0x3254b2ae32bb5ba8, 0xbce80cd8ff849f4d],
    ),
    (
        "polarity_13_small",
        [0x279bf6bb03fb7545, 0x597f024a2f6ffdc6],
    ),
    ("amplitude_5", [0xc46b5f68d78a1cf8, 0x05b0575591101428]),
    (
        "amplitude_7_tables",
        [0xff16967630b1eb49, 0x5a967a0b92f4dc30],
    ),
    (
        "amplitude_20_small",
        [0x31de94fa928bfdf1, 0x658a07a681377872],
    ),
];

/// The output of every case, default and legacy mode, after checking that
/// one thread gives the same as all threads (bit for bit).
fn run_cases() -> Vec<(&'static str, [FocalMechanisms; 2])> {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let models: Vec<TakeoffTable> = tables(&model_paths()[..2]);
    let models: Vec<&TakeoffTable> = models.iter().collect();
    cases()
        .into_iter()
        .map(|case| {
            let flat = Flat::new(&case.events);
            let outs = [false, true].map(|legacy| {
                let p = HashParams {
                    legacy_hash_v12: legacy,
                    ..case.params.clone()
                };
                let run = || {
                    let rays = match case.rays {
                        Rays::Given => flat.given(),
                        Rays::Tables => flat.tables(&models),
                    };
                    aseis_hash::focal_mechanisms(&flat.observations(), &flat.events(), &rays, &p)
                        .unwrap()
                };
                let out = run();
                assert!(!out.strike.is_empty(), "{}: no mechanisms", case.name);
                assert_eq!(
                    digest(&one.install(run)),
                    digest(&out),
                    "{} legacy={legacy}: one thread differs from all threads",
                    case.name
                );
                out
            });
            (case.name, outs)
        })
        .collect()
}

#[test]
fn outputs_match_golden_results() {
    let results = run_cases();
    if std::env::var_os("ASEIS_GOLDEN_PRINT").is_some() {
        for (name, outs) in &results {
            let path = fixture_path(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, fixture_text(outs)).unwrap();
        }
        println!("const GOLDEN: &[(&str, [u64; 2])] = &[");
        for (name, [d, l]) in &results {
            println!(
                "    (\"{name}\", [{:#018x}, {:#018x}]),",
                digest(d),
                digest(l)
            );
        }
        println!("];");
    }
    assert_eq!(results.len(), GOLDEN.len());
    let exact = exact_golden();
    for ((name, outs), (golden_name, golden)) in results.iter().zip(GOLDEN) {
        assert_eq!(name, golden_name);
        let fixture = read_fixture(name);
        assert_eq!(fixture.len(), 2 * 29, "{name}: columns of the fixture");
        for (mode, out) in MODES.iter().zip(outs) {
            let bad = check_pins(out, mode, &fixture);
            assert!(bad.is_empty(), "{name} {mode}: {}", first_few(&bad));
        }
        let digests = outs.each_ref().map(digest);
        if digests == *golden {
            continue;
        }
        let message = format!(
            "{name}: exact digests {digests:x?} differ from {golden:x?} (not checked \
             without ASEIS_GOLDEN_EXACT; see the module documentation)"
        );
        assert!(!exact, "{message}");
        note(&message);
    }
}

#[test]
fn pins_catch_a_change_of_one_millionth() {
    // A change of 1e-6 in any one value of any float column, and of any
    // integer or quality value, fails the pins, naming it.
    let results = run_cases();
    // The amplitude case has finite values in every column.
    let (name, [out, _]) = &results[3];
    assert_eq!(*name, "amplitude_5");
    let fixture = read_fixture(name);
    assert!(check_pins(out, "default", &fixture).is_empty());
    for column in 0..FLOAT_NAMES.len() {
        let mut changed = out.clone();
        let mut cols = float_columns_mut(&mut changed);
        let c = &mut cols[column];
        let k = c.iter().rposition(|x| x.is_finite());
        let k = k.unwrap_or_else(|| panic!("{}: no finite value", FLOAT_NAMES[column]));
        c[k] += 1e-6;
        let bad = check_pins(&changed, "default", &fixture);
        assert_eq!(bad.len(), 1, "{}: {bad:?}", FLOAT_NAMES[column]);
        assert!(bad[0].starts_with(&format!("{}[{k}]: ", FLOAT_NAMES[column])));
    }
    // A value that becomes NaN, and one that stops being NaN.
    let mut changed = out.clone();
    let k = changed
        .sp_misfit
        .iter()
        .position(|x| x.is_finite())
        .unwrap();
    changed.sp_misfit[k] = f64::NAN;
    assert_eq!(check_pins(&changed, "default", &fixture).len(), 1);
    // NaN matches only NaN (no golden output has one; the fixtures write
    // and read it as `NaN`).
    let nan = f64::NAN;
    assert!(float_matches(nan, nan));
    assert!(!float_matches(0.0, nan) && !float_matches(nan, 0.0));
    let text = format!("{nan:?}");
    assert!(text == "NaN" && text.parse::<f64>().unwrap().is_nan());
    let mut changed = out.clone();
    changed.n_acceptable[0] += 1;
    assert_eq!(check_pins(&changed, "default", &fixture).len(), 1);
    let mut changed = out.clone();
    changed.solution_quality[0] ^= 1;
    assert_eq!(check_pins(&changed, "default", &fixture).len(), 1);
    let mut changed = out.clone();
    changed.used_takeoff.pop();
    let bad = check_pins(&changed, "default", &fixture);
    assert!(
        bad.len() == 1 && bad[0].starts_with("used_takeoff: "),
        "{bad:?}"
    );
}

#[test]
fn pins_catch_reordered_rows() {
    // Values moved between rows, with every column's values unchanged as a
    // set, fail the pins in every case and mode, at each moved value.
    for (name, outs) in run_cases() {
        let fixture = read_fixture(name);
        for (mode, out) in MODES.iter().zip(&outs) {
            // Each event's acceptable mechanisms in reverse order.
            let mut changed = out.clone();
            for col in [
                &mut changed.acceptable_strike,
                &mut changed.acceptable_dip,
                &mut changed.acceptable_rake,
            ] {
                let ev = &out.acceptable_event;
                let mut start = 0;
                while start < ev.len() {
                    let end = start + ev[start..].iter().take_while(|&&e| e == ev[start]).count();
                    col[start..end].reverse();
                    start = end;
                }
            }
            let moved = [
                (&changed.acceptable_strike, &out.acceptable_strike),
                (&changed.acceptable_dip, &out.acceptable_dip),
                (&changed.acceptable_rake, &out.acceptable_rake),
            ]
            .iter()
            .map(|(a, b)| {
                a.iter()
                    .zip(b.iter())
                    .filter(|&(&x, &y)| !float_matches(x, y))
                    .count()
            })
            .sum::<usize>();
            let bad = check_pins(&changed, mode, &fixture);
            assert_eq!(bad.len(), moved, "{name} {mode}: {bad:?}");
            // The strikes of the first solutions of two events swapped.
            let firsts: Vec<usize> = (0..out.solution_event.len())
                .filter(|&k| k == 0 || out.solution_event[k] != out.solution_event[k - 1])
                .collect();
            if let [a, .., b] = firsts[..] {
                let mut changed = out.clone();
                changed.strike.swap(a, b);
                assert_ne!(changed.strike, out.strike, "{name}");
                let bad = check_pins(&changed, mode, &fixture);
                assert_eq!(bad.len(), 2, "{name} {mode}: {bad:?}");
            }
        }
    }
}

#[test]
fn pins_catch_swaps_that_cancel_in_weighted_sums() {
    // Two swaps whose changes cancel in a position-weighted sum (found by
    // review): acceptable_strike rows 0 and 126, and 1 and 92, of
    // polarity_5 in the default mode.
    let results = run_cases();
    let (name, [out, _]) = &results[0];
    assert_eq!(*name, "polarity_5");
    let s = &out.acceptable_strike;
    assert_eq!(
        [s[0], s[126], s[1], s[92]],
        [355.0, 294.99999999999994, 6.9230769230768665, 90.0]
    );
    let weighted = |c: &[f64]| -> f64 {
        let n = c.len() as f64;
        c.iter()
            .enumerate()
            .map(|(k, x)| (1.0 + k as f64 / n) * x)
            .sum()
    };
    let mut changed = out.clone();
    changed.acceptable_strike.swap(0, 126);
    changed.acceptable_strike.swap(1, 92);
    assert_eq!(weighted(&changed.acceptable_strike), weighted(s));
    let bad = check_pins(&changed, "default", &read_fixture(name));
    let rows: Vec<&str> = bad.iter().map(|m| m.split(':').next().unwrap()).collect();
    assert_eq!(
        rows,
        [
            "acceptable_strike[0]",
            "acceptable_strike[1]",
            "acceptable_strike[92]",
            "acceptable_strike[126]"
        ]
    );
}

/// [`float_columns`], mutable.
fn float_columns_mut(out: &mut FocalMechanisms) -> [&mut Vec<f64>; 16] {
    [
        &mut out.azimuthal_gap,
        &mut out.takeoff_gap,
        &mut out.strike,
        &mut out.dip,
        &mut out.rake,
        &mut out.fault_plane_uncertainty,
        &mut out.aux_plane_uncertainty,
        &mut out.probability,
        &mut out.misfit_fraction,
        &mut out.sp_misfit,
        &mut out.station_distribution_ratio,
        &mut out.acceptable_strike,
        &mut out.acceptable_dip,
        &mut out.acceptable_rake,
        &mut out.used_azimuth,
        &mut out.used_takeoff,
    ]
}
