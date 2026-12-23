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
//!   ``SEIS_GOLDEN_EXACT`` is on ([`seis_testsupport::env::flag`]) on linux
//!   x86-64; otherwise a mismatch prints a note. Other math libraries (or
//!   glibc's non-FMA code path) change the last bits of some results.
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! ``SEIS_GOLDEN_EXACT=1`` on linux x86-64; without it the pins prove the
//! results stayed within [`tolerance`].
//!
//! A change meant to alter results must update both: run
//!
//! ```text
//! SEIS_GOLDEN_PRINT=1 cargo test -p seis-hypoinverse --test golden -- --nocapture
//! ```
//!
//! (on by the same rule as ``SEIS_GOLDEN_EXACT``), which rewrites the
//! fixtures and prints [`GOLDEN`] (replace it with the printed table),
//! stating in the change why the results moved. The digests were generated
//! from the crate before the kernel optimizations (commit 0893d745). Only
//! the default mode of `crh_header_trial` has changed since: free trial
//! depths near a layer top start below it (`PORTING.md`).

mod common;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use common::synth::{self, SynthTrial};
use seis_hypoinverse::formats::TrialSource;
use seis_hypoinverse::{
    Config, CrustModel, GradientOverHalfspace, LinearGradient, Locations, VelocityModel,
};
use seis_testsupport::env::flag;
use seis_testsupport::pins::Pins;
use seis_testsupport::{Fnv, exact_golden, note, on_threads, read_gz, write_gz};

/// Digest of every column of `out`, bit for bit.
fn digest(out: &Locations) -> u64 {
    let mut h = Fnv::new();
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
    h.finish()
}

/// The pins of `out`: every value of every column, matrices flattened row
/// by row. Origin times are taken relative to `reference` (each event's
/// first pick time, within a minute of it): the difference is exact, and
/// pinned within [`ORIGIN_TIME_TOLERANCE`].
fn pins(out: &Locations, reference: &[f64]) -> Pins {
    let mut p = Pins::default();
    p.exact("status", &out.status);
    p.exact("invalid_pick", &out.invalid_pick);
    p.exact("datum_stations", &out.datum_stations);
    p.exact("n_weighted", &out.n_weighted);
    p.exact("n_s_weighted", &out.n_s_weighted);
    p.exact("n_valid", &out.n_valid);
    p.exact("iterations", &out.iterations);
    p.exact("n_free", &out.n_free);
    p.exact("remark", &out.remark);
    p.exact("quality", &out.quality);
    p.exact("stopped_far", &out.stopped_far);
    p.exact("pick_skipped", &out.pick_skipped);
    let origin_time = out.origin_time.iter().zip(reference);
    let origin_time: Vec<f64> = origin_time.map(|(t, r)| t - r).collect();
    for (name, v) in [
        ("origin_time", &origin_time[..]),
        ("latitude", &out.latitude),
        ("longitude", &out.longitude),
        ("depth", &out.depth),
        ("model_depth", &out.model_depth),
        ("depth_datum", &out.depth_datum),
        ("rms", &out.rms),
        ("erh", &out.erh),
        ("erz", &out.erz),
        ("gap", &out.gap),
        ("min_distance", &out.min_distance),
        ("trial_depth", &out.trial_depth),
        (
            "error_axis_length",
            out.error_axis_length.as_slice().unwrap(),
        ),
        (
            "error_axis_azimuth",
            out.error_axis_azimuth.as_slice().unwrap(),
        ),
        ("error_axis_dip", out.error_axis_dip.as_slice().unwrap()),
        ("covariance", out.covariance.as_slice().unwrap()),
        ("singular_values", out.singular_values.as_slice().unwrap()),
        ("pick_residual", &out.pick_residual),
        ("pick_weight", &out.pick_weight),
        ("pick_distance", &out.pick_distance),
        ("pick_azimuth", &out.pick_azimuth),
        ("pick_takeoff", &out.pick_takeoff),
        ("pick_travel_time", &out.pick_travel_time),
        ("pick_delay", &out.pick_delay),
        ("pick_importance", &out.pick_importance),
    ] {
        p.value(name, v);
    }
    p
}

/// Absolute tolerance of a pinned value `want` (all float columns but the
/// origin time): 1e-7 plus 1e-13 of its size. Other math libraries moved
/// values by at most 1.7e-9 (PORTING.md, "Golden results").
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

/// Tolerance of value `want` of float column `name`.
fn column_tolerance(name: &str, want: f64) -> f64 {
    if name == "origin_time" {
        ORIGIN_TIME_TOLERANCE
    } else {
        tolerance(want)
    }
}

/// The sections of a fixture by mode: the rows of [`Pins`] after a line
/// `mode <mode>`.
fn read_fixture(text: &str) -> HashMap<&str, Pins> {
    let sections = text.split("mode ").skip(1);
    sections
        .map(|section| {
            let (mode, rows) = section.split_once('\n').unwrap();
            (mode, Pins::read_rows(rows))
        })
        .collect()
}

/// The gzip-compressed fixture of case `name`.
fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/golden")
        .join(format!("{name}.txt.gz"))
}

const MODES: [&str; 2] = ["default", "legacy"];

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
    ("crh_header_trial", [0x147677248126f504, 0x2eb0546ee7286d9d]),
    ("crh_fixed_depth", [0x7c2a4e99c7318fd0, 0x446d437570cf5b30]),
];

/// The result of one case and mode, with the first pick time of each
/// event, its digest, its pins and those of its fixture.
struct Run {
    out: Locations,
    reference: Vec<f64>,
    digest: u64,
    got: Pins,
    want: Pins,
}

/// Every case, default and legacy mode, after checking that one thread
/// gives the same as all threads (bit for bit). With ``SEIS_GOLDEN_PRINT``
/// on ([`flag`]) the fixtures are written first.
fn run_cases() -> Vec<(&'static str, [Run; 2])> {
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
            let got = [false, true].map(|legacy| {
                let run = || synth::locate_data(&case.config, legacy, &case.model, data);
                let out = run();
                let d = digest(&out);
                assert_eq!(
                    digest(&on_threads(1, run)),
                    d,
                    "{} legacy={legacy}: one thread differs from all threads",
                    case.name
                );
                let p = pins(&out, &reference);
                (out, d, p)
            });
            let path = fixture_path(case.name);
            if flag("SEIS_GOLDEN_PRINT") {
                let mut text = format!(
                    "# Golden pins of case {} (tests/golden.rs), written by \
                     SEIS_GOLDEN_PRINT=1.\n",
                    case.name
                );
                for ((_, _, p), mode) in got.iter().zip(MODES) {
                    text.push_str(&format!("mode {mode}\n"));
                    p.write_rows(&mut text);
                }
                write_gz(&path, &text);
            }
            let text = read_gz(&path);
            let mut fixture = read_fixture(&text);
            let mut modes = MODES.iter();
            let runs = got.map(|(out, digest, got)| Run {
                out,
                reference: reference.clone(),
                digest,
                got,
                want: fixture.remove(modes.next().unwrap()).unwrap(),
            });
            (case.name, runs)
        })
        .collect()
}

/// [`run_cases`], once for all tests.
fn runs() -> &'static [(&'static str, [Run; 2])] {
    static RUNS: OnceLock<Vec<(&'static str, [Run; 2])>> = OnceLock::new();
    RUNS.get_or_init(run_cases)
}

#[test]
fn outputs_match_golden_results() {
    let results = runs();
    if flag("SEIS_GOLDEN_PRINT") {
        println!("const GOLDEN: &[(&str, [u64; 2])] = &[");
        for (name, [d, l]) in results {
            println!(
                "    (\"{name}\", [{:#018x}, {:#018x}]),",
                d.digest, l.digest
            );
        }
        println!("];");
    }
    assert_eq!(results.len(), GOLDEN.len());
    let exact = exact_golden();
    for ((name, runs), (golden_name, golden)) in results.iter().zip(GOLDEN) {
        assert_eq!(name, golden_name);
        for (r, mode) in runs.iter().zip(MODES) {
            let bad = r.got.mismatches(&r.want, column_tolerance);
            assert!(bad.is_empty(), "{name} {mode}: {bad:#?}");
        }
        let digests = runs.each_ref().map(|r| r.digest);
        if digests == *golden {
            continue;
        }
        let message = format!("{name}: exact digest differs");
        assert!(!exact, "{message}: {digests:x?} != {golden:x?}");
        note(&message);
    }
}

#[test]
fn pins_catch_changes() {
    // Every change of `assert_catches_changes` (1e-6 in a value, rows
    // reversed or swapped, changes that keep a column's sums) of every
    // column, in every case and mode. Columns with repeated values (delays,
    // rounded values) have swaps that cancel in position-weighted sums.
    let mut cancelling = 0;
    for (name, runs) in runs() {
        for (r, mode) in runs.iter().zip(MODES) {
            let case = format!("{name} {mode}");
            cancelling += r
                .got
                .assert_catches_changes(&case, &r.want, column_tolerance);
        }
    }
    assert!(cancelling >= 14, "only {cancelling} cancelling swaps");
}

#[test]
fn pins_hold_every_column_of_a_result() {
    // A change in the result itself reaches the pins: the last value of
    // each column, and changes found by review (2026-12-14) to pass the
    // earlier pins (256 sampled pick rows and 4 random-weight sums): two
    // delays outside the sample, and five distances moved along a null
    // vector of the sums.
    let (name, [r, _]) = &runs()[0];
    assert_eq!(*name, "crh_sal");
    let caught = |column: &str, out: &Locations| {
        let bad = pins(out, &r.reference).mismatches(&r.want, column_tolerance);
        let found = bad.len() == 1 && bad[0].starts_with(&format!("{column}["));
        assert!(found, "{column}: {bad:?}");
    };
    macro_rules! change_last {
        ($where:expr, $change:expr, $($column:ident)*) => {$(
            let mut out = r.out.clone();
            $change(out.$column.iter_mut().filter($where).last().unwrap());
            caught(stringify!($column), &out);
        )*};
    }
    change_last!(|x| x.is_finite(), |x: &mut f64| *x += 1e-6,
        origin_time latitude longitude depth model_depth depth_datum rms erh erz gap
        min_distance trial_depth error_axis_length error_axis_azimuth error_axis_dip
        covariance singular_values pick_residual pick_weight pick_distance pick_azimuth
        pick_takeoff pick_travel_time pick_delay pick_importance);
    change_last!(|_| true, |x: &mut i64| *x += 1,
        status invalid_pick datum_stations n_weighted n_s_weighted n_valid iterations n_free);
    change_last!(|_| true, |x: &mut u8| *x ^= 1, remark quality);
    change_last!(|_| true, |x: &mut bool| *x = !*x, stopped_far pick_skipped);
    let mut out = r.out.clone();
    out.pick_delay[5] += 1e-6;
    out.pick_delay[1231] -= 1e-6;
    caught("pick_delay", &out);
    let mut out = r.out.clone();
    let rows = [3, 610, 1198, 1797, 2397];
    for (k, dx) in rows.into_iter().zip([-0.127, -0.178, 0.139, 0.5, -0.201]) {
        out.pick_distance[k] += dx;
    }
    caught("pick_distance", &out);
}
