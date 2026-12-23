//! Golden results: the whole `Output` of `relocate_with_tables` and
//! `relocate_3d` on the small fixture and on synthetic data, with and
//! without bootstrap resamples, with table travel times and with volume and
//! distance grids (spacings that are powers of two and spacings that are
//! not); and the travel-time tables of a grid whose steps are not powers of
//! two. The differential tests only bound the results; these pin them.
//!
//! Each case is checked three ways (PORTING.md, "Golden results"):
//!
//! - one thread gives the same as all threads, bit for bit (Debug text;
//!   always);
//! - tolerance pins, from the gzip-compressed fixtures in
//!   `tests/data/golden/` (always): every value of every column of the
//!   output, element by element. Integer values (counts, indices, cluster
//!   numbers, the bytes of the warnings) match exactly, NaN matches NaN,
//!   and float values match within [`column_tolerance`]: 1000 times the
//!   column's change measured with other math libraries ([`NOISE`]), at
//!   least about 1000 ulps;
//! - exact digests [`GOLDEN`] (FNV-1a of the Debug text, every `f64` bit
//!   for bit), only when ``SEIS_GOLDEN_EXACT`` is on
//!   ([`seis_testsupport::env::flag`]) on linux x86-64; otherwise a mismatch prints a note. Other math
//!   libraries (or glibc's non-FMA code path) change the last bits of some
//!   results.
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! ``SEIS_GOLDEN_EXACT=1`` on linux x86-64; without it the pins prove the
//! results stayed within [`column_tolerance`]. A change of the arithmetic
//! that moves results by less than other math libraries do (e.g. `hypot`
//! for the square root of a sum of squares, 1e-15 here) passes the pins:
//! only the exact digests catch it.
//!
//! A change meant to alter results must update both: run
//!
//! ```text
//! SEIS_GOLDEN_PRINT=1 cargo test --release -p seis-growclust --test golden -- --nocapture
//! ```
//!
//! (on by the same rule as ``SEIS_GOLDEN_EXACT``), which rewrites the
//! fixtures and prints [`GOLDEN`] (replace it with the printed table),
//! stating in the change why the results moved. The digests were generated
//! from the port before the optimizations described under "Performance" in
//! `PORTING.md` and have not changed since, nor with the migration onto the
//! shared core (PORTING.md, "Migration onto the shared core"), but for the two
//! "small" cases with resamples, whose uncertainties leave out the resamples
//! in which an event was alone (PORTING.md, deviation 10a).

mod common;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use common::three_d::{self, Scenario};
use common::{SynthSpec, example_model, example_tables, synthetic};
use ndarray::Array3;
use seis_growclust::io::read_control_inputs;
use seis_growclust::{
    Config, Datum, GridKind, GridValues, GrowClust3DOptions, Output, StationGrids, TravelTimeGrid,
    TravelTimeModel, TravelTimeTables, relocate_3d, relocate_with_tables,
};
use seis_testsupport::env::flag;
use seis_testsupport::pins::Pins;
use seis_testsupport::{exact_golden, fnv, note, on_threads, read_gz, write_gz};

/// The digests, by case name (checked with ``SEIS_GOLDEN_EXACT`` on).
const GOLDEN: &[(&str, u64)] = &[
    ("tables 0.7/1.3", 0x1ff97acb507c95af),
    ("small 1-D nboot 0", 0x669c40f9b2aaa82b),
    ("small 3-D tables nboot 0", 0x6cb13171c3e25ef9),
    ("small 1-D nboot 4", 0x5360fc5ef0c42d39),
    ("small 3-D tables nboot 4", 0x897e38b4476ca355),
    ("synthetic 1-D nboot 0", 0x2a0b5dd88edd2476),
    ("synthetic 1-D nboot 3", 0x2bc58e20ed5242cf),
    ("synthetic 3-D volume nboot 0", 0x0db7361f9f2ad9b9),
    ("synthetic 3-D volume nboot 3", 0x5d119c3519d5808c),
    (
        "synthetic 3-D volume 0.3/0.35/0.55 nboot 0",
        0xdafe477e24e2bc1a,
    ),
    (
        "synthetic 3-D volume 0.3/0.35/0.55 nboot 3",
        0x7699224ea3dbb7ea,
    ),
    ("synthetic 3-D distance nboot 0", 0x1decf9f8d50b28e0),
    ("synthetic 3-D distance nboot 3", 0x85a48e99175cafc0),
];

/// The largest change of each float column measured with other math
/// libraries (glibc's non-FMA code path, `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`,
/// and OpenLibm, `LD_PRELOAD`) against the fixtures written on linux x86-64
/// with glibc, over all cases (PORTING.md, "Golden results"; printed by
/// ``SEIS_GOLDEN_NOISE=1``). Every float column must be listed.
const NOISE: &[(&str, f64)] = &[
    ("bootstrap.depth", 0.0),
    ("bootstrap.depth_mean", 0.0),
    ("bootstrap.lat", 2.1e-14),
    ("bootstrap.lat_mean", 2.8e-14),
    ("bootstrap.lon", 0.0),
    ("bootstrap.lon_mean", 0.0),
    ("bootstrap.size_mean", 0.0),
    ("bootstrap.time_offset", 4.3e-13),
    ("clusters.depth", 0.0),
    ("clusters.lat", 1.4e-14),
    ("clusters.lon", 0.0),
    ("clusters.time_offset", 8.3e-18),
    ("events.depth", 0.0),
    ("events.lat", 2.1e-14),
    ("events.lon", 0.0),
    ("events.mad_h", 6.9e-13),
    ("events.mad_t", 3.1e-13),
    ("events.mad_z", 0.0),
    ("events.rms", 1.2e-13),
    ("events.rms_p", 1.5e-13),
    ("events.rms_s", 3.3e-13),
    ("events.se_h", 5.2e-13),
    ("events.se_t", 2.1e-13),
    ("events.se_z", 0.0),
    ("events.time", 2.4e-14),
    ("events.time_offset", 2.4e-13),
    ("events.x_km", 1.8e-15),
    ("events.y_km", 1.1e-15),
    ("events.z_km", 0.0),
    ("fine.depth", 0.0),
    ("fine.range", 0.0),
    ("fine.vp", 0.0),
    ("fine.vs", 0.0),
    ("merges.ddep", 0.0),
    ("merges.distance", 9.8e-13),
    ("merges.dlat", 2.8e-14),
    ("merges.dlon", 0.0),
    ("merges.rmed", 3.3e-13),
    ("merges.rms", 1.1e-13),
    ("p.depth", 0.0),
    ("p.distance", 0.0),
    ("p.pmax", 0.0),
    ("p.time", 5.6e-13),
    ("s.depth", 0.0),
    ("s.distance", 0.0),
    ("s.pmax", 0.0),
    ("s.time", 1.0e-12),
    ("summary.residuals", 2.0e-14),
];

/// The tolerance of a column is this many times its measured noise ...
const NOISE_MARGIN: f64 = 1000.0;

/// ... and at least this (absolute) plus [`FLOOR_RELATIVE`] of the value,
/// about 1000 ulps, for columns where no change was measured.
const FLOOR_ABSOLUTE: f64 = 1e-12;
const FLOOR_RELATIVE: f64 = 1e-13;

/// Absolute tolerance of a pinned event time (s, relative to the event's
/// input time). Times are near 1.6e9 s, where one ulp is 2.4e-7 s, and the
/// difference from the input time is a whole number of those ulps: a libm
/// difference that rounds the other way moves it by one ulp (none was
/// measured). Two ulps (4.8e-7 s) and a margin; a change of 1e-6 s still
/// fails it, and the time offset itself (`events.time_offset`) is pinned
/// to its noise.
const TIME_TOLERANCE: f64 = 5e-7;

/// The float column whose values are times relative to the input times.
const TIME_COLUMN: &str = "events.time";

/// The measured noise of float column `name`.
fn noise(name: &str) -> f64 {
    NOISE
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no measured noise for column {name}"))
        .1
}

/// Tolerance of value `want` of float column `name`: [`NOISE_MARGIN`]
/// times the column's [`NOISE`], at least the floor.
fn column_tolerance(name: &str, want: f64) -> f64 {
    if name == TIME_COLUMN {
        return TIME_TOLERANCE;
    }
    (NOISE_MARGIN * noise(name)).max(FLOOR_ABSOLUTE + FLOOR_RELATIVE * want.abs())
}

/// Every column of `o`; event times relative to the input times `t0`.
fn output_pins(o: &Output, t0: &[f64]) -> Pins {
    let mut p = Pins::default();
    let e = &o.events;
    p.exact("events.event_index", &e.event_index);
    p.exact("events.cluster", &e.cluster);
    p.exact("events.cluster_size", &e.cluster_size);
    p.exact("events.n_pairs", &e.n_pairs);
    p.exact("events.n_dt_p", &e.n_dt_p);
    p.exact("events.n_dt_s", &e.n_dt_s);
    assert_eq!(e.time.len(), t0.len());
    let time: Vec<f64> = e.time.iter().zip(t0).map(|(t, r)| t - r).collect();
    p.value(TIME_COLUMN, &time);
    for (name, v) in [
        ("events.lat", &e.lat),
        ("events.lon", &e.lon),
        ("events.depth", &e.depth),
        ("events.time_offset", &e.time_offset),
        ("events.x_km", &e.x_km),
        ("events.y_km", &e.y_km),
        ("events.z_km", &e.z_km),
        ("events.rms", &e.rms),
        ("events.rms_p", &e.rms_p),
        ("events.rms_s", &e.rms_s),
        ("events.mad_h", &e.mad_h),
        ("events.mad_z", &e.mad_z),
        ("events.mad_t", &e.mad_t),
        ("events.se_h", &e.se_h),
        ("events.se_z", &e.se_z),
        ("events.se_t", &e.se_t),
    ] {
        p.value(name, v);
    }
    let c = &o.clusters;
    p.exact("clusters.size", &c.size);
    for (name, v) in [
        ("clusters.lat", &c.lat),
        ("clusters.lon", &c.lon),
        ("clusters.depth", &c.depth),
        ("clusters.time_offset", &c.time_offset),
    ] {
        p.value(name, v);
    }
    let m = &o.merges;
    for (name, v) in [
        ("merges.event1", &m.event1),
        ("merges.event2", &m.event2),
        ("merges.cluster", &m.cluster),
        ("merges.size1", &m.size1),
        ("merges.size2", &m.size2),
        ("merges.n_pairs", &m.n_pairs),
        ("merges.n_dt", &m.n_dt),
    ] {
        p.exact(name, v);
    }
    for (name, v) in [
        ("merges.dlat", &m.dlat),
        ("merges.dlon", &m.dlon),
        ("merges.ddep", &m.ddep),
        ("merges.distance", &m.distance),
        ("merges.rms", &m.rms),
        ("merges.rmed", &m.rmed),
    ] {
        p.value(name, v);
    }
    let s = &o.summary;
    let counts = [
        s.n_events,
        s.n_relocated,
        s.n_pairs,
        s.n_pairs_used,
        s.n_dt_p,
        s.n_dt_s,
    ];
    p.exact("summary.counts", &counts);
    p.exact("summary.n_clusters_min", &s.n_clusters_min);
    p.value(
        "summary.residuals",
        &[s.rms_p, s.rms_s, s.mean_res_p, s.mean_res_s, o.datum_km],
    );
    p.exact("warnings", o.warnings.join("\n").as_bytes());
    match &o.bootstrap {
        None => p.exact("bootstrap.nboot", &[0]),
        Some(b) => {
            p.exact("bootstrap.nboot", &[b.nboot]);
            for (name, v) in [
                ("bootstrap.cluster", &b.cluster),
                ("bootstrap.cluster_size", &b.cluster_size),
                ("bootstrap.size_min", &b.size_min),
                ("bootstrap.size_max", &b.size_max),
            ] {
                p.exact(name, v);
            }
            for (name, v) in [
                ("bootstrap.lat", &b.lat),
                ("bootstrap.lon", &b.lon),
                ("bootstrap.depth", &b.depth),
                ("bootstrap.time_offset", &b.time_offset),
                ("bootstrap.size_mean", &b.size_mean),
                ("bootstrap.lat_mean", &b.lat_mean),
                ("bootstrap.lon_mean", &b.lon_mean),
                ("bootstrap.depth_mean", &b.depth_mean),
            ] {
                p.value(name, v);
            }
        }
    }
    p
}

/// Every node and axis of the P and S tables and of the fine model.
fn table_pins(t: &TravelTimeTables) -> Pins {
    let mut p = Pins::default();
    for (phase, tab) in [("p", &t.p), ("s", &t.s)] {
        p.exact(&format!("{phase}.n_rays"), &[tab.n_rays]);
        p.value(&format!("{phase}.time"), &tab.time);
        p.value(&format!("{phase}.distance"), &tab.distance);
        p.value(&format!("{phase}.depth"), &tab.depth);
        p.value(&format!("{phase}.pmax"), &[tab.pmax]);
    }
    let f = &t.fine_model;
    p.value("fine.depth", &f.depth);
    p.value("fine.vp", &f.vp);
    p.value("fine.vs", &f.vs);
    p.value("fine.range", &[f.zmin, f.zmax]);
    p
}

/// The gzip-compressed fixture of case `name` (its characters other than
/// letters and digits become `_`).
fn fixture_path(name: &str) -> PathBuf {
    let file: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/golden")
        .join(format!("{file}.txt.gz"))
}

/// One golden case: its pins as computed, its digest and the pins of its
/// fixture.
struct Case {
    name: String,
    got: Pins,
    digest: u64,
    want: Pins,
}

impl Case {
    fn new(name: String, got: Pins, digest: u64) -> Self {
        let path = fixture_path(&name);
        if flag("SEIS_GOLDEN_PRINT") {
            let mut text = format!(
                "# Golden pins of case {name} (tests/golden.rs), written by \
                 SEIS_GOLDEN_PRINT=1.\n"
            );
            got.write_rows(&mut text);
            write_gz(&path, &text);
        }
        let want = Pins::read_rows(&read_gz(&path));
        Case {
            name,
            got,
            digest,
            want,
        }
    }
}

/// Run `run` on one thread and on all threads, require identical results,
/// and make case `case` (input times `t0`).
fn golden(case: &str, t0: &[f64], run: impl Fn() -> Output + Sync) -> Case {
    let one = on_threads(1, &run);
    let all = run();
    let text = format!("{one:?}");
    assert_eq!(format!("{all:?}"), text, "{case}: thread-count dependence");
    Case::new(
        case.to_string(),
        output_pins(&one, t0),
        fnv(text.as_bytes()),
    )
}

fn tables_case() -> Case {
    let cfg = Config {
        tt_dep1: 25.0,
        tt_ddep: 0.7,
        tt_del1: 120.0,
        tt_ddel: 1.3,
        ..Config::default()
    };
    let t = TravelTimeTables::build(&example_model().view(), &cfg).unwrap();
    let mut bytes = Vec::new();
    for tab in [&t.p, &t.s] {
        for v in tab.time.iter().chain(&tab.distance).chain(&tab.depth) {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    Case::new("tables 0.7/1.3".into(), table_pins(&t), fnv(&bytes))
}

fn small_fixture_cases(out: &mut Vec<Case>) {
    let ctl = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small/small.inp");
    let inputs = read_control_inputs(&ctl, None, ctl.parent().unwrap()).unwrap();
    let (ev, st, dts) = (
        inputs.events.view(),
        inputs.stations.view(),
        inputs.dts.view(),
    );
    let t0 = ev.time.to_vec();
    let base = &inputs.control.config;
    let tables = TravelTimeTables::build(&inputs.model.view(), base).unwrap();
    let proj = small_projection(&ev);
    let opts = GrowClust3DOptions::default();
    for nboot in [0, 4] {
        let cfg = Config {
            nboot,
            ..base.clone()
        };
        out.push(golden(&format!("small 1-D nboot {nboot}"), &t0, || {
            relocate_with_tables(&ev, &st, &dts, &tables, &cfg).unwrap()
        }));
        let cfg = Config {
            datum: Datum::Zero,
            ..cfg
        };
        out.push(golden(
            &format!("small 3-D tables nboot {nboot}"),
            &t0,
            || {
                let model = TravelTimeModel::Tables(&tables);
                relocate_3d(&ev, &st, &dts, model, &proj, &cfg, &opts).unwrap()
            },
        ));
    }
}

fn small_projection(ev: &seis_growclust::Events<'_>) -> seis_growclust::Projection {
    seis_growclust::Projection::from_proj_names(
        "tmerc",
        "WGS84",
        ev.lat.mean().unwrap(),
        ev.lon.mean().unwrap(),
        0.0,
        None,
    )
    .unwrap()
}

fn synthetic_1d_cases(out: &mut Vec<Case>) {
    let s = synthetic(&SynthSpec::default());
    let dts = s.dts();
    let t0 = s.events.time.clone();
    let (ev, st, dts) = (s.events.view(), s.stations.view(), dts.view());
    for nboot in [0, 3] {
        let cfg = Config {
            nboot,
            ..Config::default()
        };
        out.push(golden(&format!("synthetic 1-D nboot {nboot}"), &t0, || {
            relocate_with_tables(&ev, &st, &dts, example_tables(), &cfg).unwrap()
        }));
    }
}

fn synthetic_3d_cases(out: &mut Vec<Case>) {
    fn grids(g: Vec<TravelTimeGrid<'_>>, n: usize, n_grids: usize) -> StationGrids<'_> {
        StationGrids {
            grids: g,
            p: (0..n).map(|k| Some(k % n_grids)).collect(),
            s: vec![None; n],
        }
    }
    let s = Scenario::clusters(&[([0.0, 0.0, 8.0], 14), ([3.5, 1.0, 6.0], 10)], 0.002, 11);
    let n = s.st_xy.len();
    let vol = three_d::true_grids(&s.st_xy);
    // The same field on a grid with steps that are not powers of two.
    let odd: Vec<Array3<f32>> = s
        .st_xy
        .iter()
        .map(|st| {
            Array3::from_shape_fn((44, 41, 33), |(i, j, k)| {
                let p = [
                    -6.1 + 0.3 * i as f64,
                    -6.2 + 0.35 * j as f64,
                    0.55 * k as f64,
                ];
                three_d::true_time(p, *st) as f32
            })
        })
        .collect();
    let mean = three_d::mean_grid();

    let sets = [
        (
            "volume",
            grids(vol.iter().map(three_d::volume).collect(), n, n),
        ),
        (
            "volume 0.3/0.35/0.55",
            grids(
                odd.iter()
                    .map(|a| TravelTimeGrid {
                        values: GridValues::F32(a.view()),
                        kind: GridKind::Volume,
                        origin: [-6.1, -6.2, 0.0],
                        spacing: [0.3, 0.35, 0.55],
                    })
                    .collect(),
                n,
                n,
            ),
        ),
        ("distance", grids(vec![three_d::distance(&mean)], n, 1)),
    ];
    let opts = GrowClust3DOptions::default();
    for (name, g) in &sets {
        for nboot in [0, 3] {
            let cfg = Config {
                nboot,
                ..three_d::config()
            };
            out.push(golden(
                &format!("synthetic 3-D {name} nboot {nboot}"),
                &s.time,
                || s.run(TravelTimeModel::Grids(g), &cfg, &opts).unwrap(),
            ));
        }
    }
}

/// Every case, computed once per test binary (with ``SEIS_GOLDEN_PRINT``
/// on ([`flag`]) the fixtures are written first).
fn cases() -> &'static [Case] {
    static CASES: OnceLock<Vec<Case>> = OnceLock::new();
    CASES.get_or_init(|| {
        let mut out = vec![tables_case()];
        small_fixture_cases(&mut out);
        synthetic_1d_cases(&mut out);
        synthetic_3d_cases(&mut out);
        out
    })
}

#[test]
fn outputs_match_golden_results() {
    let cases = cases();
    if flag("SEIS_GOLDEN_PRINT") {
        println!("const GOLDEN: &[(&str, u64)] = &[");
        for c in cases {
            println!("    (\"{}\", {:#018x}),", c.name, c.digest);
        }
        println!("];");
    }
    assert_eq!(cases.len(), GOLDEN.len());
    if flag("SEIS_GOLDEN_NOISE") {
        for (name, moved) in largest_moves(cases) {
            note(&format!("largest move of {name}: {moved:.1e}"));
        }
    }
    let exact = exact_golden();
    for (c, (golden_name, golden)) in cases.iter().zip(GOLDEN) {
        assert_eq!(c.name, *golden_name);
        let bad = c.got.mismatches(&c.want, column_tolerance);
        assert!(bad.is_empty(), "{}: {bad:#?}", c.name);
        if c.digest == *golden {
            continue;
        }
        let message = format!("{}: exact digest differs", c.name);
        assert!(!exact, "{message}: {:#018x} != {golden:#018x}", c.digest);
        note(&message);
    }
}

/// The largest change of each float column from its fixture over all
/// cases (infinite where NaN and a number trade places): the noise that
/// [`NOISE`] records, printed with ``SEIS_GOLDEN_NOISE`` on.
fn largest_moves(cases: &[Case]) -> std::collections::BTreeMap<String, f64> {
    let mut moves = std::collections::BTreeMap::new();
    for c in cases {
        for ((name, got), (_, want)) in c.got.values.iter().zip(&c.want.values) {
            let m: &mut f64 = moves.entry(name.clone()).or_default();
            for (g, w) in got.iter().zip(want) {
                if g.is_nan() != w.is_nan() {
                    *m = f64::INFINITY;
                } else if !g.is_nan() {
                    *m = m.max((g - w).abs());
                }
            }
        }
    }
    moves
}

#[test]
fn golden_case_names_are_distinct() {
    let mut names: Vec<&str> = GOLDEN.iter().map(|g| g.0).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), GOLDEN.len());
    let mut files: Vec<PathBuf> = GOLDEN.iter().map(|g| fixture_path(g.0)).collect();
    files.sort_unstable();
    files.dedup();
    assert_eq!(files.len(), GOLDEN.len());
}

#[test]
fn maxlink_beyond_the_pair_count_keeps_every_pair() {
    // `maxlink` beyond the number of pairs, up to `usize::MAX`, keeps every
    // linking pair: the same result as any `maxlink` above the pair count.
    let ctl = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small/small.inp");
    let inputs = read_control_inputs(&ctl, None, ctl.parent().unwrap()).unwrap();
    let (ev, st, dts) = (
        inputs.events.view(),
        inputs.stations.view(),
        inputs.dts.view(),
    );
    let base = &inputs.control.config;
    let tables = TravelTimeTables::build(&inputs.model.view(), base).unwrap();
    let proj = small_projection(&ev);
    let cfg = Config {
        datum: Datum::Zero,
        ..base.clone()
    };
    let run = |maxlink| {
        let opts = GrowClust3DOptions {
            maxlink,
            ..GrowClust3DOptions::default()
        };
        let model = TravelTimeModel::Tables(&tables);
        format!(
            "{:?}",
            relocate_3d(&ev, &st, &dts, model, &proj, &cfg, &opts).unwrap()
        )
    };
    let all = run(dts.len() + 1);
    for maxlink in [usize::MAX / 2 + 2, usize::MAX] {
        assert!(run(maxlink) == all, "maxlink {maxlink}");
    }
}

#[test]
fn pins_catch_changes() {
    // Every change of `assert_catches_changes` (1e-6 in a value, rows
    // reversed or swapped, changes that keep a column's sums) of every
    // column of every case. Columns with repeated values (cluster centroids
    // shared by their events, bootstrap draws) have swaps that cancel in
    // position-weighted sums.
    let cancelling: usize = cases()
        .iter()
        .map(|c| {
            c.got
                .assert_catches_changes(&c.name, &c.want, column_tolerance)
        })
        .sum();
    assert!(cancelling >= 14, "only {cancelling} cancelling swaps");
}
