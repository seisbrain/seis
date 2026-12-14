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
//!   for bit), only when ``ASEIS_GOLDEN_EXACT`` is on (set, not empty, not
//!   ``0``) on linux x86-64; otherwise a mismatch prints a note. Other math
//!   libraries (or glibc's non-FMA code path) change the last bits of some
//!   results.
//!
//! A change meant to keep the results bit for bit (an optimization, a
//! refactoring) is proven to keep them only by a run with
//! ``ASEIS_GOLDEN_EXACT=1`` on linux x86-64; without it the pins prove the
//! results stayed within [`column_tolerance`]. A change of the arithmetic
//! that moves results by less than other math libraries do (e.g. `hypot`
//! for the square root of a sum of squares, 1e-15 here) passes the pins:
//! only the exact digests catch it.
//!
//! A change meant to alter results must update both: run
//!
//! ```text
//! ASEIS_GOLDEN_PRINT=1 cargo test --release -p aseis-growclust --test golden -- --nocapture
//! ```
//!
//! (on by the same rule as ``ASEIS_GOLDEN_EXACT``), which rewrites the
//! fixtures and prints [`GOLDEN`] (replace it with the printed table),
//! stating in the change why the results moved. The digests were generated
//! from the port before the optimizations described under "Performance" in
//! `PORTING.md` and have not changed since, nor with the migration onto the
//! shared core (PORTING.md, "Migration onto the shared core").

mod common;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use aseis_growclust::io::read_control_inputs;
use aseis_growclust::{
    Config, Datum, GridKind, GridValues, GrowClust3DOptions, Output, StationGrids, TravelTimeGrid,
    TravelTimeModel, TravelTimeTables, relocate_3d, relocate_with_tables,
};
use common::three_d::{self, Scenario};
use common::{SynthSpec, example_model, example_tables, synthetic};
use flate2::Compression;
use flate2::read::GzDecoder;
use ndarray::Array3;

/// The digests, by case name (checked with ``ASEIS_GOLDEN_EXACT`` on).
const GOLDEN: &[(&str, u64)] = &[
    ("tables 0.7/1.3", 0x1ff97acb507c95af),
    ("small 1-D nboot 0", 0x669c40f9b2aaa82b),
    ("small 3-D tables nboot 0", 0x6cb13171c3e25ef9),
    ("small 1-D nboot 4", 0x229f72eb840a5389),
    ("small 3-D tables nboot 4", 0x6169f5695ed72427),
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

/// FNV-1a, a fixed hash with no dependency.
fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The largest change of each float column measured with other math
/// libraries (glibc's non-FMA code path, `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`,
/// and OpenLibm, `LD_PRELOAD`) against the fixtures written on linux x86-64
/// with glibc, over all cases (PORTING.md, "Golden results"; printed by
/// ``ASEIS_GOLDEN_NOISE=1``). Every float column must be listed.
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

/// The tolerance pins of one case (a fixture): every value of every column.
#[derive(Debug, Clone, Default)]
struct Pins {
    exact: Vec<(String, Vec<i64>)>,
    values: Vec<(String, Vec<f64>)>,
}

fn ints<T: Copy + TryInto<i64>>(v: &[T]) -> Vec<i64> {
    v.iter()
        .map(|&x| x.try_into().ok().expect("an integer beyond i64"))
        .collect()
}

impl Pins {
    fn exact(&mut self, name: &str, v: Vec<i64>) {
        self.exact.push((name.to_string(), v));
    }

    fn value(&mut self, name: &str, v: &[f64]) {
        self.values.push((name.to_string(), v.to_vec()));
    }

    /// Every column of `o`; event times relative to the input times `t0`.
    fn of_output(o: &Output, t0: &[f64]) -> Self {
        let mut p = Pins::default();
        let e = &o.events;
        p.exact("events.event_index", e.event_index.clone());
        p.exact("events.cluster", e.cluster.clone());
        p.exact("events.cluster_size", e.cluster_size.clone());
        p.exact("events.n_pairs", e.n_pairs.clone());
        p.exact("events.n_dt_p", e.n_dt_p.clone());
        p.exact("events.n_dt_s", e.n_dt_s.clone());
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
        p.exact("clusters.size", c.size.clone());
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
            p.exact(name, v.clone());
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
        p.exact("summary.counts", ints(&counts));
        p.exact("summary.n_clusters_min", ints(&s.n_clusters_min));
        p.value(
            "summary.residuals",
            &[s.rms_p, s.rms_s, s.mean_res_p, s.mean_res_s, o.datum_km],
        );
        let text = o.warnings.join("\n");
        p.exact("warnings", text.bytes().map(i64::from).collect());
        match &o.bootstrap {
            None => p.exact("bootstrap.nboot", vec![0]),
            Some(b) => {
                p.exact("bootstrap.nboot", ints(&[b.nboot]));
                for (name, v) in [
                    ("bootstrap.cluster", &b.cluster),
                    ("bootstrap.cluster_size", &b.cluster_size),
                    ("bootstrap.size_min", &b.size_min),
                    ("bootstrap.size_max", &b.size_max),
                ] {
                    p.exact(name, v.clone());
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
    fn of_tables(t: &TravelTimeTables) -> Self {
        let mut p = Pins::default();
        for (phase, tab) in [("p", &t.p), ("s", &t.s)] {
            p.exact(&format!("{phase}.n_rays"), ints(&[tab.n_rays]));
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
        for ((name, got), (wname, w)) in self.values.iter().zip(&want.values) {
            assert_eq!(name, wname);
            let close = |g: f64, w: f64| {
                (g.is_nan() && w.is_nan()) || (g - w).abs() <= column_tolerance(name, w)
            };
            if got.len() != w.len() {
                bad.push(format!("{name}: {} values != {}", got.len(), w.len()));
            } else if let Some(k) = (0..got.len()).find(|&k| !close(got[k], w[k])) {
                bad.push(format!("{name}[{k}]: {:?} != {:?}", got[k], w[k]));
            }
        }
        bad
    }

    /// The fixture text (floats as shortest round-trip decimals).
    fn write(&self, text: &mut String) {
        for (name, v) in &self.exact {
            let v: Vec<String> = v.iter().map(i64::to_string).collect();
            writeln!(text, "exact {name} {}", v.join(" ")).unwrap();
        }
        for (name, v) in &self.values {
            let v: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
            writeln!(text, "value {name} {}", v.join(" ")).unwrap();
        }
    }

    /// The pins of a fixture's text.
    fn read(text: &str) -> Pins {
        let mut p = Pins::default();
        for line in text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let mut w = line.split_whitespace();
            let key = w.next().unwrap();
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
        p
    }

    /// Float column `name`.
    fn column(&mut self, name: &str) -> &mut Vec<f64> {
        &mut self
            .values
            .iter_mut()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no column {name}"))
            .1
    }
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
        if flag("ASEIS_GOLDEN_PRINT") {
            let mut text = format!(
                "# Golden pins of case {name} (tests/golden.rs), written by \
                 ASEIS_GOLDEN_PRINT=1.\n"
            );
            got.write(&mut text);
            write_fixture(&path, &text);
        }
        let want = Pins::read(&read_fixture(&path));
        Case {
            name,
            got,
            digest,
            want,
        }
    }

    /// The mismatches of `pins` (a changed copy of `self.got`) against the
    /// fixture.
    fn check(&self, pins: &Pins) -> Vec<String> {
        pins.mismatches(&self.want)
    }

    /// Asserts that `pins` fail the fixture.
    fn caught(&self, pins: &Pins, what: &str) {
        assert!(
            !self.check(pins).is_empty(),
            "{}: {what} was not caught",
            self.name
        );
    }
}

/// Run `run` on one thread and on all threads, require identical results,
/// and make case `case` (input times `t0`).
fn golden(case: &str, t0: &[f64], run: impl Fn() -> Output + Sync) -> Case {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(&run);
    let all = run();
    let text = format!("{one:?}");
    assert_eq!(format!("{all:?}"), text, "{case}: thread-count dependence");
    Case::new(
        case.to_string(),
        Pins::of_output(&one, t0),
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
    Case::new("tables 0.7/1.3".into(), Pins::of_tables(&t), fnv(&bytes))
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

fn small_projection(ev: &aseis_growclust::Events<'_>) -> aseis_growclust::Projection {
    aseis_growclust::Projection::from_names(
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
                        scale: 1.0,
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

/// Every case, computed once per test binary (with ``ASEIS_GOLDEN_PRINT``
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
    if flag("ASEIS_GOLDEN_PRINT") {
        println!("const GOLDEN: &[(&str, u64)] = &[");
        for c in cases {
            println!("    (\"{}\", {:#018x}),", c.name, c.digest);
        }
        println!("];");
    }
    assert_eq!(cases.len(), GOLDEN.len());
    if flag("ASEIS_GOLDEN_NOISE") {
        for (name, moved) in largest_moves(cases) {
            note(&format!("largest move of {name}: {moved:.1e}"));
        }
    }
    let exact = exact_golden();
    for (c, (golden_name, golden)) in cases.iter().zip(GOLDEN) {
        assert_eq!(c.name, *golden_name);
        let bad = c.check(&c.got);
        assert!(bad.is_empty(), "{}: {bad:#?}", c.name);
        for (name, v) in &c.want.values {
            for x in v.iter().filter(|x| !x.is_nan()) {
                let tol = column_tolerance(name, *x);
                assert!(tol < 1e-6, "{}: the pin of {name} {x} is too loose", c.name);
            }
        }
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
/// [`NOISE`] records, printed with ``ASEIS_GOLDEN_NOISE`` on.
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

/// Rows of float column `v` with finite values.
fn finite(v: &[f64]) -> Vec<usize> {
    (0..v.len()).filter(|&k| v[k].is_finite()).collect()
}

#[test]
fn pins_catch_a_change_of_one_millionth() {
    // A change of 1e-6 in the first and in the last finite value of each
    // float column, and of each integer column, fails the pins in every
    // case.
    for c in cases() {
        assert!(c.check(&c.got).is_empty());
        for (col, (name, v)) in c.got.values.iter().enumerate() {
            let rows = finite(v);
            for k in rows.first().into_iter().chain(rows.last()) {
                let mut p = c.got.clone();
                p.values[col].1[*k] += 1e-6;
                c.caught(&p, &format!("1e-6 in {name}[{k}]"));
            }
        }
        for (col, (name, v)) in c.got.exact.iter().enumerate() {
            for k in [0, v.len().saturating_sub(1)]
                .into_iter()
                .filter(|_| !v.is_empty())
            {
                let mut p = c.got.clone();
                p.exact[col].1[k] += 1;
                c.caught(&p, &format!("1 in {name}[{k}]"));
            }
        }
        // A value turned NaN.
        let mut p = c.got.clone();
        let (name, v) = &mut p.values[0];
        let k = finite(v)[0];
        v[k] = f64::NAN;
        let what = format!("{name}[{k}] turned NaN");
        c.caught(&p, &what);
    }
}

/// The rows the earlier pins sampled: eight spread over `0..n`.
fn sampled(n: usize) -> Vec<usize> {
    (0..8).map(|k| k * n.saturating_sub(1) / 7).collect()
}

#[test]
fn pins_catch_changes_that_fool_sums() {
    // The earlier pins compared eight sampled events and sums of the table
    // nodes: +1e-6 and -1e-6 on two values outside that sample, or on two
    // nodes of a table (a zero change of its sum), passed them. Every value
    // is pinned now, so both fail, in every case and float column.
    let mut tried = 0;
    for c in cases() {
        for (col, (name, v)) in c.got.values.iter().enumerate() {
            let skip = sampled(v.len());
            let rows: Vec<usize> = finite(v)
                .into_iter()
                .filter(|k| !skip.contains(k))
                .collect();
            if rows.len() < 2 {
                continue;
            }
            let (i, j) = (rows[rows.len() / 3], rows[2 * rows.len() / 3]);
            let mut p = c.got.clone();
            p.values[col].1[i] += 1e-6;
            p.values[col].1[j] -= 1e-6;
            let sum = |v: &[f64]| v.iter().filter(|x| !x.is_nan()).sum::<f64>();
            let (before, after) = (sum(v), sum(&p.values[col].1));
            assert!((after - before).abs() <= 1e-9 * before.abs().max(1.0));
            c.caught(&p, &format!("{name}[{i}] +1e-6, [{j}] -1e-6"));
            tried += 1;
        }
    }
    assert!(tried >= 100, "only {tried} columns tried");
    // The table nodes, whose sums the earlier pins compared.
    let tables = &cases()[0];
    let mut p = tables.got.clone();
    let time = p.column("p.time");
    time[100] += 1e-6;
    time[2000] -= 1e-6;
    tables.caught(&p, "p.time[100] +1e-6, [2000] -1e-6");
}

/// `v` with values `i` and `j` swapped.
fn swapped(v: &[f64], i: usize, j: usize) -> Vec<f64> {
    let mut v = v.to_vec();
    v.swap(i, j);
    v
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
    // Values moved between rows fail the pins in every case: the rows of
    // every table of the output reversed, two values of each column
    // swapped, and double swaps that leave a position-weighted sum
    // unchanged.
    let mut double_swaps = 0;
    for c in cases() {
        for prefix in ["events.", "clusters.", "merges.", "bootstrap.", "p.", "s."] {
            let mut p = c.got.clone();
            for (name, v) in &mut p.values {
                if name.starts_with(prefix) {
                    v.reverse();
                }
            }
            for (name, v) in &mut p.exact {
                if name.starts_with(prefix) {
                    v.reverse();
                }
            }
            // (Bit for bit, so that NaN equals NaN: a table of one row or
            // none does not move.)
            let bits = |p: &Pins| -> Vec<u64> {
                let floats = p
                    .values
                    .iter()
                    .flat_map(|(_, v)| v.iter().map(|x| x.to_bits()));
                let ints = p
                    .exact
                    .iter()
                    .flat_map(|(_, v)| v.iter().map(|&x| x as u64));
                floats.chain(ints).collect()
            };
            if bits(&p) != bits(&c.got) {
                c.caught(&p, &format!("reversed {prefix} rows"));
            }
        }
        for (col, (name, v)) in c.got.values.iter().enumerate() {
            let rows = finite(v);
            let Some(&i) = rows.first() else { continue };
            // (Values at least 1e-6 apart: a real change.)
            if let Some(&j) = rows.iter().rev().find(|&&j| (v[j] - v[i]).abs() >= 1e-6) {
                let mut p = c.got.clone();
                p.values[col].1 = swapped(v, i, j);
                c.caught(&p, &format!("{name}[{i}] and [{j}] swapped"));
            }
            if let Some((i, j, k, l)) = cancelling_double_swap(v) {
                let mut p = c.got.clone();
                p.values[col].1 = swapped(&swapped(v, i, j), k, l);
                let (before, after) = (linear_sum(v), linear_sum(&p.values[col].1));
                assert!(
                    (after - before).abs() <= column_tolerance(name, before),
                    "{}: {name} not a cancelling double swap",
                    c.name
                );
                c.caught(&p, &format!("{name} double swap {i}-{j}, {k}-{l}"));
                double_swaps += 1;
            }
        }
    }
    // Columns with repeated values (cluster centroids shared by their
    // events, bootstrap draws) have such swaps.
    assert!(double_swaps >= 14, "only {double_swaps} double swaps found");
}
