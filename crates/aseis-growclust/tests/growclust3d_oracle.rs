//! Differential tests against GrowClust3D.jl (`vendor/growclust3d`, run by
//! its own driver `examples/run_growclust3D.jl`) on the laterally
//! heterogeneous synthetic of `common::three_d`: both programs get the same
//! NonLinLoc float grids, event list, station list and differential times.
//!
//! The Julia project is made by `tests/data/growclust3d/setup_julia.sh`
//! (default `build/growclust3d-julia`; override with
//! `ASEIS_GROWCLUST3D_PROJECT`, and the Julia binary with `ASEIS_JULIA`).
//! The tests are slow (Julia compiles for about a minute per case) and run
//! only with `ASEIS_SLOW_TESTS=1`; they then skip when Julia or the project
//! is missing, and fail instead under `ASEIS_REQUIRE_REFERENCE`.
//!
//! Tolerances. GrowClust3D computes residuals in single precision (Float32
//! differential times, travel times and residuals) and writes latitudes
//! and longitudes to 1e-5 degrees (up to 0.56 m of rounding), depths to
//! 1 m and origin times truncated to 1 ms; this crate uses f64 throughout.
//! On this dataset every merger decision is the same, so the remaining
//! differences are the printing (observed: 0.63 m horizontal, 0.49 m
//! vertical, 0.98 ms). Locations must agree to 3 m and origin times to
//! 2 ms, which leaves room for the rounding but not for a single different
//! grid-search choice (the last of the 15 steps is 1.5 km x (2/3)^14 =
//! 5.1 m). Cluster numbers and sizes must be
//! identical, and for 3-D grids so must the per-event pair and
//! differential-time counts; RMS residuals (printed to 0.01 s) agree to
//! 0.006 s. The bootstrap uses a different random generator, so only its
//! statistics are compared, as medians over the clustered events with 100
//! resamples: the horizontal and vertical MAD within a ratio of 1.3, the
//! standard errors within 1.5, and the origin-time MAD and standard error
//! within 1 ms. GrowClust3D prints them to 1 m and 1 ms (about 15 % of the
//! 6 m horizontal MADs); the observed ratios are 1.03 to 1.12 for the MADs
//! and up to 1.34 for the standard errors, which depend on a few outlying
//! resamples (seen with 30 and 100 resamples). A normalized MAD (x 1.4826)
//! gives 1.4 or more.

mod common;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use aseis_growclust::{
    Config, GridKind, GridValues, GrowClust3DOptions, Output, ShallowMode, StationGrids,
    TravelTimeGrid, TravelTimeModel,
};
use common::skip;
use common::three_d::*;
use ndarray::Array3;

/// The Julia binary and project, or a skip.
fn julia() -> Option<(PathBuf, PathBuf)> {
    // Each case starts Julia (about a minute of compilation).
    common::skip_unless_slow()?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let project = std::env::var_os("ASEIS_GROWCLUST3D_PROJECT")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("build/growclust3d-julia"));
    let julia = std::env::var_os("ASEIS_JULIA")
        .map(PathBuf::from)
        .or_else(|| {
            let home = std::env::var_os("HOME")?;
            let p = Path::new(&home).join(".juliaup/bin/julia");
            p.is_file().then_some(p)
        })
        .unwrap_or_else(|| PathBuf::from("julia"));
    if Command::new(&julia).arg("--version").output().is_err() {
        return skip(&format!("Julia ({}) is not available", julia.display()));
    }
    let manifest = std::fs::read_to_string(project.join("Manifest.toml")).unwrap_or_default();
    if !manifest.contains("GrowClust3D") {
        return skip(&format!(
            "GrowClust3D.jl is not installed in {} (run tests/data/growclust3d/setup_julia.sh)",
            project.display()
        ));
    }
    Some((julia, project))
}

const LAT0: &str = "36.000000";
const LON0: &str = "-117.000000";
const ROT: &str = "20.000000";

/// The synthetic as the files would hold it (values rounded as written).
struct Dataset {
    sc: Scenario,
}

fn round(x: f64, digits: i32) -> f64 {
    let s = 10f64.powi(digits);
    (x * s).round() / s
}

impl Dataset {
    fn new() -> Self {
        let sc = Scenario::clusters(&[([-2.0, 0.0, 8.0], 14), ([2.5, 1.0, 9.0], 10)], 0.002, 11);
        let mut d = Dataset { sc };
        d.round();
        d
    }

    /// Round the values as the files hold them.
    fn round(&mut self) {
        let sc = &mut self.sc;
        for v in sc.lat.iter_mut().chain(sc.lon.iter_mut()) {
            *v = round(*v, 6);
        }
        for v in sc.slat.iter_mut().chain(sc.slon.iter_mut()) {
            *v = round(*v, 6);
        }
        for v in sc.depth.iter_mut() {
            *v = round(*v, 4);
        }
        for v in sc.dt.iter_mut() {
            *v = round(*v, 5);
        }
        for v in sc.w.iter_mut() {
            *v = round(*v, 4);
        }
        // Origin times on whole milliseconds (GrowClust3D keeps ms).
        sc.time = (0..sc.lat.len()).map(|i| 10.0 + 0.123 * i as f64).collect();
    }

    fn write_inputs(&self, dir: &Path) {
        let sc = &self.sc;
        std::fs::create_dir_all(dir.join("in")).unwrap();
        let mut ev = String::new();
        for i in 0..sc.lat.len() {
            ev += &format!(
                "2020 1 1 0 0 {:.3} {:.6} {:.6} {:.4} 1.0 0.0 0.0 0.0 {}\n",
                sc.time[i],
                sc.lat[i],
                sc.lon[i],
                sc.depth[i],
                1001 + i
            );
        }
        std::fs::write(dir.join("in/evlist.txt"), ev).unwrap();
        let mut st = String::new();
        for k in 0..sc.slat.len() {
            st += &format!("ST{k:02} {:.6} {:.6} 0.0\n", sc.slat[k], sc.slon[k]);
        }
        std::fs::write(dir.join("in/stlist.txt"), st).unwrap();
        let mut xc = String::new();
        let mut last = (-1, -1);
        for k in 0..sc.dt.len() {
            let pair = (sc.ev1[k], sc.ev2[k]);
            if pair != last {
                xc += &format!("# {} {} 0.0\n", 1001 + pair.0, 1001 + pair.1);
                last = pair;
            }
            let ph = if sc.phase[k] == 1 { "P" } else { "S" };
            xc += &format!(
                "    ST{:02} {:.5} {:.4} {ph}\n",
                sc.sta[k], sc.dt[k], sc.w[k]
            );
        }
        std::fs::write(dir.join("in/xcordata.txt"), xc).unwrap();
    }

    fn station_xy(&self, k: usize) -> (f64, f64) {
        projection().forward(self.sc.slat[k], self.sc.slon[k])
    }
}

/// Write a NonLinLoc float grid (`.hdr` and `.buf`).
fn write_grid(dir: &Path, name: &str, a: &Array3<f32>, g: &TravelTimeGrid, station: (f64, f64)) {
    let (nx, ny, nz) = a.dim();
    let kind = if g.kind == GridKind::Volume {
        "TIME"
    } else {
        "TIME2D"
    };
    let hdr = format!(
        "{nx} {ny} {nz}  {:.6} {:.6} {:.6}  {:.6} {:.6} {:.6} {kind} FLOAT\n\
         {} {:.6} {:.6} 0.000000\n\
         TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig {LAT0}  LongOrig {LON0}  RotCW {ROT}\n",
        g.origin[0],
        g.origin[1],
        g.origin[2],
        g.spacing[0],
        g.spacing[1],
        g.spacing[2],
        name.rsplit('.').next().unwrap(),
        station.0,
        station.1,
    );
    std::fs::write(dir.join(format!("{name}.time.hdr")), hdr).unwrap();
    let mut f = std::fs::File::create(dir.join(format!("{name}.time.buf"))).unwrap();
    for v in a.iter() {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn control(three_d: bool, nboot: usize) -> String {
    control_with(three_d, nboot, "0.0 20.0")
}

fn control_with(three_d: bool, nboot: usize, zline: &str) -> String {
    let xline = if three_d {
        "-90.0 90.0 -90.0 90.0"
    } else {
        "0.0 50.0"
    };
    format!(
        "* evlist_fmt\n1\n* fin_evlist\nin/evlist.txt\n\
         * stlist_fmt\n2\n* fin_stlist\nin/stlist.txt\n\
         * xcordat_fmt tdif_fmt\n1 12\n* fin_xcordat\nin/xcordata.txt\n\
         * ttabsrc\nnllgrid\n* fin_vzmdl\nmodel\n* fdir_ttab\ngrids/\n\
         * projection\ntmerc WGS84 {LON0} {LAT0} {ROT}\n\
         * vpvs_factor\n1.732\n* tt_zmin tt_zmax\n{zline}\n* tt bounds\n{xline}\n\
         * rmin delmax rmsmax\n0.6 80 0.2\n\
         * rpsavgmin rmincut ngoodmin iponly\n0 0 0 0\n\
         * nboot nbranch_min\n{nboot} 1\n\
         * fout_cat\nout/out.cat\n* fout_clust\nout/out.clust\n* fout_log\nout/out.log\n\
         * fout_boot\nout/out.boot\n"
    )
}

/// One line of GrowClust3D's output catalog.
#[derive(Debug)]
struct Row {
    seconds: f64,
    lat: f64,
    lon: f64,
    depth: f64,
    cluster: i64,
    size: i64,
    n_pairs: i64,
    n_p: i64,
    n_s: i64,
    rms_p: f64,
    rms_s: f64,
    mad_h: f64,
    mad_z: f64,
    mad_t: f64,
}

fn run_julia(julia: &(PathBuf, PathBuf), dir: &Path, inp: &str) -> Vec<Row> {
    run_julia_with(julia, dir, inp, &[])
}

/// Run GrowClust3D's driver with its constants replaced (`edits` of
/// `const name = value` lines, e.g. `("maxlink", "4")`).
fn run_julia_with(
    julia: &(PathBuf, PathBuf),
    dir: &Path,
    inp: &str,
    edits: &[(&str, &str)],
) -> Vec<Row> {
    std::fs::write(dir.join("run.inp"), inp).unwrap();
    let vendored = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/growclust3d/examples/run_growclust3D.jl");
    let mut text = std::fs::read_to_string(&vendored).unwrap();
    for (name, value) in edits {
        let start = text
            .find(&format!("const {name} = "))
            .unwrap_or_else(|| panic!("no constant {name}"));
        let end = start + text[start..].find(' ').unwrap() + name.len() + 3;
        let stop = start + text[start..].find(['#', '\n']).unwrap();
        text.replace_range(end..stop, &format!("{value} "));
    }
    let driver = dir.join("run_growclust3D.jl");
    std::fs::write(&driver, text).unwrap();
    let out = Command::new(&julia.0)
        .arg(format!("--project={}", julia.1.display()))
        .args(["--startup-file=no", "-t", "1"])
        .arg(&driver)
        .arg("run.inp")
        .current_dir(dir)
        .output()
        .unwrap();
    let log =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    std::fs::write(dir.join("julia.log"), &log).unwrap();
    let cat = std::fs::read_to_string(dir.join("out/out.cat")).unwrap_or_else(|_| {
        panic!(
            "GrowClust3D.jl failed ({}):\n{}",
            out.status,
            &log[log.len().saturating_sub(3000)..]
        )
    });
    cat.lines()
        .map(|l| {
            let v: Vec<&str> = l.split_whitespace().collect();
            let f = |k: usize| v[k].parse::<f64>().unwrap();
            let i = |k: usize| v[k].parse::<i64>().unwrap();
            Row {
                seconds: f(3) * 3600.0 + f(4) * 60.0 + f(5),
                lat: f(7),
                lon: f(8),
                depth: f(9),
                cluster: i(12),
                size: i(13),
                n_pairs: i(14),
                n_p: i(15),
                n_s: i(16),
                rms_p: f(17),
                rms_s: f(18),
                mad_h: f(19),
                mad_z: f(20),
                mad_t: f(21),
            }
        })
        .collect()
}

/// Largest differences: (horizontal m, vertical m, time s).
fn compare(rows: &[Row], out: &Output, label: &str, misfits: bool) -> (f64, f64, f64) {
    let e = &out.events;
    assert_eq!(rows.len(), e.lat.len(), "{label}");
    let p = projection();
    let (mut dh, mut dz, mut dt) = (0.0f64, 0.0f64, 0.0f64);
    for (q, r) in rows.iter().enumerate() {
        assert_eq!(r.cluster, e.cluster[q], "{label}: cluster of event {q}");
        assert_eq!(
            r.size, e.cluster_size[q],
            "{label}: cluster size of event {q}"
        );
        let (x1, y1) = p.forward(r.lat, r.lon);
        let (x2, y2) = p.forward(e.lat[q], e.lon[q]);
        dh = dh.max((x1 - x2).hypot(y1 - y2) * 1000.0);
        dz = dz.max((r.depth - e.depth[q]).abs() * 1000.0);
        dt = dt.max((r.seconds - e.time[q]).abs());
        if misfits {
            assert_eq!(
                (r.n_pairs, r.n_p, r.n_s),
                (e.n_pairs[q], e.n_dt_p[q], e.n_dt_s[q]),
                "{label}: counts of event {q}"
            );
            for (a, b) in [(r.rms_p, e.rms_p[q]), (r.rms_s, e.rms_s[q])] {
                assert!(
                    (a.is_nan() && b.is_nan()) || (a - b).abs() <= 0.006,
                    "{label}: rms of event {q}: {a} vs {b}"
                );
            }
        }
    }
    eprintln!(
        "{label}: max differences {dh:.2} m horizontal, {dz:.2} m vertical, {:.2} ms",
        dt * 1e3
    );
    assert!(dh <= 3.0 && dz <= 3.0, "{label}: {dh} m, {dz} m");
    assert!(dt <= 0.002, "{label}: {dt} s");
    (dh, dz, dt)
}

/// Standard errors (horizontal km, vertical km, time s) of each event in
/// GrowClust3D's bootstrap file.
fn boot_std(dir: &Path) -> Vec<[f64; 3]> {
    let text = std::fs::read_to_string(dir.join("out/out.boot")).unwrap();
    let mut lines = text.lines();
    let head: Vec<usize> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let (nq, nboot) = (head[0], head[1]);
    (0..nq)
        .map(|_| {
            let v: Vec<f64> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            for _ in 0..nboot {
                lines.next();
            }
            [v[16], v[17], v[18]]
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn three_d_grids_match_growclust3d_jl() {
    let Some(julia) = julia() else { return };
    let data = Dataset::new();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    data.write_inputs(dir);
    std::fs::create_dir_all(dir.join("grids")).unwrap();
    let arrays = true_grids(&data.sc.st_xy);
    for (k, a) in arrays.iter().enumerate() {
        write_grid(
            dir,
            &format!("grids/model.P.ST{k:02}"),
            a,
            &volume(a),
            data.station_xy(k),
        );
    }
    let nboot = 100;
    let rows = run_julia(&julia, dir, &control(true, nboot));

    let n = data.sc.st_xy.len();
    let grids = StationGrids {
        grids: arrays.iter().map(volume).collect(),
        p: (0..n).map(Some).collect(),
        s: vec![None; n],
    };
    let cfg = Config {
        nboot,
        ..Config::default()
    };
    let out = data
        .sc
        .run(
            TravelTimeModel::Grids(&grids),
            &cfg,
            &GrowClust3DOptions::default(),
        )
        .unwrap();
    assert!(out.summary.n_relocated >= 20, "{:?}", out.summary);
    compare(&rows, &out, "3-D grids", true);

    let clustered: Vec<usize> = (0..rows.len()).filter(|&q| rows[q].size > 1).collect();
    let std = boot_std(dir);
    let med = |f: &dyn Fn(usize) -> f64| median(clustered.iter().map(|&q| f(q)).collect());
    let e = &out.events;
    let pairs = [
        ("MAD H (km)", med(&|q| rows[q].mad_h), med(&|q| e.mad_h[q])),
        ("MAD Z (km)", med(&|q| rows[q].mad_z), med(&|q| e.mad_z[q])),
        ("SE H (km)", med(&|q| std[q][0]), med(&|q| e.se_h[q])),
        ("SE Z (km)", med(&|q| std[q][1]), med(&|q| e.se_z[q])),
    ];
    for (k, (what, jl, rs)) in pairs.into_iter().enumerate() {
        eprintln!("bootstrap median {what}: GrowClust3D {jl:.4}, Rust {rs:.4}");
        let bound = if k < 2 { 1.3 } else { 1.5 };
        assert!(
            jl > 0.0 && rs > 0.0 && jl / rs < bound && rs / jl < bound,
            "{what}: {jl} {rs}"
        );
    }
    for (what, jl, rs) in [
        ("MAD T (s)", med(&|q| rows[q].mad_t), med(&|q| e.mad_t[q])),
        ("SE T (s)", med(&|q| std[q][2]), med(&|q| e.se_t[q])),
    ] {
        eprintln!("bootstrap median {what}: GrowClust3D {jl:.4}, Rust {rs:.5}");
        assert!(rs > 0.0 && (jl - rs).abs() <= 0.001, "{what}: {jl} {rs}");
    }
}

#[test]
fn distance_grids_match_growclust3d_jl() {
    let Some(julia) = julia() else { return };
    let data = Dataset::new();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    data.write_inputs(dir);
    std::fs::create_dir_all(dir.join("grids")).unwrap();
    let p = mean_grid().mapv(|t| t as f32);
    let s = p.mapv(|t| t * 1.732f32);
    fn grid(a: &Array3<f32>) -> TravelTimeGrid<'_> {
        TravelTimeGrid {
            values: GridValues::F32(a.view()),
            kind: GridKind::Distance,
            origin: [0.0; 3],
            spacing: [1.0, 0.25, 0.5],
            scale: 1.0,
        }
    }
    for k in 0..data.sc.st_xy.len() {
        let xy = data.station_xy(k);
        write_grid(dir, &format!("grids/model.P.ST{k:02}"), &p, &grid(&p), xy);
        write_grid(dir, &format!("grids/model.S.ST{k:02}"), &s, &grid(&s), xy);
    }
    let rows = run_julia(&julia, dir, &control(false, 0));
    let n = data.sc.st_xy.len();
    let grids = StationGrids {
        grids: vec![grid(&p), grid(&s)],
        p: vec![Some(0); n],
        s: vec![Some(1); n],
    };
    let out = data
        .sc
        .run(
            TravelTimeModel::Grids(&grids),
            &Config::default(),
            &GrowClust3DOptions::default(),
        )
        .unwrap();
    // GrowClust3D's 1-D misfit statistics count every observation (see
    // PORTING.md), so only locations and clusters are compared.
    compare(&rows, &out, "distance grids", false);
}

/// GrowClust3D's interpolator (`make_smtrace_table`: linear, `Line()` in
/// distance, the shallow mode at the top in depth, `Line()` at the bottom)
/// against `TravelTimeGrid::time` on a curved (distance, depth) field, at
/// points inside, beyond every edge and far above the top (several
/// reflections). Below the bottom, GrowClust3D's `reflect` also folds the
/// depth back (`Interpolations.jl` applies `reflect` on both sides before
/// the bottom's `Line()`); the port extrapolates linearly there as in the
/// other modes (PORTING.md), so those points are compared with `line`.
#[test]
fn shallow_modes_match_interpolations_jl() {
    let Some(julia) = julia() else { return };
    let field = |d: f64, z: f64| (d * d + z * z + 1.0).sqrt() / 6.0 + 0.05 * d * z;
    let (dists, depths) = ([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.5, 1.0, 1.5, 2.0]);
    let a = Array3::from_shape_fn((1, 5, 5), |(_, i, j)| field(dists[i], depths[j]));
    let grid = TravelTimeGrid {
        values: GridValues::F64(a.view()),
        kind: GridKind::Distance,
        origin: [0.0, 0.0, 0.0],
        spacing: [1.0, 1.0, 0.5],
        scale: 1.0,
    };
    let points = [
        (2.3, 0.7),
        (2.3, -0.4),
        (2.3, -3.0),
        (0.7, -1.7),
        (3.6, -7.3),
        (5.5, -0.8),
        (0.2, 1.1),
        (4.6, 2.9),
        (3.1, 2.6),
    ];
    let mut tt = String::new();
    for i in 0..5 {
        let row: Vec<String> = (0..5).map(|j| format!("{:?}", a[[0, i, j]])).collect();
        tt += &row.join(" ");
        tt += "; ";
    }
    let pts: Vec<String> = points
        .iter()
        .map(|(d, z)| format!("({d:?}, {z:?})"))
        .collect();
    let script = format!(
        "using GrowClust3D\n\
         tt = [{tt}]\n\
         for m in (\"flat\", \"reflect\", \"line\")\n\
           itp = make_smtrace_table(0.0:1.0:4.0, 0.0:0.5:2.0, tt, m)\n\
           for (d, z) in [{}]\n\
             println(m, \" \", repr(itp(d, z)))\n\
           end\n\
         end\n",
        pts.join(", ")
    );
    let out = Command::new(&julia.0)
        .arg(format!("--project={}", julia.1.display()))
        .args(["--startup-file=no", "-e", &script])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let values: Vec<(String, f64)> = text
        .lines()
        .map(|l| {
            let (m, v) = l.split_once(' ').unwrap();
            (m.to_string(), v.parse().unwrap())
        })
        .collect();
    assert_eq!(values.len(), 3 * points.len());
    let julia_value =
        |mode: &str, k: usize| values.iter().filter(|v| v.0 == mode).nth(k).unwrap().1;
    for (m, mode) in [
        ("flat", ShallowMode::Flat),
        ("reflect", ShallowMode::Reflect),
        ("line", ShallowMode::Linear),
    ] {
        for (k, &(d, z)) in points.iter().enumerate() {
            let below_bottom = z > 2.0;
            let expected = julia_value(if below_bottom { "line" } else { m }, k);
            let got = grid.time(d, 0.0, z, 0.0, 0.0, mode).unwrap();
            assert!(
                (got - expected).abs() < 1e-12,
                "{m} at ({d}, {z}): {got} vs Julia {expected}"
            );
        }
    }
    // The reflection at -3 km on the 0-2 km axis lands at 1 km.
    assert!(
        (grid
            .time(2.3, 0.0, -3.0, 0.0, 0.0, ShallowMode::Reflect)
            .unwrap()
            - field(2.3, 1.0))
        .abs()
            < 0.01
    );
}

/// Non-default GrowClust3D options on a harder case: `maxlink` 4,
/// `nbeststa` 6 and `shallowmode = "reflect"` (the driver's constants
/// replaced), grids that start 1 km below the surface and end at x = 3 km,
/// one cluster around 1.5 km depth (catalog depths down to -0.6 km, so the
/// search reaches above the grids) and one that straddles the grids' east
/// edge (linear extrapolation).
#[test]
fn options_shallow_sources_and_extrapolation_match_growclust3d_jl() {
    let Some(julia) = julia() else { return };
    let mut data = Dataset::new();
    let sc = Scenario::clusters(&[([-2.0, 0.0, 1.5], 12), ([2.5, 1.0, 9.0], 10)], 0.002, 5);
    data.sc = sc;
    data.round();
    assert!(data.sc.depth.iter().any(|d| *d < 1.0));
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    data.write_inputs(dir);
    std::fs::create_dir_all(dir.join("grids")).unwrap();
    let arrays: Vec<Array3<f32>> = data
        .sc
        .st_xy
        .iter()
        .map(|s| {
            Array3::from_shape_fn((37, 49, 39), |(i, j, k)| {
                let p = [
                    -6.0 + 0.25 * i as f64,
                    -6.0 + 0.25 * j as f64,
                    1.0 + 0.5 * k as f64,
                ];
                true_time(p, *s) as f32
            })
        })
        .collect();
    fn grid(a: &Array3<f32>) -> TravelTimeGrid<'_> {
        TravelTimeGrid {
            origin: [-6.0, -6.0, 1.0],
            ..volume(a)
        }
    }
    for (k, a) in arrays.iter().enumerate() {
        write_grid(
            dir,
            &format!("grids/model.P.ST{k:02}"),
            a,
            &grid(a),
            data.station_xy(k),
        );
    }
    let edits = [
        ("maxlink", "4"),
        ("nbeststa", "6"),
        ("shallowmode", "\"reflect\""),
    ];
    let rows = run_julia_with(&julia, dir, &control_with(true, 0, "0.0 20.0"), &edits);
    let n = data.sc.st_xy.len();
    let grids = StationGrids {
        grids: arrays.iter().map(grid).collect(),
        p: (0..n).map(Some).collect(),
        s: vec![None; n],
    };
    let opts = GrowClust3DOptions {
        maxlink: 4,
        nbeststa: 6,
        shallow: ShallowMode::Reflect,
        ..GrowClust3DOptions::default()
    };
    let out = data
        .sc
        .run(TravelTimeModel::Grids(&grids), &Config::default(), &opts)
        .unwrap();
    assert!(out.summary.n_relocated >= 15, "{:?}", out.summary);
    assert!(out.warnings.iter().any(|w| w.contains("extrapolated")));
    compare(&rows, &out, "options, shallow sources, extrapolation", true);
    // The options matter here: the defaults give another solution.
    let default = data
        .sc
        .run(
            TravelTimeModel::Grids(&grids),
            &Config::default(),
            &GrowClust3DOptions::default(),
        )
        .unwrap();
    assert_ne!(format!("{:?}", default.events), format!("{:?}", out.events));
}
