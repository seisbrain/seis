//! Shared helpers of the integration tests: the reference (Fortran)
//! programs, synthetic datasets and output comparisons.
//!
//! Tests that need an oracle (the reference binary, the EXAMPLE data or a
//! Fortran compiler for the double-precision build) skip with a printed
//! reason when it is missing, and fail instead when
//! `ASEIS_REQUIRE_REFERENCE` is set (to anything but `0`).
#![allow(dead_code)]

pub mod three_d;

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use aseis_core::rng::Rng;
use aseis_growclust::io::*;
use aseis_growclust::{
    Config, DEGKM, Output, Phase, TdifFormat, TravelTimeTable, TravelTimeTables,
    relocate_with_tables,
};

/// Root of the vendored GrowClust sources.
pub fn vendor() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/growclust")
}

/// The small committed fixture (see its control file for how it was made).
pub fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small")
}

/// True when missing oracles must fail the tests.
pub fn reference_required() -> bool {
    std::env::var("ASEIS_REQUIRE_REFERENCE").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// True when slow tests (Julia oracle runs) are enabled by
/// `ASEIS_SLOW_TESTS` (anything but empty or `0`).
pub fn slow_tests() -> bool {
    std::env::var("ASEIS_SLOW_TESTS").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// `None` (printing why) unless slow tests are enabled; checked before the
/// oracle, so a disabled slow test skips even under
/// `ASEIS_REQUIRE_REFERENCE`.
pub fn skip_unless_slow() -> Option<()> {
    if slow_tests() {
        Some(())
    } else {
        eprintln!("skipping: slow test (set ASEIS_SLOW_TESTS=1 to run it)");
        None
    }
}

/// Skip (printing `why`), or fail if `ASEIS_REQUIRE_REFERENCE` is set.
pub fn skip<T>(why: &str) -> Option<T> {
    assert!(
        !reference_required(),
        "ASEIS_REQUIRE_REFERENCE is set but {why}"
    );
    eprintln!("skipping: {why}");
    None
}

/// The single-precision reference binary (`$ASEIS_BIN_DIR/growclust`).
pub fn oracle() -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("ASEIS_BIN_DIR") else {
        return skip("ASEIS_BIN_DIR is not set");
    };
    let p = Path::new(&dir).join("growclust");
    if p.is_file() {
        Some(p)
    } else {
        skip(&format!("{} not found", p.display()))
    }
}

/// The Fortran compiler: `$FC`, else `gfortran` on `PATH`.
pub fn fortran_compiler() -> Option<PathBuf> {
    let name = std::env::var_os("FC").unwrap_or_else(|| "gfortran".into());
    let p = PathBuf::from(&name);
    if p.components().count() > 1 {
        return p.is_file().then_some(p);
    }
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|d| d.join(&name))
        .find(|c| c.is_file())
}

/// A double-precision build of the original (all default reals promoted to
/// 8 bytes), compiled once per test binary from `vendor/growclust/SRC`.
/// Two source edits are needed for the promotion: `LAYERTRACE` declares
/// its arguments `real*4`, and `TIMER` uses `etime`, which needs `real*4`.
pub fn oracle_f64() -> Option<PathBuf> {
    static BIN: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    let built = BIN.get_or_init(|| {
        let fc = fortran_compiler().ok_or("no Fortran compiler ($FC or gfortran on PATH)")?;
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("growclust_f64");
        std::fs::create_dir_all(&dir).unwrap();
        let src = vendor().join("SRC");
        let mut files = Vec::new();
        for name in [
            "grow_params.f90",
            "input_subs.f90",
            "vel_subs.f90",
            "stats_subs.f90",
            "growclust.f90",
        ] {
            let mut text = std::fs::read_to_string(src.join(name))
                .map_err(|e| format!("{}: {e}", src.join(name).display()))?;
            if name == "vel_subs.f90" {
                text = text
                    .replace(
                        "real*4 p1,h1,utop1,ubot1,dx1,dt1",
                        "real p1,h1,utop1,ubot1,dx1,dt1",
                    )
                    .replace("dx1=sngl(dx)", "dx1=dx")
                    .replace("dt1=sngl(dt)", "dt1=dt");
            }
            if name == "stats_subs.f90" {
                let a = text.find("      subroutine TIMER").expect("TIMER");
                let b = text.find("end subroutine TIMER").expect("end TIMER");
                text = format!(
                    "{}      subroutine TIMER\n      return\n      {}",
                    &text[..a],
                    &text[b..]
                );
            }
            std::fs::write(dir.join(name), text).unwrap();
            files.push(name);
        }
        let out = Command::new(&fc)
            .current_dir(&dir)
            .args([
                "-O2",
                "-fdefault-real-8",
                "-fdefault-double-8",
                "-mcmodel=medium",
                "-o",
                "growclust_f64",
            ])
            .args(&files)
            .output()
            .map_err(|e| format!("{}: {e}", fc.display()))?;
        let exe = dir.join("growclust_f64");
        if out.status.success() && exe.is_file() {
            Ok(exe)
        } else {
            Err(format!(
                "building the double-precision original with {} failed: {}",
                fc.display(),
                String::from_utf8_lossy(&out.stderr)
            ))
        }
    });
    match built {
        Ok(p) => Some(p.clone()),
        Err(why) => skip(why),
    }
}

/// Run a GrowClust executable on `ctl` (and optional namelist) in `dir`.
pub fn run_fortran(bin: &Path, dir: &Path, ctl: &str, nml: Option<&str>) {
    let mut cmd = Command::new(bin);
    cmd.current_dir(dir).arg(ctl);
    if let Some(n) = nml {
        cmd.arg(n);
    }
    let out = cmd.output().expect("run reference growclust");
    let log = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "reference growclust failed: {log}");
    assert!(
        !log.contains("ERROR") && !log.contains("Error"),
        "reference growclust reported an error: {log}"
    );
}

/// Copy a directory tree.
pub fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = e.path();
        if p.is_dir() {
            copy_dir(&p, &to.join(e.file_name()));
        } else {
            std::fs::copy(&p, to.join(e.file_name())).unwrap();
        }
    }
}

/// A fresh copy of the EXAMPLE inputs (with empty OUT/ and TT/), with
/// `IN/xcordata.txt` decompressed from the committed `xcordata.txt.gz`.
pub fn example_dir() -> Option<tempfile::TempDir> {
    let ex = vendor().join("EXAMPLE");
    let gz = ex.join("IN/xcordata.txt.gz");
    if !gz.is_file() {
        return skip(&format!("{} not found", gz.display()));
    }
    let d = tempfile::tempdir().unwrap();
    copy_dir(&ex.join("IN"), &d.path().join("IN"));
    let mut xcor = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(&gz).unwrap())
        .read_to_string(&mut xcor)
        .unwrap();
    std::fs::write(d.path().join("IN/xcordata.txt"), xcor).unwrap();
    std::fs::remove_file(d.path().join("IN/xcordata.txt.gz")).unwrap();
    std::fs::copy(ex.join("ssprings.inp"), d.path().join("ssprings.inp")).unwrap();
    std::fs::create_dir_all(d.path().join("OUT")).unwrap();
    std::fs::create_dir_all(d.path().join("TT")).unwrap();
    Some(d)
}

/// Read a text file.
pub fn text(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Largest difference between two tables on the same grid; NaN values are
/// an error.
pub fn max_table_diff(a: &TravelTimeTable, b: &TravelTimeTable) -> f64 {
    assert_eq!(a.distance.len(), b.distance.len());
    assert_eq!(a.depth, b.depth);
    assert_eq!(a.time.len(), b.time.len());
    a.time
        .iter()
        .zip(&b.time)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite time {x} {y}");
            (x - y).abs()
        })
        .fold(0.0, f64::max)
}

/// The Rust results for the inputs of a run directory: the inputs read as
/// the driver reads them, tables traced from the original's interpolated
/// model file (so that table differences come only from the ray tracing),
/// and the in-memory relocation.
pub struct RustRun {
    pub inputs: ControlInputs,
    pub tables: TravelTimeTables,
    pub out: Output,
}

pub fn rust_run(dir: &Path, ctl: &str, nml: Option<&str>) -> RustRun {
    let inputs =
        read_control_inputs(&dir.join(ctl), nml.map(|n| dir.join(n)).as_deref(), dir).unwrap();
    let cfg = &inputs.control.config;
    let fine = parse_fine_model(&text(&dir.join(&inputs.control.vzfine)), "vzfine").unwrap();
    let tables = TravelTimeTables::from_fine(fine, cfg).unwrap();
    let out = relocate_with_tables(
        &inputs.events.view(),
        &inputs.stations.view(),
        &inputs.dts.view(),
        &tables,
        cfg,
    )
    .unwrap();
    RustRun {
        inputs,
        tables,
        out,
    }
}

/// Differences between two relocated catalogs.
#[derive(Debug)]
pub struct CatalogDiff {
    pub n: usize,
    /// Fraction of events whose cluster number agrees.
    pub same_cluster: f64,
    /// Fraction of events whose cluster size agrees.
    pub same_size: f64,
    /// Fraction of events relocated (size > 1) in exactly one catalog.
    pub relocated_mismatch: f64,
    /// Horizontal location differences (m), sorted.
    pub dh: Vec<f64>,
    /// Depth differences (m), sorted.
    pub dz: Vec<f64>,
    /// Origin-time differences (s), sorted.
    pub dt: Vec<f64>,
    /// Absolute P RMS differences (s), sorted.
    pub drms: Vec<f64>,
    /// Absolute differences of qnpair + ndiffP + ndiffS, sorted.
    pub dcount: Vec<i64>,
}

impl CatalogDiff {
    pub fn pct(v: &[f64], p: f64) -> f64 {
        assert!(!v.is_empty());
        let k = ((p / 100.0) * (v.len() - 1) as f64).round() as usize;
        v[k]
    }

    /// Fraction of events whose counts agree exactly.
    pub fn same_counts(&self) -> f64 {
        self.dcount.iter().filter(|&&d| d == 0).count() as f64 / self.n as f64
    }

    pub fn summary(&self) -> String {
        format!(
            "same cluster {:.4}, same size {:.4}, same counts {:.4}, relocated mismatch {:.4}, \
             dh p50/p90/p99/max {:.1}/{:.1}/{:.1}/{:.1} m, dz {:.1}/{:.1}/{:.1}/{:.1} m, dt p90/p99 {:.4}/{:.4} s",
            self.same_cluster,
            self.same_size,
            self.same_counts(),
            self.relocated_mismatch,
            Self::pct(&self.dh, 50.0),
            Self::pct(&self.dh, 90.0),
            Self::pct(&self.dh, 99.0),
            Self::pct(&self.dh, 100.0),
            Self::pct(&self.dz, 50.0),
            Self::pct(&self.dz, 90.0),
            Self::pct(&self.dz, 99.0),
            Self::pct(&self.dz, 100.0),
            Self::pct(&self.dt, 90.0),
            Self::pct(&self.dt, 99.0),
        )
    }
}

/// Compare two catalogs of the same events (`n` of them); non-finite
/// locations, times or P RMS values are an error.
pub fn compare_catalogs(a: &CatalogFile, b: &CatalogFile, n: usize) -> CatalogDiff {
    assert_eq!(a.id.len(), n, "catalog length");
    assert_eq!(b.id.len(), n, "catalog length");
    assert_eq!(a.id, b.id, "event ids differ");
    for c in [a, b] {
        for v in [&c.lat, &c.lon, &c.depth, &c.time, &c.rms_p] {
            assert!(v.iter().all(|x| x.is_finite()), "non-finite catalog value");
        }
    }
    let frac = |f: &dyn Fn(usize) -> bool| (0..n).filter(|&k| f(k)).count() as f64 / n as f64;
    let mut dh: Vec<f64> = (0..n)
        .map(|k| {
            let c = a.lat[k].to_radians().cos();
            ((a.lat[k] - b.lat[k]).hypot((a.lon[k] - b.lon[k]) * c)) * DEGKM * 1000.0
        })
        .collect();
    let mut dz: Vec<f64> = (0..n)
        .map(|k| (a.depth[k] - b.depth[k]).abs() * 1000.0)
        .collect();
    let mut dt: Vec<f64> = (0..n).map(|k| (a.time[k] - b.time[k]).abs()).collect();
    let mut drms: Vec<f64> = (0..n).map(|k| (a.rms_p[k] - b.rms_p[k]).abs()).collect();
    let mut dcount: Vec<i64> = (0..n)
        .map(|k| {
            ((a.n_pairs[k] + a.n_dt_p[k] + a.n_dt_s[k])
                - (b.n_pairs[k] + b.n_dt_p[k] + b.n_dt_s[k]))
                .abs()
        })
        .collect();
    for v in [&mut dh, &mut dz, &mut dt, &mut drms] {
        v.sort_by(f64::total_cmp);
    }
    dcount.sort_unstable();
    CatalogDiff {
        n,
        same_cluster: frac(&|k| a.cluster[k] == b.cluster[k]),
        same_size: frac(&|k| a.cluster_size[k] == b.cluster_size[k]),
        relocated_mismatch: frac(&|k| (a.cluster_size[k] > 1) != (b.cluster_size[k] > 1)),
        dh,
        dz,
        dt,
        drms,
        dcount,
    }
}

/// Assert `x[k]` and `y[k]` agree within `tol` for every k (NaN fails).
pub fn close(x: &[f64], y: &[f64], tol: f64, what: &str) {
    assert_eq!(x.len(), y.len(), "{what}: lengths");
    for k in 0..x.len() {
        assert!(
            (x[k] - y[k]).abs() <= tol,
            "{what}[{k}]: {} vs {}",
            x[k],
            y[k]
        );
    }
}

/// Assert two catalogs agree to the printed precision (one unit in the
/// last printed digit, which absorbs rounding at a digit boundary), with
/// identical integer columns. The MAD columns are compared unless
/// `bootstrap` is set (different random numbers).
pub fn assert_catalogs_equal(a: &CatalogFile, b: &CatalogFile, bootstrap: bool) {
    assert!(!a.id.is_empty());
    assert_eq!(a.id, b.id);
    assert_eq!(a.qid, b.qid);
    assert_eq!(a.cluster, b.cluster, "cluster numbers");
    assert_eq!(a.cluster_size, b.cluster_size, "cluster sizes");
    assert_eq!(a.n_pairs, b.n_pairs, "pair counts");
    assert_eq!(a.n_dt_p, b.n_dt_p, "P counts");
    assert_eq!(a.n_dt_s, b.n_dt_s, "S counts");
    close(&a.lat, &b.lat, 1.01e-5, "lat");
    close(&a.lon, &b.lon, 1.01e-5, "lon");
    close(&a.depth, &b.depth, 1.01e-3, "depth");
    close(&a.time, &b.time, 1.01e-3, "time");
    close(&a.rms_p, &b.rms_p, 1.01e-2, "rms_p");
    close(&a.rms_s, &b.rms_s, 1.01e-2, "rms_s");
    close(&a.mag, &b.mag, 1.01e-2, "mag");
    close(&a.lat_cat, &b.lat_cat, 1.01e-5, "lat_cat");
    close(&a.depth_cat, &b.depth_cat, 1.01e-3, "depth_cat");
    if !bootstrap {
        close(&a.mad_h, &b.mad_h, 1.01e-3, "mad_h");
        close(&a.mad_z, &b.mad_z, 1.01e-3, "mad_z");
        close(&a.mad_t, &b.mad_t, 1.01e-3, "mad_t");
    }
}

/// GrowLog rows (integers and reals) of a log file.
pub fn growlog(text: &str) -> Vec<(Vec<i64>, Vec<f64>)> {
    let mut rows = Vec::new();
    let mut on = false;
    for l in text.lines() {
        if l.contains("CID1") {
            on = true;
            continue;
        }
        if on && l.contains("*****") {
            break;
        }
        if on {
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() == 14 {
                rows.push((
                    t[..8].iter().map(|s| s.parse().unwrap()).collect(),
                    t[8..].iter().map(|s| s.parse().unwrap()).collect(),
                ));
            }
        }
    }
    rows
}

/// The run-summary values of a log file, in order (`NaN` reads as NaN).
pub fn log_summary(text: &str) -> Vec<f64> {
    let start = text.find("Run Summary").expect("run summary");
    text[start..]
        .lines()
        .skip(1)
        .filter_map(|l| l.rsplit_once(':'))
        .map(|(_, v)| v.trim().parse().unwrap())
        .collect()
}

/// Assert that the Rust results agree with the output files of the
/// double-precision original in `dir` to the printed digit (see PORTING.md,
/// "Tolerances"). With `bootstrap`, the MAD columns are left out of the
/// catalog comparison and the bootstrap file is checked by
/// [`check_bootstrap`].
pub fn assert_matches_f64_run(dir: &Path, r: &RustRun, label: &str, bootstrap: bool) {
    let ctl = &r.inputs.control;
    let cfg = &ctl.config;
    let ev = &r.inputs.events;
    for (t, f) in [(&r.tables.p, &ctl.tt_p), (&r.tables.s, &ctl.tt_s)] {
        let theirs = parse_table(&text(&dir.join(f)), f).unwrap();
        // printing with four decimals only
        let diff = max_table_diff(t, &theirs);
        assert!(diff <= 5.01e-5, "{label}: {f} {diff}");
    }
    let rust = parse_catalog(&format_catalog(ev, &r.out, cfg).unwrap(), "rust").unwrap();
    let fort = parse_catalog(&text(&dir.join(&ctl.out_cat)), "fortran").unwrap();
    assert_eq!(fort.id.len(), ev.len(), "{label}");
    assert_catalogs_equal(&rust, &fort, bootstrap);

    // GrowLog: integer columns exactly, reals to the printed digit
    // (f10.5 for the shifts and distance, f7.2 for RMSC and RMEDC).
    let log = text(&dir.join(&ctl.out_log));
    let ours_text = format_log(&LogNames::default(), cfg, &r.out);
    let (ours, theirs) = (growlog(&ours_text), growlog(&log));
    assert_eq!(ours.len(), r.out.merges.len(), "{label}");
    assert_eq!(ours.len(), theirs.len(), "{label}: merges");
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!(a.0, b.0, "{label}");
        for k in 0..6 {
            let tol = if k < 4 { 1.01e-5 } else { 1.01e-2 };
            assert!((a.1[k] - b.1[k]).abs() <= tol, "{label}: {a:?} {b:?}");
        }
    }
    // Run summary: counts exactly, residuals to the printed f10.4.
    let (sa, sb) = (log_summary(&ours_text), log_summary(&log));
    assert_eq!(sa.len(), 17, "{label}: summary lines");
    assert_eq!(sa.len(), sb.len(), "{label}");
    for (k, (a, b)) in sa.iter().zip(&sb).enumerate() {
        let same = (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1.01e-4;
        assert!(same, "{label}: summary line {k}: {a} vs {b}");
    }

    // Cluster file.
    if !is_none_path(&ctl.out_clust) {
        let cr = parse_clusters(&format_clusters(ev, &r.out, cfg).unwrap(), "rust").unwrap();
        let cf = parse_clusters(&text(&dir.join(&ctl.out_clust)), "fortran").unwrap();
        assert_eq!(cr.clusters.len(), cf.clusters.len(), "{label}");
        assert_eq!(cr.members.len(), cf.members.len(), "{label}");
        for (a, b) in cr.clusters.iter().zip(&cf.clusters) {
            assert_eq!((a.cluster, a.size), (b.cluster, b.size), "{label}");
            assert!((a.lat - b.lat).abs() <= 1.01e-5 && (a.lon - b.lon).abs() <= 1.01e-5);
            assert!((a.depth - b.depth).abs() <= 1.01e-3, "{label}: {a:?} {b:?}");
        }
        for (a, b) in cr.members.iter().zip(&cf.members) {
            assert_eq!(
                (a.cluster, a.qid, a.id),
                (b.cluster, b.qid, b.id),
                "{label}"
            );
            assert!((a.depth - b.depth).abs() <= 1.01e-3 && (a.lat - b.lat).abs() <= 1.01e-5);
            for k in 0..3 {
                assert!(
                    (a.xyz[k] - b.xyz[k]).abs() <= 1.01e-4,
                    "{label}: {a:?} {b:?}"
                );
            }
            // Deviation 22: the original writes the catalog depth below the
            // datum here; the port writes it as input.
            let q = (a.qid - 1) as usize;
            assert!((a.depth_cat - ev.depth[q]).abs() <= 5.1e-4);
            assert!(
                (b.depth_cat - r.out.datum_km - ev.depth[q]).abs() <= 1.01e-3,
                "{label}"
            );
        }
    }
    if bootstrap {
        let fboot = parse_bootstrap(&text(&dir.join(&ctl.out_boot)), "fortran").unwrap();
        check_bootstrap(&fboot, &fort, &r.out, cfg, label);
    }
}

/// Bootstrap statistics of one event recomputed from its resamples with
/// the original's definitions (`DPMEAN_STDDEV` with N - 1, `GETDPMAD`,
/// cos(relocated latitude) for the east component).
#[derive(Debug)]
pub struct BootStats {
    /// `[mad_h, mad_z, mad_t, se_h, se_z, se_t]` (NaN without times).
    pub errors: [f64; 6],
    /// Mean `[lat, lon, depth]`.
    pub mean: [f64; 3],
    /// Mean, minimum and maximum cluster size.
    pub size: (f64, i64, i64),
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn mad(v: &[f64]) -> f64 {
    let m = median(v);
    median(&v.iter().map(|x| (x - m).abs()).collect::<Vec<_>>())
}

fn mean_se(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let ss: f64 = v.iter().map(|x| (x - m).powi(2)).sum();
    (m, (ss / (n - 1.0)).sqrt())
}

pub fn boot_stats(
    lat: &[f64],
    lon: &[f64],
    dep: &[f64],
    tim: Option<&[f64]>,
    sizes: &[i64],
    relocated_lat: f64,
) -> BootStats {
    let c = relocated_lat.to_radians().cos();
    let (mlat, sy) = mean_se(lat);
    let (mlon, sx) = mean_se(lon);
    let (mdep, sz) = mean_se(dep);
    let (st, mt) = tim.map_or((f64::NAN, f64::NAN), |t| (mean_se(t).1, mad(t)));
    BootStats {
        errors: [
            (mad(lon) * c).hypot(mad(lat)) * DEGKM,
            mad(dep),
            mt,
            (sx * c).hypot(sy) * DEGKM,
            sz,
            st,
        ],
        mean: [mlat, mlon, mdep],
        size: (
            sizes.iter().sum::<i64>() as f64 / sizes.len() as f64,
            *sizes.iter().min().unwrap(),
            *sizes.iter().max().unwrap(),
        ),
    }
}

/// Check the bootstrap statistics without comparing random draws:
/// 1. [`boot_stats`] applied to the original's printed resamples
///    reproduces the original's printed statistics (validating the
///    definitions, including datum handling and the size statistics);
/// 2. the port's statistics equal [`boot_stats`] of the port's own
///    resamples (to rounding);
/// 3. in both programs the bootstrap mean location is close to the
///    unresampled solution (catches a datum left in the resampled depths).
pub fn check_bootstrap(
    fboot: &BootstrapFile,
    fcat: &CatalogFile,
    out: &Output,
    cfg: &Config,
    label: &str,
) {
    let nq = fcat.id.len();
    let nb = cfg.nboot;
    assert!(nb >= 3);
    assert_eq!((fboot.nq, fboot.nboot), (nq, nb), "{label}");
    let b = out.bootstrap.as_ref().expect("bootstrap");
    let e = &out.events;
    let mut checked = [0usize; 2];
    for q in 0..nq {
        // 1. the original
        let rows = &fboot.samples[q * nb..(q + 1) * nb];
        let col = |k: usize| rows.iter().map(|r| r[k]).collect::<Vec<f64>>();
        let sizes = &fboot.sizes[q * nb..(q + 1) * nb];
        let s = boot_stats(&col(0), &col(1), &col(2), None, sizes, fboot.location[q][0]);
        assert!(
            (s.size.0 - fboot.size_mean[q]).abs() <= 5.1e-3,
            "{label}: {q}"
        );
        assert_eq!([s.size.1, s.size.2], fboot.size_range[q], "{label}: {q}");
        assert!(
            (s.mean[0] - fboot.mean[q][0]).abs() <= 1.01e-5,
            "{label}: {q}"
        );
        assert!(
            (s.mean[2] - fboot.mean[q][2]).abs() <= 1.01e-3,
            "{label}: {q}"
        );
        if fboot.errors[q][0] != cfg.mad_nan {
            checked[0] += 1;
            // printed resamples: 1e-5 degrees and 1e-5 km
            for k in [0, 1, 3, 4] {
                let tol = if k % 3 == 0 { 2.5e-3 } else { 1.01e-3 };
                assert!(
                    (s.errors[k] - fboot.errors[q][k]).abs() <= tol,
                    "{label}: event {q} error {k}: {} vs {}",
                    s.errors[k],
                    fboot.errors[q][k]
                );
            }
            // 3. the bootstrap mean is near the solution
            let dz = (fboot.mean[q][2] - fcat.depth[q]).abs();
            assert!(
                dz <= 0.1 + 3.0 * fboot.errors[q][4],
                "{label}: fortran {q} {dz}"
            );
        }
        // 2. the port
        let col = |v: &[f64]| (0..nb).map(|k| v[k * nq + q]).collect::<Vec<f64>>();
        let sizes: Vec<i64> = (0..nb).map(|k| b.cluster_size[k * nq + q]).collect();
        let tim = col(&b.time_offset);
        let s = boot_stats(
            &col(&b.lat),
            &col(&b.lon),
            &col(&b.depth),
            Some(&tim),
            &sizes,
            e.lat[q],
        );
        assert_eq!(s.size.0, b.size_mean[q], "{label}");
        assert_eq!(
            (s.size.1, s.size.2),
            (b.size_min[q], b.size_max[q]),
            "{label}"
        );
        for k in 0..3 {
            assert!((s.mean[k] - [b.lat_mean[q], b.lon_mean[q], b.depth_mean[q]][k]).abs() <= 1e-9);
        }
        let ours = [
            e.mad_h[q], e.mad_z[q], e.mad_t[q], e.se_h[q], e.se_z[q], e.se_t[q],
        ];
        let has = e.n_dt_p[q] + e.n_dt_s[q] >= 1 && s.size.2 >= 2;
        if has {
            checked[1] += 1;
            for k in 0..6 {
                assert!(
                    (s.errors[k] - ours[k]).abs() <= 1e-9 * (1.0 + s.errors[k].abs()),
                    "{label}: event {q} error {k}: {} vs {}",
                    s.errors[k],
                    ours[k]
                );
            }
            let dz = (b.depth_mean[q] - e.depth[q]).abs();
            assert!(dz <= 0.1 + 3.0 * e.se_z[q], "{label}: rust {q} {dz}");
        } else {
            assert!(ours.iter().all(|x| x.is_nan()), "{label}: {q}");
        }
    }
    eprintln!("{label}: bootstrap statistics of {checked:?} (original, port) events checked");
    assert!(
        checked[0] >= nq / 2 && checked[1] >= nq / 2,
        "{label}: {checked:?}"
    );
}

/// A synthetic dataset with known true locations.
pub struct Synthetic {
    pub events: EventList,
    pub true_lat: Vec<f64>,
    pub true_lon: Vec<f64>,
    pub true_dep: Vec<f64>,
    pub true_t0: Vec<f64>,
    pub stations: StationList,
    /// Differential times, t(event 1) - t(event 2).
    pub xcor: XcorData,
    pub model: VelocityModelData,
}

impl Synthetic {
    pub fn dts(&self) -> DiffTimeArrays {
        self.xcor.resolve(&self.events, &self.stations).unwrap()
    }
}

/// Options of [`synthetic`].
#[derive(Clone, Debug)]
pub struct SynthSpec {
    pub n_clusters: usize,
    pub per_cluster: usize,
    /// Mean depth of the clusters (km).
    pub depth: f64,
    /// Half-width of each cluster (km).
    pub spread: f64,
    /// Catalog location error (km, uniform half-width).
    pub cat_err: f64,
    /// Differential-time noise (s, Gaussian sigma).
    pub noise: f64,
    /// True origin-time errors of the catalog (s, uniform half-width).
    pub t0_err: f64,
    /// Fraction of event pairs within a cluster with data (pairs of events
    /// in different clusters get data with probability 0.03).
    pub pair_frac: f64,
    pub n_stations: usize,
    /// Distance between neighboring cluster centers (km).
    pub separation: f64,
    pub seed: u64,
}

impl Default for SynthSpec {
    fn default() -> Self {
        Self {
            n_clusters: 2,
            per_cluster: 15,
            depth: 8.0,
            spread: 0.8,
            cat_err: 0.4,
            noise: 0.004,
            t0_err: 0.05,
            pair_frac: 0.7,
            n_stations: 12,
            separation: DEFAULT_SEPARATION,
            seed: 1,
        }
    }
}

/// sqrt(12^2 + 6^2) km: the default cluster separation.
pub const DEFAULT_SEPARATION: f64 = 13.416_407_864_998_739;

/// The layered model of the EXAMPLE (Vs from Vp).
pub fn example_model() -> VelocityModelData {
    parse_velocity_model(&text(&fixture().join("IN/vzmodel.txt")), "vz").unwrap()
}

/// Travel-time tables of the EXAMPLE model with the default grid, built
/// once per test binary.
pub fn example_tables() -> &'static TravelTimeTables {
    static T: OnceLock<TravelTimeTables> = OnceLock::new();
    T.get_or_init(|| TravelTimeTables::build(&example_model().view(), &Config::default()).unwrap())
}

/// Generate a synthetic dataset: clusters of events near (36.0, -117.5),
/// a ring of stations, and differential times from the travel-time tables
/// of the EXAMPLE model plus noise and origin-time errors.
pub fn synthetic(spec: &SynthSpec) -> Synthetic {
    let mut rng = Rng::new(spec.seed);
    let (lat0, lon0): (f64, f64) = (36.0, -117.5);
    let cos0 = lat0.to_radians().cos();
    let tables = example_tables();
    let mut u = |a: f64| a * (2.0 * rng.uniform() - 1.0);
    let mut st = StationList::default();
    for k in 0..spec.n_stations {
        let az = k as f64 / spec.n_stations as f64 * std::f64::consts::TAU + u(0.2);
        let r = 12.0 + 45.0 * ((k * 7) % spec.n_stations) as f64 / spec.n_stations as f64;
        st.name.push(format!("S{k:02}"));
        st.lat.push(lat0 + r * az.cos() / DEGKM);
        st.lon.push(lon0 + r * az.sin() / (DEGKM * cos0));
        st.elev.push(800.0 + u(500.0));
    }
    let mut syn = Synthetic {
        events: EventList::default(),
        true_lat: Vec::new(),
        true_lon: Vec::new(),
        true_dep: Vec::new(),
        true_t0: Vec::new(),
        stations: st,
        xcor: XcorData::default(),
        model: example_model(),
    };
    let base = aseis_growclust::time::epoch_seconds(2020, 3, 1, 0, 0, 0.0);
    // neighboring clusters are `separation` km apart (12 km north, 6 km
    // east for the default)
    let step = spec.separation / DEFAULT_SEPARATION;
    for c in 0..spec.n_clusters {
        let (clat, clon) = (
            lat0 + 12.0 * step * c as f64 / DEGKM,
            lon0 + 6.0 * step * c as f64 / (DEGKM * cos0),
        );
        for k in 0..spec.per_cluster {
            let q = syn.true_lat.len();
            let lat = clat + u(spec.spread) / DEGKM;
            let lon = clon + u(spec.spread) / (DEGKM * cos0);
            let dep = spec.depth + u(spec.spread);
            syn.true_lat.push(lat);
            syn.true_lon.push(lon);
            syn.true_dep.push(dep);
            syn.true_t0.push(u(spec.t0_err));
            syn.events.id.push(1000 + 7 * q as i64);
            syn.events
                .time
                .push(base + 3600.0 * (q as f64) + 0.123 * k as f64);
            syn.events.lat.push(lat + u(spec.cat_err) / DEGKM);
            syn.events.lon.push(lon + u(spec.cat_err) / (DEGKM * cos0));
            syn.events.depth.push((dep + u(spec.cat_err)).max(0.0));
            syn.events.mag.push(1.0 + u(1.0));
        }
    }
    let nq = syn.true_lat.len();
    let tt = |q: usize, s: usize, ph: Phase, syn: &Synthetic| {
        let dy = syn.true_lat[q] - syn.stations.lat[s];
        let dx = (syn.true_lon[q] - syn.stations.lon[s]) * cos0;
        tables
            .table(ph)
            .travel_time(dx.hypot(dy) * DEGKM, syn.true_dep[q])
            .unwrap()
            + syn.true_t0[q]
    };
    let mut normal = Rng::new(spec.seed ^ 0x5eed);
    for a in 0..nq {
        for b in a + 1..nq {
            let same = a / spec.per_cluster == b / spec.per_cluster;
            let p = if same { spec.pair_frac } else { 0.03 };
            if normal.uniform() >= p {
                continue;
            }
            for s in 0..syn.stations.name.len() {
                for ph in [Phase::P, Phase::S] {
                    if normal.uniform() < 0.2 {
                        continue;
                    }
                    let dt =
                        -(tt(b, s, ph, &syn) - tt(a, s, ph, &syn) + spec.noise * normal.normal());
                    // differential times are given to 0.1 ms, like real data
                    syn.xcor.id1.push(syn.events.id[a]);
                    syn.xcor.id2.push(syn.events.id[b]);
                    syn.xcor.station.push(syn.stations.name[s].clone());
                    syn.xcor.dt.push((dt * 1e4).round() / 1e4);
                    syn.xcor
                        .rxcor
                        .push(((0.5 + 0.5 * normal.uniform()) * 1e3).round() / 1e3);
                    syn.xcor.phase.push(ph.code());
                }
            }
        }
    }
    syn
}

/// Write a synthetic dataset and a control file (`gc.inp`, based on the
/// fixture's) into `dir`. `edit` may change the control file before it is
/// written; the differential times are written in its `tdif_fmt`.
pub fn write_dataset(
    dir: &Path,
    syn: &Synthetic,
    edit: impl FnOnce(&mut ControlFile),
) -> ControlFile {
    for sub in ["IN", "OUT", "TT"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let mut c = parse_control_file(&text(&fixture().join("small.inp")), "x").unwrap();
    c.config.tt_dep1 = 20.0;
    c.config.tt_del1 = 100.0;
    c.config.tt_ddel = 1.0;
    c.config.rmsmax = 0.05;
    edit(&mut c);
    let w = |p: &str, s: String| std::fs::write(dir.join(p), s).unwrap();
    w(
        &c.evlist,
        format_event_list(&syn.events, c.evlist_fmt).unwrap(),
    );
    w(
        &c.stlist,
        format_station_list(&syn.stations, c.stlist_fmt).unwrap(),
    );
    let mut x = syn.xcor.clone();
    if c.config.tdif_fmt == TdifFormat::T2MinusT1 {
        x.dt.iter_mut().for_each(|t| *t = -*t);
    }
    w(&c.xcordat, format_xcor(&x));
    w(&c.vzmodel, format_velocity_model(&syn.model));
    w("gc.inp", format_control_file(&c));
    c
}
