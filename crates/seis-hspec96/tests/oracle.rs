//! Differential tests against the original hprep96, hspec96 and hpulse96
//! (`$SEIS_BIN_DIR`, built by `scripts/build_reference.sh`), which skip
//! when the programs are missing and fail instead with `SEIS_ORACLE=1`.
//!
//! The original computes in single precision (its kernels and spectra are
//! `complex`, its Bessel functions Abramowitz and Stegun's 1e-8
//! approximations); the rewrite in double precision. The traces agree to
//! [`TOLERANCE`] of each trace's peak, the level of single-precision
//! wavenumber sums over thousands of terms.

use std::path::{Path, PathBuf};
use std::process::Command;

use seis_hspec96::{Boundary, Component, Model, Params, Request, compute};

/// The largest difference allowed, relative to the trace's peak.
const TOLERANCE: f64 = 5e-4;

fn bin_dir() -> Option<PathBuf> {
    let required = seis_core::env::flag("SEIS_ORACLE");
    let skip = |why: String| {
        assert!(!required, "SEIS_ORACLE is on but {why}");
        eprintln!("skipping: {why}");
        None
    };
    let Some(dir) = std::env::var_os("SEIS_BIN_DIR") else {
        return skip("SEIS_BIN_DIR is not set".into());
    };
    let dir = PathBuf::from(dir);
    for p in ["hprep96", "hspec96", "hpulse96"] {
        if !dir.join(p).is_file() {
            return skip(format!("{} not found", dir.join(p).display()));
        }
    }
    Some(dir)
}

/// The model96 file of `model` (km, km/s, g/cm³; Q, 0 for none).
fn model96(model: &Model) -> String {
    let mut s = String::from(
        "MODEL.01\nseis test\nISOTROPIC\nKGS\nFLAT EARTH\n1-D\nCONSTANT VELOCITY\n\
         LINE08\nLINE09\nLINE10\nLINE11\n H VP VS RHO QP QS ETAP ETAS FREFP FREFS\n",
    );
    let n = model.top.len();
    for i in 0..n {
        let h = if i + 1 < n {
            (model.top[i + 1] - model.top[i]) / 1000.0
        } else {
            0.0
        };
        let q = |v: f64| if v.is_finite() { v } else { 0.0 };
        s += &format!(
            "{h:.6} {:.6} {:.6} {:.6} {} {} 0 0 1 1\n",
            model.vp[i] / 1000.0,
            model.vs[i] / 1000.0,
            model.density[i] / 1000.0,
            q(model.qp[i]),
            q(model.qs[i]),
        );
    }
    s
}

/// The traces of a file96 stream: (distance index, component name, samples).
fn read_f96(text: &str) -> Vec<(String, f64, Vec<f64>)> {
    let names = [
        "ZDD", "RDD", "ZDS", "RDS", "TDS", "ZSS", "RSS", "TSS", "ZEX", "REX", "ZVF", "RVF", "ZHF",
        "RHF", "THF",
    ];
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let name = lines[i].trim();
        if names.contains(&name) {
            let npts: usize = lines[i + 1]
                .split_whitespace()
                .last()
                .unwrap()
                .parse()
                .unwrap();
            let t0: f64 = lines[i + 2]
                .split_whitespace()
                .last()
                .unwrap()
                .parse()
                .unwrap();
            let mut values = Vec::with_capacity(npts);
            i += 3;
            while values.len() < npts {
                values.extend(
                    lines[i]
                        .split_whitespace()
                        .map(|v| v.parse::<f64>().unwrap()),
                );
                i += 1;
            }
            out.push((name.to_string(), t0, values));
        } else {
            i += 1;
        }
    }
    out
}

struct Case {
    model: Model,
    hs: f64,
    hr: f64,
    distances: Vec<f64>,
    dt: f64,
    n: usize,
    xleng: Option<f64>,
    top: Boundary,
    vred: f64,
    tshift: f64,
}

/// Run the original in a fresh directory; the traces in hpulse96's order.
fn run_original(bin: &Path, case: &Case, name: &str) -> (Vec<(String, f64, Vec<f64>)>, f64) {
    let dir = std::env::temp_dir().join(format!("seis-hspec96-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.mod"), model96(&case.model)).unwrap();
    let dfile: String = case
        .distances
        .iter()
        .map(|r| {
            format!(
                "{} {} {} {} {}\n",
                r / 1000.0,
                case.dt,
                case.n,
                case.tshift,
                if case.vred.is_finite() {
                    case.vred / 1000.0
                } else {
                    0.0
                }
            )
        })
        .collect();
    std::fs::write(dir.join("dfile"), dfile).unwrap();
    let mut args: Vec<String> = ["-M", "model.mod", "-d", "dfile", "-ALL", "-HS"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    args.push((case.hs / 1000.0).to_string());
    args.push("-HR".into());
    args.push((case.hr / 1000.0).to_string());
    if let Some(x) = case.xleng {
        args.push("-XL".into());
        args.push((x / 1000.0).to_string());
    }
    if case.top == Boundary::Halfspace {
        args.push("-TH".into());
    }
    let run = |prog: &str, args: &[String]| {
        let out = Command::new(bin.join(prog))
            .args(args)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "{prog} failed");
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    run("hprep96", &args);
    let dat = std::fs::read_to_string(dir.join("hspec96.dat")).unwrap();
    let xleng: f64 = dat
        .lines()
        .nth(6)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    run("hspec96", &[]);
    let f96 = run("hpulse96", &["-D".into(), "-i".into(), "-STEP".into()]);
    let _ = std::fs::remove_dir_all(&dir);
    (read_f96(&f96), xleng * 1000.0)
}

fn check(case: &Case, name: &str) {
    let Some(bin) = bin_dir() else { return };
    let (original, xleng_original) = run_original(&bin, case, name);
    let params = Params {
        // the traces are compared at the original's wavenumber step: a
        // relative change of 1e-4 in L moves them by up to 3e-3 of their
        // peak (the periodic images of the source move)
        xleng: Some(case.xleng.unwrap_or(xleng_original)),
        top_boundary: case.top,
        legacy_hspec96: true,
        reduction_velocity: Some(case.vred),
        time_shift: Some(case.tshift),
        ..Params::default()
    };
    let comps = Component::ALL;
    let req = Request {
        source_depths: &[case.hs],
        receiver_depths: &[case.hr],
        distances: &case.distances,
        dt: case.dt,
        n: case.n,
        components: &comps,
    };
    // the original rounds n up to a power of two and the rewrite does the
    // same internally, so its traces are the first n samples
    let out = compute(&case.model, &req, &params).unwrap();
    if case.xleng.is_none() {
        let auto = Params {
            xleng: None,
            max_frequency: Some(0.5),
            ..params.clone()
        };
        let xleng = compute(&case.model, &req, &auto).unwrap().xleng;
        let rel = (xleng - xleng_original).abs() / xleng_original;
        eprintln!("{name}: xleng {xleng} m, the original's {xleng_original} m");
        assert!(rel < 1e-3, "xleng {xleng} against {xleng_original}");
    }
    let n = case.n;
    let per_distance = original.len() / case.distances.len();
    assert_eq!(per_distance, 15);
    let mut worst: f64 = 0.0;
    for (id, _) in case.distances.iter().enumerate() {
        assert!((out.t0[id] - original[id * 15].1).abs() < 1e-4);
        let traces = &original[id * 15..(id + 1) * 15];
        // a trace that vanishes (at zero distance) is compared with the
        // largest of its distance and source kind (forces and moment
        // tensors have different units)
        let is_force = |name: &str| name.ends_with('F');
        let floor = |force: bool| {
            traces
                .iter()
                .filter(|t| is_force(&t.0) == force)
                .flat_map(|t| t.2.iter())
                .fold(0.0_f64, |m, v| m.max(v.abs()))
        };
        for (cname, _, theirs) in traces {
            let c = Component::from_name(cname).unwrap();
            let ic = comps.iter().position(|x| *x == c).unwrap();
            let sign_scale = match c {
                Component::Zvf | Component::Rvf => -1.0e-12,
                Component::Thf => -1.0e-12,
                Component::Zhf | Component::Rhf => 1.0e-12,
                _ => 1.0e-15,
            };
            let ours = &out.data[(id * 15 + ic) * n..(id * 15 + ic + 1) * n];
            assert_eq!(ours.len(), theirs.len());
            assert!(ours.iter().chain(theirs).all(|v| v.is_finite()));
            let peak = theirs
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()))
                .max(1e-3 * floor(is_force(cname)));
            let diff = ours
                .iter()
                .zip(theirs)
                .fold(0.0_f64, |m, (a, b)| m.max((a / sign_scale - b).abs()));
            let rel = diff / peak;
            worst = worst.max(rel);
            assert!(
                rel.is_finite() && rel < TOLERANCE,
                "{name}: distance {} {cname}: {rel:.2e} of the peak {peak:.3e}",
                case.distances[id]
            );
        }
    }
    eprintln!("{name}: worst difference {worst:.2e} of the peak");
}

fn crust() -> Model {
    Model {
        top: vec![0.0, 5000.0, 15000.0],
        vp: vec![5000.0, 6100.0, 6700.0],
        vs: vec![2890.0, 3520.0, 3870.0],
        density: vec![2500.0, 2730.0, 3000.0],
        qp: vec![200.0, 400.0, 800.0],
        qs: vec![100.0, 200.0, 400.0],
    }
}

/// A southern-California-like model (after Hadley and Kanamori, 1977).
fn socal() -> Model {
    Model {
        top: vec![0.0, 5500.0, 16000.0, 32000.0],
        vp: vec![5500.0, 6300.0, 6700.0, 7800.0],
        vs: vec![3180.0, 3640.0, 3870.0, 4500.0],
        density: vec![2400.0, 2670.0, 2800.0, 3300.0],
        qp: vec![f64::INFINITY; 4],
        qs: vec![f64::INFINITY; 4],
    }
}

#[test]
fn crust_source_below_receiver() {
    check(
        &Case {
            model: crust(),
            hs: 8000.0,
            hr: 0.0,
            distances: vec![5000.0, 20000.0, 50000.0],
            dt: 0.1,
            n: 256,
            xleng: Some(400_000.0),
            top: Boundary::Free,
            vred: 8000.0,
            tshift: -2.0,
        },
        "crust",
    );
}

#[test]
fn socal_receiver_below_source_automatic_xleng() {
    check(
        &Case {
            model: socal(),
            hs: 3000.0,
            hr: 12000.0,
            distances: vec![0.0, 10000.0, 30000.0],
            dt: 0.05,
            n: 512,
            xleng: None,
            top: Boundary::Free,
            vred: f64::INFINITY,
            tshift: 0.0,
        },
        "socal",
    );
}

#[test]
fn whole_space() {
    let m = Model {
        top: vec![0.0],
        vp: vec![6000.0],
        vs: vec![3464.0],
        density: vec![2700.0],
        qp: vec![f64::INFINITY],
        qs: vec![f64::INFINITY],
    };
    check(
        &Case {
            model: m,
            hs: 10000.0,
            hr: 4000.0,
            distances: vec![8000.0],
            dt: 0.02,
            n: 512,
            xleng: Some(200_000.0),
            top: Boundary::Halfspace,
            vred: f64::INFINITY,
            tshift: 0.5,
        },
        "wholespace",
    );
}
